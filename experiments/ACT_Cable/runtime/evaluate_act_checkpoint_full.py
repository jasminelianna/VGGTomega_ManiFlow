#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import pickle
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from act_cable_data import CableEpisodicDataset
from act_cable_safety import AbsoluteActionSafetyGate
from act_cable_temporal_aggregation import (
    TemporalActionAggregator,
)
from act_cable_train import construct_policy


ROOT = Path("/home/cartin/workspaces/ACT_Cable")

CONTRACT_PATH = (
    ROOT / "contracts/act_training_contract.json"
)
POLICY_CONFIG_PATH = (
    ROOT / "contracts/act_policy_config.json"
)
SAFETY_CONFIG_PATH = (
    ROOT / "contracts/act_deployment_safety_config.json"
)
CHECKPOINT = Path(
    "/media/cartin/T7 Shield/act_checkpoints/"
    "ACT-RGB1-Absolute_seed0/policy_best.ckpt"
)
REPORT = (
    ROOT / "contracts/phase10b_full_validation_audit.json"
)

BATCH_SIZE = 8
WORKERS = 4


class AllValidationTimesteps(Dataset):
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset
        self.samples = []

        for dataset_index, episode_id in enumerate(
            base_dataset.episode_ids
        ):
            path = (
                base_dataset.dataset_root
                / f"episode_{episode_id}.hdf5"
            )

            with h5py.File(path, "r") as file:
                length = int(file["action"].shape[0])

            self.samples.extend(
                (dataset_index, int(episode_id), timestep)
                for timestep in range(length)
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        dataset_index, episode_id, timestep = (
            self.samples[index]
        )

        image, qpos, action, is_pad = (
            self.base_dataset.sample(
                dataset_index,
                start_ts=timestep,
            )
        )

        return (
            image,
            qpos,
            action,
            is_pad,
            dataset_index,
            episode_id,
            timestep,
        )


def as_vector(stats, key):
    value = np.asarray(
        stats[key],
        dtype=np.float64,
    )

    if value.shape != (14,):
        raise RuntimeError(
            f"{key} has shape {value.shape}"
        )

    return value


def checkpoint_sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        while True:
            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


contract = json.loads(
    CONTRACT_PATH.read_text(encoding="utf-8")
)

split = json.loads(
    Path(contract["split_path"]).read_text(
        encoding="utf-8"
    )
)

with Path(contract["dataset_stats_path"]).open("rb") as file:
    stats = pickle.load(file)

action_mean = as_vector(stats, "action_mean")
action_std = as_vector(stats, "action_std")
qpos_mean = as_vector(stats, "qpos_mean")
qpos_std = as_vector(stats, "qpos_std")

validation_base = CableEpisodicDataset(
    split["validation_episode_ids"],
    dataset_root=contract["dataset_root"],
    camera_names=contract["camera_names"],
    norm_stats=stats,
    chunk_size=contract["chunk_size"],
    image_size_hw=contract["image_size_hw"],
    deterministic=True,
)

dataset = AllValidationTimesteps(validation_base)

if len(dataset) != 3160:
    raise RuntimeError(
        f"Expected 3160 validation timesteps, "
        f"found {len(dataset)}"
    )

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=WORKERS,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=2,
)

runtime_config = json.loads(
    POLICY_CONFIG_PATH.read_text(encoding="utf-8")
)

device = torch.device("cuda:0")

policy = construct_policy(
    runtime_config["policy_config"],
    CHECKPOINT.parent,
).to(device)

state_dict = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=True,
)

policy.load_state_dict(
    state_dict,
    strict=True,
)

policy.eval()

gate = AbsoluteActionSafetyGate(
    SAFETY_CONFIG_PATH
)

aggregators = {}

chunk_error_sum = 0.0
chunk_scalar_count = 0
chunk_per_dim_sum = np.zeros(14, dtype=np.float64)
chunk_valid_steps = 0

first_error_sum = 0.0
aggregated_error_sum = 0.0
safe_error_sum = 0.0

aggregated_per_dim_sum = np.zeros(
    14,
    dtype=np.float64,
)

processed = 0
safe_count = 0
safety_rejections = 0
rejection_reasons = Counter()

envelope_clipped_timesteps = 0
step_limited_timesteps = 0

maximum_raw_step = 0.0
maximum_applied_step = 0.0
maximum_gripper_overshoot = 0.0

with torch.inference_mode():
    for batch in loader:
        (
            image,
            qpos_normalized,
            target_normalized,
            is_pad,
            dataset_indices,
            episode_ids,
            timesteps,
        ) = batch

        image = image.to(
            device,
            non_blocking=True,
        )
        qpos_normalized = qpos_normalized.to(
            device,
            non_blocking=True,
        )

        prediction_normalized = policy(
            qpos_normalized,
            image,
        )

        if prediction_normalized.shape[1:] != (60, 14):
            raise RuntimeError(
                "Unexpected prediction shape: "
                f"{tuple(prediction_normalized.shape)}"
            )

        prediction_normalized = (
            prediction_normalized.cpu().numpy()
        )

        qpos_normalized = (
            qpos_normalized.cpu().numpy()
        )

        target_normalized = (
            target_normalized.numpy()
        )

        is_pad = is_pad.numpy().astype(bool)

        prediction = (
            prediction_normalized
            * action_std[None, None, :]
            + action_mean[None, None, :]
        )

        target = (
            target_normalized
            * action_std[None, None, :]
            + action_mean[None, None, :]
        )

        qpos = (
            qpos_normalized
            * qpos_std[None, :]
            + qpos_mean[None, :]
        )

        if not np.isfinite(prediction).all():
            raise RuntimeError(
                "Prediction contains NaN or Inf"
            )

        valid = ~is_pad
        valid_3d = valid[:, :, None]

        absolute_error = np.abs(
            prediction - target
        )

        chunk_error_sum += float(
            np.sum(absolute_error * valid_3d)
        )

        valid_step_count = int(np.sum(valid))
        chunk_valid_steps += valid_step_count
        chunk_scalar_count += valid_step_count * 14

        chunk_per_dim_sum += np.sum(
            absolute_error * valid_3d,
            axis=(0, 1),
        )

        batch_size = prediction.shape[0]

        for index in range(batch_size):
            dataset_index = int(dataset_indices[index])
            episode_id = int(episode_ids[index])
            timestep = int(timesteps[index])

            if dataset_index not in aggregators:
                aggregators[dataset_index] = (
                    TemporalActionAggregator(
                        chunk_size=60,
                        action_dim=14,
                        decay=0.01,
                    )
                )

            aggregator = aggregators[dataset_index]

            predicted_chunk = prediction[index].astype(
                np.float32
            )

            aggregator.add_chunk(
                query_step=timestep,
                actions=predicted_chunk,
            )

            aggregated, _ = aggregator.action_for_step(
                timestep
            )

            aggregated = aggregated.astype(np.float64)
            current_qpos = qpos[index].astype(np.float64)
            ground_truth = target[index, 0].astype(
                np.float64
            )
            raw_first = prediction[index, 0].astype(
                np.float64
            )

            first_error_sum += float(
                np.sum(
                    np.abs(raw_first - ground_truth)
                )
            )

            aggregated_error = np.abs(
                aggregated - ground_truth
            )

            aggregated_error_sum += float(
                np.sum(aggregated_error)
            )

            aggregated_per_dim_sum += aggregated_error

            raw_step = float(
                np.max(
                    np.abs(
                        aggregated - current_qpos
                    )
                )
            )

            maximum_raw_step = max(
                maximum_raw_step,
                raw_step,
            )

            for gripper_index in (6, 13):
                value = aggregated[gripper_index]

                overshoot = max(
                    0.0,
                    -value,
                    value - 1.0,
                )

                maximum_gripper_overshoot = max(
                    maximum_gripper_overshoot,
                    overshoot,
                )

            try:
                safe_target, metadata = gate.filter(
                    current_qpos,
                    aggregated,
                )
            except RuntimeError as error:
                safety_rejections += 1
                rejection_reasons[str(error)] += 1
                processed += 1
                continue

            safe_count += 1

            safe_error_sum += float(
                np.sum(
                    np.abs(
                        safe_target - ground_truth
                    )
                )
            )

            applied_step = float(
                np.max(
                    np.abs(
                        safe_target - current_qpos
                    )
                )
            )

            maximum_applied_step = max(
                maximum_applied_step,
                applied_step,
            )

            if metadata[
                "envelope_clipped_dimensions"
            ]:
                envelope_clipped_timesteps += 1

            if metadata[
                "step_clipped_dimensions"
            ]:
                step_limited_timesteps += 1

            processed += 1

        if (
            processed % 400 < batch_size
            or processed == len(dataset)
        ):
            print(
                f"Processed {processed}/{len(dataset)}",
                flush=True,
            )

if processed != len(dataset):
    raise RuntimeError(
        f"Processed {processed}/{len(dataset)} samples"
    )

sample_scalar_count = len(dataset) * 14

chunk_mae = (
    chunk_error_sum / chunk_scalar_count
)
first_action_mae = (
    first_error_sum / sample_scalar_count
)
aggregated_action_mae = (
    aggregated_error_sum / sample_scalar_count
)

safe_action_mae = (
    safe_error_sum / (safe_count * 14)
    if safe_count
    else None
)

chunk_per_dim_mae = (
    chunk_per_dim_sum / chunk_valid_steps
)

aggregated_per_dim_mae = (
    aggregated_per_dim_sum / len(dataset)
)

status = (
    "passed"
    if safety_rejections == 0
    else "failed"
)

report = {
    "status": status,
    "checkpoint": str(CHECKPOINT),
    "checkpoint_sha256": checkpoint_sha256(
        CHECKPOINT
    ),
    "validation_episodes": len(
        split["validation_episode_ids"]
    ),
    "validation_timesteps": len(dataset),
    "chunk_size": 60,
    "chunk_mae_physical": chunk_mae,
    "first_action_mae_physical": first_action_mae,
    "temporally_aggregated_mae_physical": (
        aggregated_action_mae
    ),
    "safe_action_mae_physical": safe_action_mae,
    "chunk_mae_per_dimension": {
        label: float(value)
        for label, value in zip(
            gate.labels,
            chunk_per_dim_mae,
        )
    },
    "aggregated_mae_per_dimension": {
        label: float(value)
        for label, value in zip(
            gate.labels,
            aggregated_per_dim_mae,
        )
    },
    "safety_rejections": safety_rejections,
    "rejection_reasons": dict(rejection_reasons),
    "envelope_clipped_timesteps": (
        envelope_clipped_timesteps
    ),
    "step_limited_timesteps": (
        step_limited_timesteps
    ),
    "maximum_raw_step": maximum_raw_step,
    "maximum_applied_step": maximum_applied_step,
    "maximum_gripper_overshoot": (
        maximum_gripper_overshoot
    ),
    "checkpoint_loaded": True,
    "robot_commands_enabled": False,
}

REPORT.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print()
print(
    "========== PHASE 10B FULL VALIDATION "
    f"{status.upper()} =========="
)
print(f"Validation episodes:        {len(split['validation_episode_ids'])}")
print(f"Validation timesteps:       {len(dataset)}")
print(f"Chunk MAE:                  {chunk_mae:.6f}")
print(f"Raw first-action MAE:       {first_action_mae:.6f}")
print(f"Aggregated-action MAE:      {aggregated_action_mae:.6f}")

if safe_action_mae is not None:
    print(f"Safety-filtered MAE:        {safe_action_mae:.6f}")

print(f"Safety rejections:          {safety_rejections}")
print(f"Envelope-clipped timesteps: {envelope_clipped_timesteps}")
print(f"Step-limited timesteps:     {step_limited_timesteps}")
print(f"Maximum raw step:           {maximum_raw_step:.6f}")
print(f"Maximum applied step:       {maximum_applied_step:.6f}")
print(f"Maximum gripper overshoot:  {maximum_gripper_overshoot:.6f}")
print("Checkpoint loaded:          yes")
print("Robot commands enabled:     no")
print(f"Report:                     {REPORT}")

if safety_rejections:
    print()
    print("Safety rejection reasons:")

    for reason, count in rejection_reasons.items():
        print(f"  {count:4d} × {reason}")

    raise RuntimeError(
        f"{safety_rejections} validation actions "
        "were rejected by the safety gate"
    )
