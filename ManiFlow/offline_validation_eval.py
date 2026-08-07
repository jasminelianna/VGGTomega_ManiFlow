#!/usr/bin/env python3
"""
Offline validation for the trained ManiFlow cable-disentangling policy.

This script:
- loads the epoch-99 checkpoint;
- selects the same two held-out validation episodes used during training;
- runs inference on several windows from each episode;
- compares predictions against recorded next-step actions;
- reports smoothness, range violations, and inference speed;
- never sends commands to either robot.
"""

import importlib
import inspect
import time
from pathlib import Path

import dill
import numpy as np
import torch
import zarr

from maniflow.common.sampler import get_val_mask


CHECKPOINT = Path(
    "/home/cartin/ManiFlow_Policy/ManiFlow/data/outputs/"
    "cable_train_fixed/checkpoints/epoch99_final.ckpt"
)

ZARR_PATH = Path(
    "/home/cartin/ManiFlow_Policy/ManiFlow/data/cable_disentangle.zarr"
)

WINDOWS_PER_EPISODE = 8
VALIDATION_RATIO = 0.02
VALIDATION_SEED = 0


def find_workspace_class():
    """Find the concrete workspace class in the training module."""
    module = importlib.import_module(
        "maniflow.workspace.train_maniflow_robotwin_workspace"
    )

    candidates = []
    for obj in vars(module).values():
        if (
            inspect.isclass(obj)
            and obj.__module__ == module.__name__
            and hasattr(obj, "load_payload")
            and hasattr(obj, "create_from_checkpoint")
        ):
            candidates.append(obj)

    if len(candidates) != 1:
        names = [candidate.__name__ for candidate in candidates]
        raise RuntimeError(
            f"Expected exactly one workspace class, found: {names}"
        )

    return candidates[0]


def load_policy(device: torch.device):
    """Load only the model and EMA model state needed for inference."""
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    print("Loading checkpoint:", CHECKPOINT)

    payload = torch.load(
        CHECKPOINT,
        pickle_module=dill,
        map_location="cpu",
    )

    workspace_class = find_workspace_class()
    workspace = workspace_class(payload["cfg"])

    excluded = tuple(
        key
        for key in payload["state_dicts"].keys()
        if key not in {"model", "ema_model"}
    )

    workspace.load_payload(
        payload,
        exclude_keys=excluded,
        include_keys=(),
    )

    policy = (
        workspace.ema_model
        if getattr(workspace, "ema_model", None) is not None
        else workspace.model
    )

    policy.to(device)
    policy.eval()

    print("Policy:", type(policy).__name__)
    print("Using EMA:", getattr(workspace, "ema_model", None) is not None)

    return policy


def main():
    if not ZARR_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {ZARR_PATH}")

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 72)
    print("ManiFlow held-out validation evaluation")
    print("=" * 72)
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    policy = load_policy(device)

    root = zarr.open(str(ZARR_PATH), mode="r")

    point_cloud = root["data/point_cloud"]
    state = root["data/state"]
    action = root["data/action"]

    episode_ends = np.asarray(
        root["meta/episode_ends"][:],
        dtype=np.int64,
    )
    episode_starts = np.concatenate(([0], episode_ends[:-1]))

    val_mask = get_val_mask(
        n_episodes=len(episode_ends),
        val_ratio=VALIDATION_RATIO,
        seed=VALIDATION_SEED,
    )
    val_episodes = np.flatnonzero(val_mask)

    print("Validation episodes:", val_episodes.tolist())

    all_actions = np.asarray(action[:], dtype=np.float32)
    demonstrated_min = all_actions.min(axis=0)
    demonstrated_max = all_actions.max(axis=0)

    all_errors = []
    arm_errors = []
    gripper_errors = []
    first_jumps = []
    consecutive_changes = []
    inference_times = []
    range_violations = []

    arm_indices = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    gripper_indices = [6, 13]

    window_count = 0

    for episode in val_episodes:
        episode_start = int(episode_starts[episode])
        episode_end = int(episode_ends[episode])

        # Two observations are consumed. predict_action returns 15 actions.
        last_start = episode_end - 16

        starts = np.unique(
            np.linspace(
                episode_start,
                last_start,
                num=WINDOWS_PER_EPISODE,
                dtype=np.int64,
            )
        )

        print(
            f"\nEpisode {episode}: frames "
            f"{episode_start}-{episode_end - 1}"
        )

        for start in starts:
            pc_np = np.asarray(
                point_cloud[start:start + 2],
                dtype=np.float32,
            )[None, ...]

            state_np = np.asarray(
                state[start:start + 2],
                dtype=np.float32,
            )[None, ...]

            observation = {
                "point_cloud": torch.from_numpy(pc_np).to(device),
                "agent_pos": torch.from_numpy(state_np).to(device),
            }

            seed = 1000 + window_count
            torch.manual_seed(seed)
            np.random.seed(seed)

            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
                torch.cuda.synchronize()

            start_time = time.perf_counter()

            with torch.inference_mode():
                result = policy.predict_action(observation)

            if device.type == "cuda":
                torch.cuda.synchronize()

            elapsed = time.perf_counter() - start_time

            prediction = (
                result["action"][0]
                .detach()
                .cpu()
                .numpy()
            )

            if not np.isfinite(prediction).all():
                raise RuntimeError(
                    f"Non-finite prediction at frame {start}"
                )

            target = np.asarray(
                action[start + 1:start + 1 + prediction.shape[0]],
                dtype=np.float32,
            )

            if prediction.shape != target.shape:
                raise RuntimeError(
                    f"Prediction shape {prediction.shape} does not match "
                    f"target shape {target.shape}"
                )

            abs_error = np.abs(prediction - target)
            current_state = state_np[0, -1]
            first_jump = np.abs(prediction[0] - current_state)

            below = np.maximum(
                demonstrated_min[None, :] - prediction,
                0.0,
            )
            above = np.maximum(
                prediction - demonstrated_max[None, :],
                0.0,
            )
            violations = np.maximum(below, above)

            all_errors.append(abs_error.reshape(-1))
            arm_errors.append(
                abs_error[:, arm_indices].reshape(-1)
            )
            gripper_errors.append(
                abs_error[:, gripper_indices].reshape(-1)
            )
            first_jumps.append(first_jump.reshape(-1))
            range_violations.append(violations.reshape(-1))
            inference_times.append(elapsed)

            if prediction.shape[0] > 1:
                consecutive_changes.append(
                    np.abs(np.diff(prediction, axis=0)).reshape(-1)
                )

            print(
                f"  frame {start:5d}: "
                f"MAE={abs_error.mean():.6f}, "
                f"max_error={abs_error.max():.6f}, "
                f"first_jump={first_jump.max():.6f}, "
                f"inference={elapsed:.4f}s"
            )

            window_count += 1

    all_errors = np.concatenate(all_errors)
    arm_errors = np.concatenate(arm_errors)
    gripper_errors = np.concatenate(gripper_errors)
    first_jumps = np.concatenate(first_jumps)
    range_violations = np.concatenate(range_violations)
    inference_times = np.asarray(inference_times)

    if consecutive_changes:
        consecutive_changes = np.concatenate(consecutive_changes)
    else:
        consecutive_changes = np.asarray([], dtype=np.float32)

    print("\n" + "=" * 72)
    print("VALIDATION SUMMARY")
    print("=" * 72)
    print("Windows tested:", window_count)
    print("All predictions finite: True")
    print("Overall action MAE:", float(all_errors.mean()))
    print("Arm-joint MAE:", float(arm_errors.mean()))
    print("Gripper MAE:", float(gripper_errors.mean()))
    print("Maximum absolute prediction error:", float(all_errors.max()))
    print("Mean absolute first-action jump:", float(first_jumps.mean()))
    print("Maximum absolute first-action jump:", float(first_jumps.max()))

    if consecutive_changes.size:
        print(
            "Mean consecutive-action change:",
            float(consecutive_changes.mean()),
        )
        print(
            "Maximum consecutive-action change:",
            float(consecutive_changes.max()),
        )

    print(
        "Predicted values outside demonstrated ranges:",
        int(np.count_nonzero(range_violations)),
        "/",
        int(range_violations.size),
    )
    print(
        "Largest demonstrated-range violation:",
        float(range_violations.max()),
    )
    print(
        "Mean inference time:",
        float(inference_times.mean()),
        "seconds",
    )
    print(
        "Median inference time:",
        float(np.median(inference_times)),
        "seconds",
    )

    print("\nNo robot commands were sent.")
    print("=" * 72)


if __name__ == "__main__":
    main()
