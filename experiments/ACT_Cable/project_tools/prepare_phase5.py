#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import pickle
import re
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np


DATASET_ROOT = Path(
    "/media/cartin/T7 Shield/act_cable_hdf5_abs"
)
MANIFEST_PATH = Path(
    "/home/cartin/workspaces/ACT_Cable/contracts/"
    "episode_manifest.json"
)
CONTRACT_ROOT = Path(
    "/home/cartin/workspaces/ACT_Cable/contracts"
)

SPLIT_PATH = CONTRACT_ROOT / "act_train_val_split.json"
STATS_PATH = CONTRACT_ROOT / "dataset_stats.pkl"
REPORT_PATH = CONTRACT_ROOT / "phase5_dataset_preparation.json"
TRAINING_CONTRACT_PATH = (
    CONTRACT_ROOT / "act_training_contract.json"
)

SEED = 42
TRAIN_RATIO = 0.8
TARGET_CHUNK_SECONDS = 2.0


def recording_date(bag_name: str) -> str:
    match = re.match(r"session_(\d{8})_", bag_name)

    if match is None:
        raise RuntimeError(
            f"Cannot determine recording date from {bag_name}"
        )

    return match.group(1)


def load_episode(
    episode_index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = DATASET_ROOT / f"episode_{episode_index}.hdf5"

    if not path.is_file():
        raise FileNotFoundError(path)

    with h5py.File(path, "r") as file:
        qpos = np.asarray(
            file["observations/qpos"][:],
            dtype=np.float32,
        )
        action = np.asarray(
            file["action"][:],
            dtype=np.float32,
        )
        timestamps = np.asarray(
            file["timestamp_ns"][:],
            dtype=np.int64,
        )

    if qpos.ndim != 2 or qpos.shape[1] != 14:
        raise RuntimeError(
            f"Episode {episode_index}: qpos shape {qpos.shape}"
        )

    if action.shape != qpos.shape:
        raise RuntimeError(
            f"Episode {episode_index}: action shape "
            f"{action.shape} != qpos shape {qpos.shape}"
        )

    if timestamps.shape != (len(qpos),):
        raise RuntimeError(
            f"Episode {episode_index}: timestamp shape "
            f"{timestamps.shape}"
        )

    if not np.isfinite(qpos).all():
        raise RuntimeError(
            f"Episode {episode_index}: non-finite qpos"
        )

    if not np.isfinite(action).all():
        raise RuntimeError(
            f"Episode {episode_index}: non-finite action"
        )

    if np.any(np.diff(timestamps) <= 0):
        raise RuntimeError(
            f"Episode {episode_index}: invalid timestamps"
        )

    return qpos, action, timestamps


def main() -> None:
    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    episodes = manifest["episodes"]

    if len(episodes) != 100:
        raise RuntimeError(
            f"Expected 100 episodes, found {len(episodes)}"
        )

    groups: dict[str, list[int]] = defaultdict(list)

    for item in episodes:
        index = int(item["episode_index"])
        date = recording_date(str(item["bag_name"]))
        groups[date].append(index)

    print("Recording-date groups:")
    for date, indices in sorted(groups.items()):
        print(f"  {date}: {len(indices)} episodes")

    if set(groups) != {"20260609", "20260622"}:
        raise RuntimeError(
            f"Unexpected recording-date groups: {sorted(groups)}"
        )

    rng = np.random.default_rng(SEED)

    train_ids: list[int] = []
    val_ids: list[int] = []
    split_by_date = {}

    for date, indices in sorted(groups.items()):
        indices_array = np.asarray(
            sorted(indices),
            dtype=np.int64,
        )
        shuffled = rng.permutation(indices_array)

        train_count = int(
            round(len(indices_array) * TRAIN_RATIO)
        )

        date_train = sorted(
            int(value)
            for value in shuffled[:train_count]
        )
        date_val = sorted(
            int(value)
            for value in shuffled[train_count:]
        )

        train_ids.extend(date_train)
        val_ids.extend(date_val)

        split_by_date[date] = {
            "train": date_train,
            "validation": date_val,
        }

    train_ids = sorted(train_ids)
    val_ids = sorted(val_ids)

    if len(train_ids) != 80:
        raise RuntimeError(
            f"Expected 80 training episodes, got {len(train_ids)}"
        )

    if len(val_ids) != 20:
        raise RuntimeError(
            f"Expected 20 validation episodes, got {len(val_ids)}"
        )

    if set(train_ids) & set(val_ids):
        raise RuntimeError(
            "Training and validation splits overlap"
        )

    if sorted(train_ids + val_ids) != list(range(100)):
        raise RuntimeError(
            "Split does not contain exactly episodes 0–99"
        )

    split = {
        "version": 1,
        "seed": SEED,
        "strategy": (
            "80/20 episode split stratified by recording date"
        ),
        "train_episode_ids": train_ids,
        "validation_episode_ids": val_ids,
        "by_recording_date": split_by_date,
    }

    SPLIT_PATH.write_text(
        json.dumps(split, indent=2),
        encoding="utf-8",
    )

    train_qpos_parts = []
    train_action_parts = []

    all_dt_ns = []
    episode_lengths = []
    episode_durations = []

    train_sample_count = 0
    validation_sample_count = 0

    example_qpos = None

    for episode_index in range(100):
        qpos, action, timestamps = load_episode(
            episode_index
        )

        length = len(qpos)
        duration_seconds = float(
            (timestamps[-1] - timestamps[0]) / 1e9
        )

        episode_lengths.append(length)
        episode_durations.append(duration_seconds)
        all_dt_ns.append(np.diff(timestamps))

        if episode_index in train_ids:
            train_qpos_parts.append(qpos)
            train_action_parts.append(action)
            train_sample_count += length

            if example_qpos is None:
                example_qpos = qpos.copy()
        else:
            validation_sample_count += length

    train_qpos = np.concatenate(
        train_qpos_parts,
        axis=0,
    )
    train_action = np.concatenate(
        train_action_parts,
        axis=0,
    )

    qpos_mean = train_qpos.mean(
        axis=0,
        dtype=np.float64,
    )
    action_mean = train_action.mean(
        axis=0,
        dtype=np.float64,
    )

    qpos_std = train_qpos.std(
        axis=0,
        ddof=1,
        dtype=np.float64,
    )
    action_std = train_action.std(
        axis=0,
        ddof=1,
        dtype=np.float64,
    )

    # Match ACT's minimum standard-deviation clipping.
    qpos_std = np.clip(qpos_std, 1e-2, None)
    action_std = np.clip(action_std, 1e-2, None)

    stats = {
        "action_mean": action_mean.astype(np.float32),
        "action_std": action_std.astype(np.float32),
        "qpos_mean": qpos_mean.astype(np.float32),
        "qpos_std": qpos_std.astype(np.float32),
        "example_qpos": example_qpos,
    }

    with STATS_PATH.open("wb") as file:
        pickle.dump(
            stats,
            file,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    all_dt_ns_array = np.concatenate(all_dt_ns)
    episode_lengths_array = np.asarray(episode_lengths)
    episode_durations_array = np.asarray(
        episode_durations,
        dtype=np.float64,
    )

    median_dt_seconds = float(
        np.median(all_dt_ns_array) / 1e9
    )
    median_frequency_hz = float(
        1.0 / median_dt_seconds
    )

    raw_chunk_size = int(
        round(
            TARGET_CHUNK_SECONDS
            * median_frequency_hz
        )
    )

    # Use a convenient multiple of four.
    chunk_size = int(
        ((raw_chunk_size + 3) // 4) * 4
    )

    chunk_duration_seconds = float(
        chunk_size / median_frequency_hz
    )

    split_sha256 = hashlib.sha256(
        SPLIT_PATH.read_bytes()
    ).hexdigest()

    report = {
        "status": "passed",
        "dataset_root": str(DATASET_ROOT),
        "split_seed": SEED,
        "train_episode_count": len(train_ids),
        "validation_episode_count": len(val_ids),
        "train_sample_count": train_sample_count,
        "validation_sample_count": validation_sample_count,
        "total_sample_count": (
            train_sample_count
            + validation_sample_count
        ),
        "episode_length": {
            "minimum": int(episode_lengths_array.min()),
            "median": float(
                np.median(episode_lengths_array)
            ),
            "maximum": int(episode_lengths_array.max()),
        },
        "episode_duration_seconds": {
            "minimum": float(
                episode_durations_array.min()
            ),
            "median": float(
                np.median(episode_durations_array)
            ),
            "maximum": float(
                episode_durations_array.max()
            ),
        },
        "median_sample_interval_seconds": (
            median_dt_seconds
        ),
        "median_sample_frequency_hz": (
            median_frequency_hz
        ),
        "target_chunk_duration_seconds": (
            TARGET_CHUNK_SECONDS
        ),
        "raw_chunk_size": raw_chunk_size,
        "selected_chunk_size": chunk_size,
        "selected_chunk_duration_seconds": (
            chunk_duration_seconds
        ),
        "qpos_mean": stats["qpos_mean"].tolist(),
        "qpos_std": stats["qpos_std"].tolist(),
        "action_mean": stats["action_mean"].tolist(),
        "action_std": stats["action_std"].tolist(),
    }

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    training_contract = {
        "version": 1,
        "experiment_name": "ACT-RGB1-Absolute",
        "dataset_root": str(DATASET_ROOT),
        "split_path": str(SPLIT_PATH),
        "split_sha256": split_sha256,
        "dataset_stats_path": str(STATS_PATH),
        "camera_names": ["zed"],
        "image_shape_hwc": [540, 960, 3],
        "state_dimension": 14,
        "action_dimension": 14,
        "action_semantics": (
            "next absolute measured robot state"
        ),
        "chunk_size": chunk_size,
        "approximate_chunk_duration_seconds": (
            chunk_duration_seconds
        ),
        "median_sample_frequency_hz": (
            median_frequency_hz
        ),
        "train_episode_ids": train_ids,
        "validation_episode_ids": val_ids,
    }

    TRAINING_CONTRACT_PATH.write_text(
        json.dumps(training_contract, indent=2),
        encoding="utf-8",
    )

    print()
    print("========== PHASE 5 DATA PREPARATION PASSED ==========")
    print(f"Training episodes:      {len(train_ids)}")
    print(f"Validation episodes:    {len(val_ids)}")
    print(f"Training samples:       {train_sample_count}")
    print(f"Validation samples:     {validation_sample_count}")
    print(
        f"Total samples:          "
        f"{train_sample_count + validation_sample_count}"
    )
    print(
        f"Median frequency:       "
        f"{median_frequency_hz:.3f} Hz"
    )
    print(f"Selected chunk size:    {chunk_size}")
    print(
        f"Approx. chunk duration: "
        f"{chunk_duration_seconds:.3f} seconds"
    )
    print(f"Split:                  {SPLIT_PATH}")
    print(f"Statistics:             {STATS_PATH}")
    print(f"Report:                 {REPORT_PATH}")
    print(
        f"Training contract:      "
        f"{TRAINING_CONTRACT_PATH}"
    )


if __name__ == "__main__":
    main()
