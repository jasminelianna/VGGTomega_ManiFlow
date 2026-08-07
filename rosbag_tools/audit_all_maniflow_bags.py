#!/usr/bin/env python3
"""
Audit all ROS2 bags used for ManiFlow training.

For each bag, reports:
- raw RGB frame count
- synchronized accepted frame count
- nominal median accepted-frame rate
- expected Zarr samples (= accepted frames - 1)

At the end, compares the expected total sample count against the
actual Zarr dataset length.

No robot commands are sent and no files are modified.
"""

from pathlib import Path
from statistics import median

import numpy as np
import zarr
from rosbags.rosbag2 import Reader


BAG_ROOT = Path("/home/cartin/rosbag_ws/maniflow dataset")
ZARR_PATH = Path(
    "/home/cartin/ManiFlow_Policy/ManiFlow/data/cable_disentangle.zarr"
)

RGB_TOPIC = "/zed/zed_node/rgb/color/rect/image"
DEPTH_TOPIC = "/zed/zed_node/depth/depth_registered"
CAMERA_INFO_TOPIC = "/zed/zed_node/depth/camera_info"
R1_TOPIC = "/robot1/joint_states"
R2_TOPIC = "/robot2/joint_states"
G1_TOPIC = "/gripper1/joint_states"
G2_TOPIC = "/gripper2/joint_states"

MAX_SYNC_NS = 100_000_000

LATEST_TOPICS = (
    DEPTH_TOPIC,
    R1_TOPIC,
    R2_TOPIC,
    G1_TOPIC,
    G2_TOPIC,
)


def hz_from_timestamps(timestamps):
    if len(timestamps) < 2:
        return float("nan"), float("nan")

    times = np.asarray(timestamps, dtype=np.int64)
    intervals = np.diff(times).astype(np.float64) / 1e9
    positive = intervals[intervals > 0]

    duration = (times[-1] - times[0]) / 1e9
    overall_hz = (
        (len(times) - 1) / duration
        if duration > 0
        else float("nan")
    )
    median_hz = (
        1.0 / median(positive)
        if len(positive) > 0
        else float("nan")
    )
    return overall_hz, median_hz


def audit_bag(bag_path):
    latest_time = {topic: None for topic in LATEST_TOPICS}
    camera_info_seen = False

    raw_rgb_times = []
    accepted_rgb_times = []

    with Reader(bag_path) as reader:
        for connection, timestamp, _ in reader.messages():
            topic = connection.topic

            if topic == CAMERA_INFO_TOPIC:
                camera_info_seen = True
                continue

            if topic in latest_time:
                latest_time[topic] = timestamp
                continue

            if topic != RGB_TOPIC:
                continue

            raw_rgb_times.append(timestamp)

            if not camera_info_seen:
                continue
            if any(value is None for value in latest_time.values()):
                continue

            too_old = any(
                timestamp - latest_time[name] > MAX_SYNC_NS
                for name in LATEST_TOPICS
            )

            if not too_old:
                accepted_rgb_times.append(timestamp)

    raw_overall_hz, raw_median_hz = hz_from_timestamps(
        raw_rgb_times
    )
    accepted_overall_hz, accepted_median_hz = hz_from_timestamps(
        accepted_rgb_times
    )

    expected_samples = max(len(accepted_rgb_times) - 1, 0)

    return {
        "raw_frames": len(raw_rgb_times),
        "accepted_frames": len(accepted_rgb_times),
        "expected_samples": expected_samples,
        "raw_overall_hz": raw_overall_hz,
        "raw_median_hz": raw_median_hz,
        "accepted_overall_hz": accepted_overall_hz,
        "accepted_median_hz": accepted_median_hz,
    }


def main():
    bags = sorted(
        path
        for path in BAG_ROOT.iterdir()
        if path.is_dir() and (path / "metadata.yaml").exists()
    )

    if not bags:
        raise RuntimeError(f"No bags found under {BAG_ROOT}")

    print("Bags found:", len(bags))
    print()

    results = []

    for index, bag_path in enumerate(bags, start=1):
        result = audit_bag(bag_path)
        results.append(result)

        print(
            f"{index:03d}/{len(bags):03d} "
            f"{bag_path.name}: "
            f"raw={result['raw_frames']}, "
            f"accepted={result['accepted_frames']}, "
            f"expected_zarr={result['expected_samples']}, "
            f"accepted_median_hz={result['accepted_median_hz']:.3f}, "
            f"accepted_overall_hz={result['accepted_overall_hz']:.3f}"
        )

    expected_total = sum(
        item["expected_samples"] for item in results
    )
    accepted_total = sum(
        item["accepted_frames"] for item in results
    )
    raw_total = sum(
        item["raw_frames"] for item in results
    )

    valid_median_rates = np.asarray(
        [
            item["accepted_median_hz"]
            for item in results
            if np.isfinite(item["accepted_median_hz"])
        ],
        dtype=np.float64,
    )

    root = zarr.open(str(ZARR_PATH), mode="r")
    actual_zarr_samples = int(root["data/state"].shape[0])
    actual_episodes = int(root["meta/episode_ends"].shape[0])

    print("\n=== SUMMARY ===")
    print("bag count:", len(bags))
    print("raw RGB frames total:", raw_total)
    print("accepted synchronized frames total:", accepted_total)
    print("expected Zarr samples total:", expected_total)
    print("actual Zarr samples:", actual_zarr_samples)
    print("actual Zarr episodes:", actual_episodes)

    if len(valid_median_rates) > 0:
        print(
            "median of per-bag accepted median rates:",
            f"{np.median(valid_median_rates):.3f} Hz",
        )
        print(
            "minimum per-bag accepted median rate:",
            f"{np.min(valid_median_rates):.3f} Hz",
        )
        print(
            "maximum per-bag accepted median rate:",
            f"{np.max(valid_median_rates):.3f} Hz",
        )

    print("\n=== CONSISTENCY CHECK ===")
    if expected_total == actual_zarr_samples:
        print("PASS: expected sample total matches the Zarr dataset.")
    else:
        print(
            "MISMATCH:",
            f"expected {expected_total},",
            f"but Zarr contains {actual_zarr_samples}.",
        )

    if len(bags) == actual_episodes:
        print("PASS: bag count matches Zarr episode count.")
    else:
        print(
            "MISMATCH:",
            f"{len(bags)} bags,",
            f"but Zarr contains {actual_episodes} episodes.",
        )


if __name__ == "__main__":
    main()
