#!/usr/bin/env python3
"""
Audit one ROS2 bag used for ManiFlow training.

Reports:
- robot1/robot2 joint names to verify left/right mapping
- raw RGB rate
- accepted synchronized RGB-frame rate using the same 100 ms rule
  as rosbag_to_zarr_stream.py

No robot commands are sent and no files are modified.
"""

import argparse
from pathlib import Path
from statistics import median

import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore


DEFAULT_BAG_ROOT = Path("/home/cartin/rosbag_ws/maniflow dataset")

RGB_TOPIC = "/zed/zed_node/rgb/color/rect/image"
DEPTH_TOPIC = "/zed/zed_node/depth/depth_registered"
CAMERA_INFO_TOPIC = "/zed/zed_node/depth/camera_info"
R1_TOPIC = "/robot1/joint_states"
R2_TOPIC = "/robot2/joint_states"
G1_TOPIC = "/gripper1/joint_states"
G2_TOPIC = "/gripper2/joint_states"

MAX_SYNC_NS = 100_000_000
REQUIRED_LATEST = (
    DEPTH_TOPIC,
    R1_TOPIC,
    R2_TOPIC,
    G1_TOPIC,
    G2_TOPIC,
)

typestore = get_typestore(Stores.ROS2_HUMBLE)


def choose_bag(root: Path, requested: Path | None) -> Path:
    if requested is not None:
        bag = requested.expanduser().resolve()
        if not (bag / "metadata.yaml").exists():
            raise FileNotFoundError(
                f"Not a ROS2 bag directory: {bag}"
            )
        return bag

    bags = sorted(
        path
        for path in root.iterdir()
        if path.is_dir() and (path / "metadata.yaml").exists()
    )
    if not bags:
        raise RuntimeError(f"No bag directories found under {root}")
    return bags[0]


def rate_report(label: str, timestamps_ns: list[int]) -> None:
    print(f"\n=== {label} ===")
    print("frames:", len(timestamps_ns))

    if len(timestamps_ns) < 2:
        print("Not enough timestamps to calculate rate.")
        return

    times = np.asarray(timestamps_ns, dtype=np.int64)
    intervals_s = np.diff(times).astype(np.float64) / 1e9
    positive = intervals_s[intervals_s > 0]

    duration_s = (times[-1] - times[0]) / 1e9
    overall_hz = (len(times) - 1) / duration_s if duration_s > 0 else float("nan")

    print(f"duration: {duration_s:.6f} s")
    print(f"overall rate: {overall_hz:.3f} Hz")
    print(f"median interval: {median(positive):.6f} s")
    print(f"median rate: {1.0 / median(positive):.3f} Hz")
    print(f"minimum interval: {positive.min():.6f} s")
    print(f"maximum interval: {positive.max():.6f} s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bag-root",
        type=Path,
        default=DEFAULT_BAG_ROOT,
    )
    parser.add_argument(
        "--bag",
        type=Path,
        default=None,
        help="Optional exact bag directory. Defaults to the first bag.",
    )
    args = parser.parse_args()

    bag_path = choose_bag(args.bag_root, args.bag)
    print("Bag:", bag_path)

    latest_time = {topic: None for topic in REQUIRED_LATEST}
    camera_info_seen = False

    raw_rgb_times = []
    accepted_rgb_times = []

    first_robot1 = None
    first_robot2 = None
    first_gripper1 = None
    first_gripper2 = None

    with Reader(bag_path) as reader:
        for connection, timestamp, rawdata in reader.messages():
            topic = connection.topic

            if topic not in {
                RGB_TOPIC,
                DEPTH_TOPIC,
                CAMERA_INFO_TOPIC,
                R1_TOPIC,
                R2_TOPIC,
                G1_TOPIC,
                G2_TOPIC,
            }:
                continue

            if topic == CAMERA_INFO_TOPIC:
                camera_info_seen = True
                continue

            if topic in REQUIRED_LATEST:
                latest_time[topic] = timestamp

                if topic in {R1_TOPIC, R2_TOPIC, G1_TOPIC, G2_TOPIC}:
                    msg = typestore.deserialize_cdr(
                        rawdata,
                        connection.msgtype,
                    )
                    if topic == R1_TOPIC and first_robot1 is None:
                        first_robot1 = msg
                    elif topic == R2_TOPIC and first_robot2 is None:
                        first_robot2 = msg
                    elif topic == G1_TOPIC and first_gripper1 is None:
                        first_gripper1 = msg
                    elif topic == G2_TOPIC and first_gripper2 is None:
                        first_gripper2 = msg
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
                for name in REQUIRED_LATEST
            )
            if not too_old:
                accepted_rgb_times.append(timestamp)

    print("\n=== FIRST JOINT-STATE NAMES ===")
    print("robot1:", list(first_robot1.name) if first_robot1 else "<missing>")
    print("robot2:", list(first_robot2.name) if first_robot2 else "<missing>")
    print(
        "gripper1:",
        list(first_gripper1.name) if first_gripper1 else "<missing>",
        "position=",
        list(first_gripper1.position) if first_gripper1 else "<missing>",
    )
    print(
        "gripper2:",
        list(first_gripper2.name) if first_gripper2 else "<missing>",
        "position=",
        list(first_gripper2.position) if first_gripper2 else "<missing>",
    )

    rate_report("RAW RGB RATE", raw_rgb_times)
    rate_report("ACCEPTED SYNCHRONIZED FRAME RATE", accepted_rgb_times)

    print("\nAccepted/raw RGB frames:",
          f"{len(accepted_rgb_times)}/{len(raw_rgb_times)}")


if __name__ == "__main__":
    main()
