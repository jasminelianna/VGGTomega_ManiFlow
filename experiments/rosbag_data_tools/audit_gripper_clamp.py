#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from rosbag2_py import (
    ConverterOptions,
    SequentialReader,
    StorageFilter,
    StorageOptions,
)


def find_bags(root: Path) -> list[Path]:
    """Find ROS 2 bag directories by locating metadata.yaml files."""
    root = root.expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(f"Input root does not exist: {root}")

    if (root / "metadata.yaml").is_file():
        return [root]

    return sorted({p.parent for p in root.rglob("metadata.yaml")})


def read_bag_start_ns(bag_dir: Path) -> Optional[int]:
    """Read the bag's absolute starting timestamp from metadata.yaml."""
    metadata_path = bag_dir / "metadata.yaml"

    try:
        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = yaml.safe_load(f)

        return int(
            metadata["rosbag2_bagfile_information"]
            ["starting_time"]
            ["nanoseconds_since_epoch"]
        )
    except Exception:
        return None


def first_sustained_crossing(
    values: np.ndarray,
    threshold: float,
    required_samples: int = 3,
) -> Optional[int]:
    """Find the first index with several consecutive values above threshold."""
    if len(values) < required_samples:
        return None

    for i in range(len(values) - required_samples + 1):
        window = values[i : i + required_samples]
        if np.all(window >= threshold):
            return i

    return None


def format_offset(timestamp_ns: Optional[int], start_ns: int) -> str:
    if timestamp_ns is None:
        return "NONE"
    return f"{(timestamp_ns - start_ns) / 1e9:.3f}"


def analyze_topic(
    timestamps: list[int],
    positions: list[tuple[float, ...]],
    bag_start_ns: int,
) -> Optional[dict]:
    if len(timestamps) < 5:
        return None

    max_dimension = max((len(p) for p in positions), default=0)
    if max_dimension == 0:
        return None

    best = None

    # Some gripper JointState messages contain multiple coupled joint values.
    # Select the position index with the clearest positive open-to-closed rise.
    for joint_index in range(max_dimension):
        valid_timestamps = []
        valid_values = []

        for timestamp, position in zip(timestamps, positions):
            if joint_index >= len(position):
                continue

            value = float(position[joint_index])
            if not math.isfinite(value):
                continue

            valid_timestamps.append(timestamp)
            valid_values.append(value)

        if len(valid_values) < 5:
            continue

        ts = np.asarray(valid_timestamps, dtype=np.int64)
        values = np.asarray(valid_values, dtype=np.float64)

        baseline_count = max(5, min(50, len(values) // 10))
        baseline = float(np.median(values[:baseline_count]))
        peak = float(np.max(values))
        positive_excursion = peak - baseline

        candidate = {
            "joint_index": joint_index,
            "timestamps": ts,
            "values": values,
            "baseline": baseline,
            "peak": peak,
            "positive_excursion": positive_excursion,
        }

        if best is None or positive_excursion > best["positive_excursion"]:
            best = candidate

    if best is None:
        return None

    ts = best["timestamps"]
    values = best["values"]
    baseline = best["baseline"]
    peak = best["peak"]
    excursion = best["positive_excursion"]

    minimum = float(np.min(values))
    maximum = float(np.max(values))

    # Candidate beginning of gripper movement.
    onset_timestamp_ns = None

    # Candidate point at which the gripper is substantially closed.
    closed_timestamp_ns = None

    if excursion > 1e-6:
        onset_threshold = baseline + 0.15 * excursion
        closed_threshold = baseline + 0.80 * excursion

        onset_index = first_sustained_crossing(values, onset_threshold)
        closed_index = first_sustained_crossing(values, closed_threshold)

        if onset_index is not None:
            onset_timestamp_ns = int(ts[onset_index])

        if closed_index is not None:
            closed_timestamp_ns = int(ts[closed_index])
    else:
        onset_threshold = baseline
        closed_threshold = baseline

    if len(values) >= 2:
        rises = np.diff(values)
        largest_rise_index = int(np.argmax(rises))
        largest_rise = float(rises[largest_rise_index])
        largest_rise_timestamp_ns = int(ts[largest_rise_index + 1])
    else:
        largest_rise = 0.0
        largest_rise_timestamp_ns = None

    return {
        "joint_index": best["joint_index"],
        "samples": len(values),
        "minimum": minimum,
        "maximum": maximum,
        "baseline": baseline,
        "peak": peak,
        "excursion": excursion,
        "onset_threshold": onset_threshold,
        "closed_threshold": closed_threshold,
        "onset_timestamp_ns": onset_timestamp_ns,
        "closed_timestamp_ns": closed_timestamp_ns,
        "largest_rise": largest_rise,
        "largest_rise_timestamp_ns": largest_rise_timestamp_ns,
        "onset_offset_s": format_offset(onset_timestamp_ns, bag_start_ns),
        "closed_offset_s": format_offset(closed_timestamp_ns, bag_start_ns),
        "largest_rise_offset_s": format_offset(
            largest_rise_timestamp_ns,
            bag_start_ns,
        ),
    }


def audit_bag(bag_dir: Path) -> list[dict]:
    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=str(bag_dir), storage_id="sqlite3"),
        ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )

    topic_types = {
        topic.name: topic.type
        for topic in reader.get_all_topics_and_types()
    }

    gripper_topics = sorted(
        topic_name
        for topic_name, topic_type in topic_types.items()
        if topic_type == "sensor_msgs/msg/JointState"
        and (
            "gripper" in topic_name.lower()
            or "robotiq" in topic_name.lower()
        )
    )

    if not gripper_topics:
        return [{
            "bag": str(bag_dir),
            "topic": "NO_GRIPPER_JOINTSTATE_TOPIC_FOUND",
            "status": "ERROR",
        }]

    reader.set_filter(StorageFilter(topics=gripper_topics))

    message_classes = {
        topic: get_message(topic_types[topic])
        for topic in gripper_topics
    }

    series = {
        topic: {
            "timestamps": [],
            "positions": [],
        }
        for topic in gripper_topics
    }

    while reader.has_next():
        topic, serialized_data, timestamp_ns = reader.read_next()

        try:
            message = deserialize_message(
                serialized_data,
                message_classes[topic],
            )
        except Exception as exc:
            print(
                f"WARNING: failed to deserialize {topic} in "
                f"{bag_dir.name}: {exc}"
            )
            continue

        series[topic]["timestamps"].append(int(timestamp_ns))
        series[topic]["positions"].append(tuple(message.position))

    metadata_start_ns = read_bag_start_ns(bag_dir)

    all_gripper_timestamps = [
        timestamp
        for topic_data in series.values()
        for timestamp in topic_data["timestamps"]
    ]

    if metadata_start_ns is not None:
        bag_start_ns = metadata_start_ns
    elif all_gripper_timestamps:
        bag_start_ns = min(all_gripper_timestamps)
    else:
        bag_start_ns = 0

    rows = []

    for topic in gripper_topics:
        result = analyze_topic(
            series[topic]["timestamps"],
            series[topic]["positions"],
            bag_start_ns,
        )

        if result is None:
            rows.append({
                "bag": str(bag_dir),
                "topic": topic,
                "status": "INSUFFICIENT_DATA",
            })
            continue

        row = {
            "bag": str(bag_dir),
            "bag_name": bag_dir.name,
            "topic": topic,
            "status": "OK",
            "bag_start_ns": bag_start_ns,
            **result,
        }
        rows.append(row)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Audit gripper JointState signals and locate candidate "
            "right-gripper closing timestamps."
        )
    )
    parser.add_argument(
        "--roots",
        nargs="+",
        required=True,
        help="Source directories containing ROS 2 bag directories.",
    )
    parser.add_argument(
        "--csv",
        required=True,
        help="Output CSV path.",
    )
    args = parser.parse_args()

    all_bags = []

    for root_string in args.roots:
        root = Path(root_string)
        bags = find_bags(root)
        print(f"{root}: found {len(bags)} bag(s)")
        all_bags.extend(bags)

    all_bags = sorted(set(all_bags))

    if not all_bags:
        raise RuntimeError("No ROS 2 bags containing metadata.yaml were found.")

    rows = []

    for index, bag_dir in enumerate(all_bags, start=1):
        print()
        print(f"[{index}/{len(all_bags)}] {bag_dir}")

        try:
            bag_rows = audit_bag(bag_dir)
        except Exception as exc:
            print(f"  ERROR: {exc}")
            rows.append({
                "bag": str(bag_dir),
                "bag_name": bag_dir.name,
                "topic": "",
                "status": f"ERROR: {exc}",
            })
            continue

        rows.extend(bag_rows)

        for row in bag_rows:
            if row.get("status") != "OK":
                print(
                    f"  {row.get('topic', 'UNKNOWN')}: "
                    f"{row.get('status')}"
                )
                continue

            print(
                f"  topic: {row['topic']}\n"
                f"    selected position index : {row['joint_index']}\n"
                f"    samples                 : {row['samples']}\n"
                f"    min / max               : "
                f"{row['minimum']:.6f} / {row['maximum']:.6f}\n"
                f"    early baseline / peak   : "
                f"{row['baseline']:.6f} / {row['peak']:.6f}\n"
                f"    positive excursion      : {row['excursion']:.6f}\n"
                f"    onset candidate, 15%    : "
                f"{row['onset_offset_s']} s\n"
                f"    closed candidate, 80%   : "
                f"{row['closed_offset_s']} s\n"
                f"    largest single rise     : "
                f"{row['largest_rise']:.6f} at "
                f"{row['largest_rise_offset_s']} s"
            )

    csv_path = Path(args.csv).expanduser().resolve()
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = sorted({
        key
        for row in rows
        for key in row.keys()
    })

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print()
    print("=" * 72)
    print(f"Audited bags : {len(all_bags)}")
    print(f"CSV written  : {csv_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
