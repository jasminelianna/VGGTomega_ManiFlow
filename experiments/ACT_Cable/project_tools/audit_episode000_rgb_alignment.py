#!/usr/bin/env python3

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import rosbag2_py
import zarr
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


MANIFEST_PATH = Path(
    "/home/cartin/workspaces/ACT_Cable/contracts/"
    "episode_manifest.json"
)

REPORT_PATH = Path(
    "/home/cartin/workspaces/ACT_Cable/contracts/"
    "episode000_rgb_alignment.json"
)


def find_zarr_array(
    root: zarr.Group,
    candidates: list[str],
) -> tuple[Any, str]:
    for key in candidates:
        try:
            value = root[key]
        except (KeyError, TypeError):
            continue

        if hasattr(value, "shape"):
            return value, key

    raise KeyError(
        f"Could not find any Zarr array from: {candidates}"
    )


def nearest_matches(
    targets: np.ndarray,
    sources: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if sources.ndim != 1 or len(sources) == 0:
        raise ValueError("Source timestamp array is empty")

    insertion = np.searchsorted(sources, targets)

    right_index = np.clip(
        insertion,
        0,
        len(sources) - 1,
    )

    left_index = np.clip(
        insertion - 1,
        0,
        len(sources) - 1,
    )

    right_difference = np.abs(
        sources[right_index] - targets
    )

    left_difference = np.abs(
        sources[left_index] - targets
    )

    use_left = left_difference <= right_difference

    chosen_index = np.where(
        use_left,
        left_index,
        right_index,
    )

    matched = sources[chosen_index]
    difference = np.abs(matched - targets)

    return matched, difference


def summarize_ns(differences_ns: np.ndarray) -> dict[str, float]:
    differences_ms = differences_ns.astype(
        np.float64
    ) / 1e6

    return {
        "minimum_ms": float(np.min(differences_ms)),
        "median_ms": float(np.median(differences_ms)),
        "mean_ms": float(np.mean(differences_ms)),
        "p95_ms": float(np.percentile(differences_ms, 95)),
        "p99_ms": float(np.percentile(differences_ms, 99)),
        "maximum_ms": float(np.max(differences_ms)),
    }


def stamp_to_ns(stamp: Any) -> int:
    return (
        int(stamp.sec) * 1_000_000_000
        + int(stamp.nanosec)
    )


def main() -> None:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Manifest missing:\n{MANIFEST_PATH}"
        )

    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    if int(manifest["number_of_episodes"]) != 100:
        raise RuntimeError(
            "Manifest does not contain 100 episodes"
        )

    episode = manifest["episodes"][0]

    if int(episode["episode_index"]) != 0:
        raise RuntimeError(
            "First manifest item is not episode 000"
        )

    bag_path = Path(episode["bag_path"])
    base_zarr = Path(manifest["base_zarr"])
    rgb_topic = str(manifest["rgb_topic"])

    zarr_start = int(episode["zarr_start"])
    zarr_end = int(episode["zarr_end_exclusive"])
    expected_count = int(episode["sample_count"])

    if not bag_path.is_dir():
        raise FileNotFoundError(
            f"Bag directory missing:\n{bag_path}"
        )

    if not base_zarr.is_dir():
        raise FileNotFoundError(
            f"Zarr missing:\n{base_zarr}"
        )

    root = zarr.open_group(str(base_zarr), mode="r")

    timestamp_array, timestamp_key = find_zarr_array(
        root,
        [
            "meta/timestamp_ns",
            "data/timestamp_ns",
            "timestamp_ns",
            "data/timestamps_ns",
        ],
    )

    target_timestamps = np.asarray(
        timestamp_array[zarr_start:zarr_end],
        dtype=np.int64,
    )

    if target_timestamps.shape != (expected_count,):
        raise RuntimeError(
            "Unexpected target timestamp shape:\n"
            f"  expected: {(expected_count,)}\n"
            f"  actual:   {target_timestamps.shape}"
        )

    if np.any(np.diff(target_timestamps) <= 0):
        raise RuntimeError(
            "Zarr timestamps are not strictly increasing"
        )

    storage_options = rosbag2_py.StorageOptions(
        uri=str(bag_path),
        storage_id="sqlite3",
    )

    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )

    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)

    topic_types = {
        item.name: item.type
        for item in reader.get_all_topics_and_types()
    }

    if rgb_topic not in topic_types:
        print("\nTopics present in the bag:")
        for topic, msg_type in sorted(topic_types.items()):
            print(f"  {topic}: {msg_type}")

        raise RuntimeError(
            f"RGB topic is not present:\n{rgb_topic}"
        )

    rgb_type_name = topic_types[rgb_topic]
    rgb_message_type = get_message(rgb_type_name)

    bag_timestamps: list[int] = []
    header_timestamps: list[int] = []

    first_message_info: dict[str, Any] | None = None
    last_message_info: dict[str, Any] | None = None

    while reader.has_next():
        topic_name, serialized_data, bag_timestamp = (
            reader.read_next()
        )

        if topic_name != rgb_topic:
            continue

        message = deserialize_message(
            serialized_data,
            rgb_message_type,
        )

        header_timestamp = stamp_to_ns(
            message.header.stamp
        )

        bag_timestamps.append(int(bag_timestamp))
        header_timestamps.append(header_timestamp)

        current_info: dict[str, Any] = {
            "bag_timestamp_ns": int(bag_timestamp),
            "header_timestamp_ns": header_timestamp,
        }

        if hasattr(message, "height"):
            current_info["height"] = int(message.height)

        if hasattr(message, "width"):
            current_info["width"] = int(message.width)

        if hasattr(message, "encoding"):
            current_info["encoding"] = str(message.encoding)

        if hasattr(message, "step"):
            current_info["step"] = int(message.step)

        if hasattr(message, "is_bigendian"):
            current_info["is_bigendian"] = int(
                message.is_bigendian
            )

        if first_message_info is None:
            first_message_info = dict(current_info)

        last_message_info = dict(current_info)

    bag_timestamps_array = np.asarray(
        bag_timestamps,
        dtype=np.int64,
    )

    header_timestamps_array = np.asarray(
        header_timestamps,
        dtype=np.int64,
    )

    if len(bag_timestamps_array) == 0:
        raise RuntimeError(
            f"No messages were read from {rgb_topic}"
        )

    if np.any(np.diff(bag_timestamps_array) < 0):
        raise RuntimeError(
            "RGB bag timestamps decrease"
        )

    valid_header_mask = header_timestamps_array > 0
    valid_header_timestamps = header_timestamps_array[
        valid_header_mask
    ]

    _, bag_differences = nearest_matches(
        target_timestamps,
        bag_timestamps_array,
    )

    bag_summary = summarize_ns(bag_differences)

    header_summary: dict[str, float] | None = None
    header_differences: np.ndarray | None = None

    if len(valid_header_timestamps) > 0:
        if np.any(np.diff(valid_header_timestamps) < 0):
            raise RuntimeError(
                "Valid RGB header timestamps decrease"
            )

        _, header_differences = nearest_matches(
            target_timestamps,
            valid_header_timestamps,
        )

        header_summary = summarize_ns(
            header_differences
        )

    candidates = [
        (
            "bag_record_timestamp",
            bag_summary["median_ms"],
            bag_summary["maximum_ms"],
        )
    ]

    if header_summary is not None:
        candidates.append(
            (
                "message_header_timestamp",
                header_summary["median_ms"],
                header_summary["maximum_ms"],
            )
        )

    candidates.sort(
        key=lambda item: (
            item[1],
            item[2],
        )
    )

    chosen_source = candidates[0][0]

    if chosen_source == "bag_record_timestamp":
        chosen_differences = bag_differences
        chosen_summary = bag_summary
    else:
        if (
            header_differences is None
            or header_summary is None
        ):
            raise RuntimeError(
                "Header timestamps selected but unavailable"
            )

        chosen_differences = header_differences
        chosen_summary = header_summary

    chosen_maximum_ms = chosen_summary["maximum_ms"]

    if chosen_maximum_ms <= 1.0:
        alignment_status = "excellent"
    elif chosen_maximum_ms <= 10.0:
        alignment_status = "passed"
    elif chosen_maximum_ms <= 20.0:
        alignment_status = "warning"
    else:
        alignment_status = "failed"

    exact_match_count = int(
        np.count_nonzero(chosen_differences == 0)
    )

    report = {
        "status": alignment_status,
        "episode_index": 0,
        "bag_name": episode["bag_name"],
        "bag_path": str(bag_path),
        "base_zarr": str(base_zarr),
        "timestamp_key": timestamp_key,
        "rgb_topic": rgb_topic,
        "rgb_message_type": rgb_type_name,
        "zarr_range": {
            "start": zarr_start,
            "end_exclusive": zarr_end,
            "sample_count": expected_count,
        },
        "rgb_message_count": int(
            len(bag_timestamps_array)
        ),
        "valid_header_timestamp_count": int(
            len(valid_header_timestamps)
        ),
        "first_rgb_message": first_message_info,
        "last_rgb_message": last_message_info,
        "bag_record_alignment": bag_summary,
        "message_header_alignment": header_summary,
        "chosen_timestamp_source": chosen_source,
        "chosen_alignment": chosen_summary,
        "chosen_exact_match_count": exact_match_count,
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(
        "\n========== EPISODE 000 RGB ALIGNMENT =========="
    )
    print(f"Status:                 {alignment_status}")
    print(f"Bag:                    {bag_path}")
    print(f"RGB topic:              {rgb_topic}")
    print(f"RGB message type:       {rgb_type_name}")
    print(f"Zarr sample count:      {expected_count}")
    print(
        f"RGB messages in bag:    "
        f"{len(bag_timestamps_array)}"
    )

    if first_message_info is not None:
        print(
            f"Image metadata:         "
            f"{first_message_info.get('width', '?')}x"
            f"{first_message_info.get('height', '?')} "
            f"{first_message_info.get('encoding', '?')}"
        )

    print()
    print("Bag-record timestamp alignment:")
    print(
        f"  median:               "
        f"{bag_summary['median_ms']:.6f} ms"
    )
    print(
        f"  p95:                  "
        f"{bag_summary['p95_ms']:.6f} ms"
    )
    print(
        f"  maximum:              "
        f"{bag_summary['maximum_ms']:.6f} ms"
    )

    if header_summary is not None:
        print()
        print("Message-header timestamp alignment:")
        print(
            f"  median:               "
            f"{header_summary['median_ms']:.6f} ms"
        )
        print(
            f"  p95:                  "
            f"{header_summary['p95_ms']:.6f} ms"
        )
        print(
            f"  maximum:              "
            f"{header_summary['maximum_ms']:.6f} ms"
        )

    print()
    print(f"Chosen source:          {chosen_source}")
    print(
        f"Exact matches:          "
        f"{exact_match_count}/{expected_count}"
    )
    print(
        f"Chosen maximum error:   "
        f"{chosen_maximum_ms:.6f} ms"
    )
    print(f"Report saved:           {REPORT_PATH}")

    if alignment_status == "failed":
        raise RuntimeError(
            "RGB alignment failed: nearest timestamp error "
            "exceeds 20 milliseconds"
        )


if __name__ == "__main__":
    main()
