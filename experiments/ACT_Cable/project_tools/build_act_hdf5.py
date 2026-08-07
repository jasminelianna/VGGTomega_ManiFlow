#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import rosbag2_py
import zarr
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


DEFAULT_MANIFEST = Path(
    "/home/cartin/workspaces/ACT_Cable/contracts/episode_manifest.json"
)
DEFAULT_OUTPUT = Path(
    "/media/cartin/T7 Shield/act_cable_hdf5_abs"
)


def find_array(root, keys):
    for key in keys:
        try:
            value = root[key]
        except (KeyError, TypeError):
            continue
        if hasattr(value, "shape"):
            return value
    raise KeyError(f"Missing Zarr array. Tried: {keys}")


def image_to_rgb(message) -> np.ndarray:
    encoding = str(message.encoding).lower()
    height = int(message.height)
    width = int(message.width)
    step = int(message.step)

    channels = {
        "bgra8": 4,
        "rgba8": 4,
        "bgr8": 3,
        "rgb8": 3,
    }.get(encoding)

    if channels is None:
        raise RuntimeError(f"Unsupported image encoding: {encoding}")

    rows = np.frombuffer(message.data, dtype=np.uint8).reshape(
        height, step
    )
    pixels = rows[:, : width * channels].reshape(
        height, width, channels
    )

    if encoding == "bgra8":
        rgb = cv2.cvtColor(pixels, cv2.COLOR_BGRA2RGB)
    elif encoding == "rgba8":
        rgb = cv2.cvtColor(pixels, cv2.COLOR_RGBA2RGB)
    elif encoding == "bgr8":
        rgb = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
    else:
        rgb = pixels

    return np.ascontiguousarray(rgb, dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    episodes = manifest["episodes"]

    if not 0 <= args.episode < len(episodes):
        raise ValueError(f"Invalid episode index: {args.episode}")

    episode = episodes[args.episode]
    bag_path = Path(episode["bag_path"])
    rgb_topic = manifest["rgb_topic"]
    start = int(episode["zarr_start"])
    end = int(episode["zarr_end_exclusive"])
    count = int(episode["sample_count"])

    root = zarr.open_group(manifest["base_zarr"], mode="r")
    state_array = find_array(root, ["data/state", "state"])
    action_array = find_array(root, ["data/action", "action"])
    timestamp_array = find_array(
        root,
        ["meta/timestamp_ns", "data/timestamp_ns", "timestamp_ns"],
    )

    qpos = np.asarray(state_array[start:end], dtype=np.float32)
    action = np.asarray(action_array[start:end], dtype=np.float32)
    timestamp_ns = np.asarray(
        timestamp_array[start:end], dtype=np.int64
    )

    if qpos.shape != (count, 14):
        raise RuntimeError(f"Bad qpos shape: {qpos.shape}")
    if action.shape != (count, 14):
        raise RuntimeError(f"Bad action shape: {action.shape}")
    if timestamp_ns.shape != (count,):
        raise RuntimeError(f"Bad timestamp shape: {timestamp_ns.shape}")

    target_index = {
        int(timestamp): index
        for index, timestamp in enumerate(timestamp_ns)
    }
    images: list[np.ndarray | None] = [None] * count

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(
            uri=str(bag_path),
            storage_id="sqlite3",
        ),
        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )

    topic_types = {
        item.name: item.type
        for item in reader.get_all_topics_and_types()
    }
    if rgb_topic not in topic_types:
        raise RuntimeError(f"RGB topic missing: {rgb_topic}")

    message_type = get_message(topic_types[rgb_topic])

    while reader.has_next():
        topic, serialized, bag_timestamp = reader.read_next()

        if topic != rgb_topic:
            continue

        index = target_index.get(int(bag_timestamp))
        if index is None:
            continue
        if images[index] is not None:
            raise RuntimeError(
                f"Duplicate RGB timestamp: {bag_timestamp}"
            )

        message = deserialize_message(serialized, message_type)
        images[index] = image_to_rgb(message)

    missing = [
        index for index, image in enumerate(images)
        if image is None
    ]
    if missing:
        raise RuntimeError(
            f"Missing {len(missing)} RGB images; first: {missing[:10]}"
        )

    image_array = np.stack(images, axis=0)
    qvel = np.zeros_like(qpos, dtype=np.float32)

    args.output_root.mkdir(parents=True, exist_ok=True)
    output_path = args.output_root / f"episode_{args.episode}.hdf5"
    temporary_path = output_path.with_suffix(".tmp.hdf5")

    if temporary_path.exists():
        temporary_path.unlink()

    with h5py.File(temporary_path, "w") as file:
        file.attrs["sim"] = False
        file.attrs["episode_index"] = args.episode
        file.attrs["bag_name"] = episode["bag_name"]
        file.attrs["rgb_timestamp_source"] = "bag_record_timestamp"

        observations = file.create_group("observations")
        observations.create_dataset("qpos", data=qpos)
        observations.create_dataset("qvel", data=qvel)

        image_group = observations.create_group("images")
        image_group.create_dataset(
            "zed",
            data=image_array,
            dtype=np.uint8,
            chunks=(1, *image_array.shape[1:]),
            compression="lzf",
        )

        file.create_dataset("action", data=action)
        file.create_dataset("timestamp_ns", data=timestamp_ns)

    temporary_path.replace(output_path)

    report = {
        "episode_index": args.episode,
        "bag_name": episode["bag_name"],
        "output_path": str(output_path),
        "sample_count": count,
        "image_shape": list(image_array.shape),
        "qpos_shape": list(qpos.shape),
        "action_shape": list(action.shape),
        "exact_rgb_matches": count,
        "missing_rgb": 0,
    }

    report_path = Path(
        "/home/cartin/workspaces/ACT_Cable/contracts"
    ) / f"episode_{args.episode:03d}_hdf5_report.json"
    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== ACT HDF5 EPISODE PASSED ==========")
    print(f"Episode:       {args.episode}")
    print(f"Bag:           {episode['bag_name']}")
    print(f"Samples:       {count}")
    print(f"Images:        {image_array.shape} RGB uint8")
    print(f"Qpos:          {qpos.shape}")
    print(f"Action:        {action.shape}")
    print(f"RGB matches:   {count}/{count}")
    print(f"Output:        {output_path}")
    print(f"Report:        {report_path}")


if __name__ == "__main__":
    main()
