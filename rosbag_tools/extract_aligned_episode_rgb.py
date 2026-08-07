#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from rosbag_to_zarr_stream import (
    RGB_TOPIC,
    DEPTH_TOPIC,
    CAMERA_INFO_TOPIC,
    R1_TOPIC,
    R2_TOPIC,
    G1_TOPIC,
    G2_TOPIC,
    MAX_SYNC_NS,
    Reader,
    typestore,
    decode_rgb,
    decode_depth,
    make_point_cloud,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected-count", type=int, default=None)
    args = parser.parse_args()

    if not args.bag_dir.is_dir():
        raise FileNotFoundError(args.bag_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for old_file in args.output_dir.glob("frame_*.png"):
        old_file.unlink()

    latest = {
        DEPTH_TOPIC: None,
        R1_TOPIC: None,
        R2_TOPIC: None,
        G1_TOPIC: None,
        G2_TOPIC: None,
    }
    latest_time = {topic: None for topic in latest}

    camera_matrix = None
    rng = np.random.default_rng(0)
    accepted_frames = []
    accepted_timestamps = []

    with Reader(args.bag_dir) as reader:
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

            msg = typestore.deserialize_cdr(rawdata, connection.msgtype)

            if topic == CAMERA_INFO_TOPIC:
                camera_matrix = np.asarray(
                    msg.k, dtype=np.float32
                ).reshape(3, 3)
                continue

            if topic in latest:
                latest[topic] = msg
                latest_time[topic] = timestamp
                continue

            if topic != RGB_TOPIC or camera_matrix is None:
                continue
            if any(value is None for value in latest.values()):
                continue
            if any(
                timestamp - latest_time[name] > MAX_SYNC_NS
                for name in latest
            ):
                continue

            rgb = decode_rgb(msg)
            depth = decode_depth(latest[DEPTH_TOPIC])

            # Same acceptance test used by the Zarr converter.
            if make_point_cloud(
                depth, rgb, camera_matrix, rng
            ) is None:
                continue

            accepted_frames.append(rgb.copy())
            accepted_timestamps.append(int(timestamp))

    if len(accepted_frames) < 2:
        raise RuntimeError("Fewer than two synchronized frames")

    # Match point_clouds[:-1] and states[:-1] in the original converter.
    aligned_frames = accepted_frames[:-1]
    aligned_timestamps = accepted_timestamps[:-1]

    if (
        args.expected_count is not None
        and len(aligned_frames) != args.expected_count
    ):
        raise RuntimeError(
            f"Expected {args.expected_count} aligned frames, "
            f"but found {len(aligned_frames)}"
        )

    for index, rgb in enumerate(aligned_frames):
        Image.fromarray(rgb).save(
            args.output_dir / f"frame_{index:04d}.png"
        )

    (args.output_dir / "timestamps.txt").write_text(
        "\n".join(
            f"{index}\t{timestamp}"
            for index, timestamp in enumerate(aligned_timestamps)
        )
        + "\n"
    )

    print(f"Accepted synchronized frames: {len(accepted_frames)}")
    print(f"Aligned training frames: {len(aligned_frames)}")
    print(f"Saved to: {args.output_dir}")
    print("ALIGNMENT CHECK: PASS")


if __name__ == "__main__":
    main()
