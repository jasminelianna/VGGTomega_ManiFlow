#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

from rosbag_to_zarr_stream import (
    RGB_TOPIC, DEPTH_TOPIC, CAMERA_INFO_TOPIC,
    R1_TOPIC, R2_TOPIC, G1_TOPIC, G2_TOPIC,
    MAX_SYNC_NS, Reader, typestore,
    decode_rgb, decode_depth, make_point_cloud,
)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bag-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--count", type=int, default=4)
    args = p.parse_args()

    if not args.bag_dir.is_dir():
        raise FileNotFoundError(args.bag_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    latest = {
        DEPTH_TOPIC: None, R1_TOPIC: None, R2_TOPIC: None,
        G1_TOPIC: None, G2_TOPIC: None,
    }
    latest_time = {topic: None for topic in latest}
    camera_matrix = None
    rng = np.random.default_rng(0)
    saved = 0
    timestamps = []

    with Reader(args.bag_dir) as reader:
        for connection, timestamp, rawdata in reader.messages():
            topic = connection.topic
            if topic not in {
                RGB_TOPIC, DEPTH_TOPIC, CAMERA_INFO_TOPIC,
                R1_TOPIC, R2_TOPIC, G1_TOPIC, G2_TOPIC,
            }:
                continue

            msg = typestore.deserialize_cdr(rawdata, connection.msgtype)

            if topic == CAMERA_INFO_TOPIC:
                camera_matrix = np.asarray(msg.k, dtype=np.float32).reshape(3, 3)
                continue

            if topic in latest:
                latest[topic] = msg
                latest_time[topic] = timestamp
                continue

            if topic != RGB_TOPIC or camera_matrix is None:
                continue
            if any(value is None for value in latest.values()):
                continue
            if any(timestamp - latest_time[name] > MAX_SYNC_NS for name in latest):
                continue

            rgb = decode_rgb(msg)
            depth = decode_depth(latest[DEPTH_TOPIC])

            # Same validity test and RNG seed as the original converter.
            if make_point_cloud(depth, rgb, camera_matrix, rng) is None:
                continue

            output = args.output_dir / f"frame_{saved:03d}.png"
            Image.fromarray(rgb).save(output)
            timestamps.append(int(timestamp))
            print(f"Saved: {output}")
            saved += 1

            if saved >= args.count:
                break

    if saved != args.count:
        raise RuntimeError(f"Requested {args.count} frames, saved {saved}")

    (args.output_dir / "timestamps.txt").write_text(
        "\n".join(f"{i}\t{ts}" for i, ts in enumerate(timestamps)) + "\n"
    )
    print(f"PASS: saved {saved} synchronized RGB frames")

if __name__ == "__main__":
    main()
