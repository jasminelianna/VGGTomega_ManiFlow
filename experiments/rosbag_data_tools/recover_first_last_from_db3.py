#!/usr/bin/env python3
"""
Recover first/last ZED RGB and registered-depth frames directly from ROS 2
SQLite3 (.db3) files, without reading metadata.yaml.

This is intended for bag directories whose metadata.yaml is missing, malformed,
or has an empty storage_identifier.

Output for each bag:
    OUTPUT_ROOT/<bag_folder_name>/
        rgb_first.png
        rgb_last.png
        depth_first.tiff
        depth_last.tiff
"""

import argparse
import sqlite3
from pathlib import Path

import cv2
import numpy as np
from cv_bridge import CvBridge
from rosbags.typesys import Stores, get_typestore


RGB_TOPIC = "/zed/zed_node/rgb/color/rect/image"
DEPTH_TOPIC = "/zed/zed_node/depth/depth_registered"

OUTPUT_FILENAMES = {
    ("rgb", "first"): "rgb_first.png",
    ("rgb", "last"): "rgb_last.png",
    ("depth", "first"): "depth_first.tiff",
    ("depth", "last"): "depth_last.tiff",
}


def write_image(path: Path, image: np.ndarray) -> None:
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise RuntimeError(f"cv2.imwrite failed for {path}")


def read_first_last_from_db3_files(
    bag_dir: Path,
) -> dict[str, dict[str, object]]:
    """
    Read the earliest and latest message for each requested topic across all
    .db3 chunks in a bag directory.
    """
    db3_files = sorted(bag_dir.glob("*.db3"))
    if not db3_files:
        raise FileNotFoundError(f"No .db3 files found in {bag_dir}")

    result = {
        "rgb": {"first": None, "last": None, "count": 0},
        "depth": {"first": None, "last": None, "count": 0},
    }

    topic_to_kind = {
        RGB_TOPIC: "rgb",
        DEPTH_TOPIC: "depth",
    }

    for db3_path in db3_files:
        uri = f"file:{db3_path}?mode=ro"
        connection = sqlite3.connect(uri, uri=True)

        try:
            topic_rows = connection.execute(
                """
                SELECT id, name, type, serialization_format
                FROM topics
                WHERE name IN (?, ?)
                """,
                (RGB_TOPIC, DEPTH_TOPIC),
            ).fetchall()

            for topic_id, topic_name, msgtype, serialization_format in topic_rows:
                if serialization_format not in ("cdr", ""):
                    raise RuntimeError(
                        f"Unsupported serialization format "
                        f"{serialization_format!r} for {topic_name}"
                    )

                kind = topic_to_kind[topic_name]

                count = connection.execute(
                    "SELECT COUNT(*) FROM messages WHERE topic_id = ?",
                    (topic_id,),
                ).fetchone()[0]
                result[kind]["count"] += int(count)

                first_row = connection.execute(
                    """
                    SELECT timestamp, data
                    FROM messages
                    WHERE topic_id = ?
                    ORDER BY timestamp ASC
                    LIMIT 1
                    """,
                    (topic_id,),
                ).fetchone()

                last_row = connection.execute(
                    """
                    SELECT timestamp, data
                    FROM messages
                    WHERE topic_id = ?
                    ORDER BY timestamp DESC
                    LIMIT 1
                    """,
                    (topic_id,),
                ).fetchone()

                if first_row is not None:
                    timestamp, data = first_row
                    candidate = (int(timestamp), bytes(data), msgtype)
                    current = result[kind]["first"]
                    if current is None or candidate[0] < current[0]:
                        result[kind]["first"] = candidate

                if last_row is not None:
                    timestamp, data = last_row
                    candidate = (int(timestamp), bytes(data), msgtype)
                    current = result[kind]["last"]
                    if current is None or candidate[0] > current[0]:
                        result[kind]["last"] = candidate

        finally:
            connection.close()

    return result


def process_bag(
    bag_dir: Path,
    output_root: Path,
    bridge: CvBridge,
    typestore,
) -> None:
    bag_dir = bag_dir.expanduser().resolve()
    output_dir = output_root / bag_dir.name

    frames = read_first_last_from_db3_files(bag_dir)

    missing = [
        kind
        for kind in ("rgb", "depth")
        if frames[kind]["first"] is None or frames[kind]["last"] is None
    ]
    if missing:
        raise RuntimeError(
            "No messages found for required topic(s): " + ", ".join(missing)
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    for position in ("first", "last"):
        _, rgb_raw, rgb_type = frames["rgb"][position]
        rgb_msg = typestore.deserialize_cdr(rgb_raw, rgb_type)
        rgb_image = bridge.imgmsg_to_cv2(
            rgb_msg,
            desired_encoding="bgr8",
        )
        write_image(
            output_dir / OUTPUT_FILENAMES[("rgb", position)],
            rgb_image,
        )

        _, depth_raw, depth_type = frames["depth"][position]
        depth_msg = typestore.deserialize_cdr(depth_raw, depth_type)
        depth_image = bridge.imgmsg_to_cv2(
            depth_msg,
            desired_encoding="passthrough",
        )
        depth_image = np.asarray(depth_image, dtype=np.float32)
        write_image(
            output_dir / OUTPUT_FILENAMES[("depth", position)],
            depth_image,
        )

    print(
        f"  Done: {frames['rgb']['count']} RGB messages, "
        f"{frames['depth']['count']} depth messages."
    )
    print(f"  Output: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Extract first/last ZED frames directly from ROS 2 SQLite .db3 "
            "files without using metadata.yaml."
        )
    )
    parser.add_argument(
        "--bags",
        nargs="+",
        required=True,
        help="One or more individual ROS 2 bag directories.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Existing combined extraction output root.",
    )
    args = parser.parse_args()

    bridge = CvBridge()
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    output_root = Path(args.output).expanduser().resolve()

    completed = 0
    failed = 0

    for index, bag in enumerate(args.bags, start=1):
        bag_dir = Path(bag)
        print(f"\n[{index}/{len(args.bags)}] {bag_dir}")
        try:
            process_bag(
                bag_dir=bag_dir,
                output_root=output_root,
                bridge=bridge,
                typestore=typestore,
            )
            completed += 1
        except Exception as exc:
            failed += 1
            print(f"  [ERROR] {type(exc).__name__}: {exc}")

    print("\n========== RECOVERY SUMMARY ==========")
    print(f"Requested: {len(args.bags)}")
    print(f"Completed: {completed}")
    print(f"Failed:    {failed}")


if __name__ == "__main__":
    main()
