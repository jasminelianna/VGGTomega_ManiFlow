#!/usr/bin/env python3
"""
Extract the first and last stationary-ZED RGB and registered-depth frames
from one or more ROS 2 Humble bag roots.

For every bag folder:
    OUTPUT_ROOT/<original_bag_folder_name>/
        rgb_first.png
        rgb_last.png
        depth_first.tiff
        depth_last.tiff

A bag folder is identified by the presence of metadata.yaml.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from cv_bridge import CvBridge
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore


RGB_TOPIC = "/zed/zed_node/rgb/color/rect/image"
DEPTH_TOPIC = "/zed/zed_node/depth/depth_registered"

OUTPUT_FILENAMES = {
    ("rgb", "first"): "rgb_first.png",
    ("rgb", "last"): "rgb_last.png",
    ("depth", "first"): "depth_first.tiff",
    ("depth", "last"): "depth_last.tiff",
}


def find_bag_folders(root_dirs: list[str]) -> list[Path]:
    """Find every ROS 2 bag directory containing metadata.yaml."""
    bag_paths: set[Path] = set()

    for root_dir in root_dirs:
        root = Path(root_dir).expanduser().resolve()

        if not root.exists():
            print(f"[ERROR] Input path does not exist: {root}")
            continue
        if not root.is_dir():
            print(f"[ERROR] Input path is not a directory: {root}")
            continue

        # This also works if metadata.yaml is directly inside the input root.
        if (root / "metadata.yaml").is_file():
            bag_paths.add(root)

        for metadata_path in root.rglob("metadata.yaml"):
            bag_paths.add(metadata_path.parent.resolve())

    return sorted(bag_paths, key=lambda path: str(path))


def write_image(path: Path, image: np.ndarray) -> None:
    """Write an image and raise an error if OpenCV fails."""
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise RuntimeError(f"cv2.imwrite failed for {path}")


def extract_first_last(reader: AnyReader) -> dict[str, dict[str, object]]:
    """
    Stream through the selected topics while retaining only first and last
    messages, rather than storing every image in memory.
    """
    topic_to_kind = {
        RGB_TOPIC: "rgb",
        DEPTH_TOPIC: "depth",
    }

    selected_connections = [
        connection
        for connection in reader.connections
        if connection.topic in topic_to_kind
    ]

    frames = {
        "rgb": {"first": None, "last": None, "count": 0},
        "depth": {"first": None, "last": None, "count": 0},
    }

    for connection, timestamp, rawdata in reader.messages(
        connections=selected_connections
    ):
        kind = topic_to_kind[connection.topic]
        msg = reader.deserialize(rawdata, connection.msgtype)
        item = (timestamp, msg)

        if frames[kind]["first"] is None:
            frames[kind]["first"] = item

        frames[kind]["last"] = item
        frames[kind]["count"] += 1

    return frames


def process_bags(
    input_dirs: list[str],
    output_dir: str,
    dry_run: bool = False,
) -> None:
    bridge = CvBridge()
    typestore = get_typestore(Stores.ROS2_HUMBLE)

    output_root = Path(output_dir).expanduser().resolve()
    bag_paths = find_bag_folders(input_dirs)

    if not bag_paths:
        print("[ERROR] No ROS 2 bags containing metadata.yaml were found.")
        return

    # Protect against two different bags having the same final folder name,
    # because the requested output structure uses only that name.
    bag_name_sources: dict[str, Path] = {}
    duplicate_names: set[str] = set()

    for bag_path in bag_paths:
        previous = bag_name_sources.get(bag_path.name)
        if previous is not None and previous != bag_path:
            duplicate_names.add(bag_path.name)
        else:
            bag_name_sources[bag_path.name] = bag_path

    if duplicate_names:
        print("[ERROR] Duplicate bag-folder names were found across the inputs:")
        for name in sorted(duplicate_names):
            matches = [path for path in bag_paths if path.name == name]
            for path in matches:
                print(f"  {name}: {path}")
        print(
            "Extraction stopped to prevent one episode from overwriting another."
        )
        return

    print(f"Found {len(bag_paths)} bag(s).")
    print(f"Output root: {output_root}")

    completed = 0
    incomplete = 0
    failed = 0

    for index, bag_path in enumerate(bag_paths, start=1):
        episode_output = output_root / bag_path.name
        print(f"\n[{index}/{len(bag_paths)}] {bag_path}")

        if dry_run:
            print(f"  Would create: {episode_output}")
            for filename in OUTPUT_FILENAMES.values():
                print(f"    {episode_output / filename}")
            continue

        try:
            with AnyReader(
                [bag_path],
                default_typestore=typestore,
            ) as reader:
                frames = extract_first_last(reader)

            missing = [
                kind
                for kind in ("rgb", "depth")
                if frames[kind]["count"] == 0
            ]

            if missing:
                incomplete += 1
                print(
                    "  [INCOMPLETE] Missing messages for: "
                    + ", ".join(missing)
                )
                print(f"  Expected RGB topic:   {RGB_TOPIC}")
                print(f"  Expected depth topic: {DEPTH_TOPIC}")
                continue

            episode_output.mkdir(parents=True, exist_ok=True)

            # Even if a topic has only one message, write it as both first and
            # last so the episode still has exactly four output files.
            for position in ("first", "last"):
                _, rgb_msg = frames["rgb"][position]
                rgb_image = bridge.imgmsg_to_cv2(
                    rgb_msg,
                    desired_encoding="bgr8",
                )
                write_image(
                    episode_output / OUTPUT_FILENAMES[("rgb", position)],
                    rgb_image,
                )

                _, depth_msg = frames["depth"][position]
                depth_image = bridge.imgmsg_to_cv2(
                    depth_msg,
                    desired_encoding="passthrough",
                )
                depth_image = np.asarray(depth_image, dtype=np.float32)
                write_image(
                    episode_output / OUTPUT_FILENAMES[("depth", position)],
                    depth_image,
                )

            completed += 1
            print(
                "  Done: "
                f"{frames['rgb']['count']} RGB messages, "
                f"{frames['depth']['count']} depth messages."
            )

        except Exception as exc:
            failed += 1
            print(f"  [ERROR] {type(exc).__name__}: {exc}")

    print("\n========== SUMMARY ==========")
    print(f"Bags discovered: {len(bag_paths)}")
    if dry_run:
        print("Dry run only; no files were written.")
    else:
        print(f"Completed:       {completed}")
        print(f"Incomplete:      {incomplete}")
        print(f"Failed:          {failed}")
        print(f"Expected files for completed bags: {completed * 4}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Extract first/last ZED RGB and registered-depth frames "
            "from ROS 2 Humble bags."
        )
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="One or more bag-root directories.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Destination root directory.",
    )
    parser.add_argument(
        "--dry",
        action="store_true",
        help="Preview discovered bags and output paths without writing files.",
    )
    args = parser.parse_args()

    process_bags(
        input_dirs=args.input,
        output_dir=args.output,
        dry_run=args.dry,
    )


if __name__ == "__main__":
    main()
