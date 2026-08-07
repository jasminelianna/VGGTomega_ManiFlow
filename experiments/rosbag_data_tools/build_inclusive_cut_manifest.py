#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np

from rclpy.serialization import deserialize_message
from sensor_msgs.msg import JointState


RIGHT_GRIPPER_TOPIC = "/gripper2/joint_states"

# A definitive close must remain above 80% of the observed range
# for at least three consecutive gripper messages.
CLOSED_FRACTION = 0.80
OPEN_FRACTION = 0.08
SUSTAINED_SAMPLES = 3


def discover_canonical_bags(
    root: Path,
    required_prefix: str,
) -> list[Path]:
    root = root.expanduser().resolve()

    if not root.is_dir():
        raise FileNotFoundError(f"Source folder does not exist: {root}")

    bags = {
        db3.parent
        for db3 in root.rglob("*.db3")
        if db3.parent.name.startswith(required_prefix)
    }

    return sorted(bags)


def open_database_read_only(db3_path: Path) -> sqlite3.Connection:
    uri = f"file:{db3_path}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def read_gripper_samples(
    bag_dir: Path,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    db3_paths = sorted(bag_dir.glob("*.db3"))

    if not db3_paths:
        raise RuntimeError("No .db3 files found")

    samples: list[tuple[int, float]] = []
    bag_start_ns: Optional[int] = None

    for db3_path in db3_paths:
        connection = open_database_read_only(db3_path)

        try:
            start_row = connection.execute(
                "SELECT MIN(timestamp) FROM messages"
            ).fetchone()

            if start_row and start_row[0] is not None:
                db_start_ns = int(start_row[0])

                if bag_start_ns is None:
                    bag_start_ns = db_start_ns
                else:
                    bag_start_ns = min(bag_start_ns, db_start_ns)

            topic_rows = connection.execute(
                """
                SELECT id, type
                FROM topics
                WHERE name = ?
                """,
                (RIGHT_GRIPPER_TOPIC,),
            ).fetchall()

            if not topic_rows:
                continue

            for topic_id, topic_type in topic_rows:
                if topic_type != "sensor_msgs/msg/JointState":
                    raise RuntimeError(
                        f"{RIGHT_GRIPPER_TOPIC} has unexpected type "
                        f"{topic_type}"
                    )

                message_rows = connection.execute(
                    """
                    SELECT timestamp, data
                    FROM messages
                    WHERE topic_id = ?
                    ORDER BY timestamp
                    """,
                    (int(topic_id),),
                )

                for timestamp_ns, serialized_data in message_rows:
                    message = deserialize_message(
                        bytes(serialized_data),
                        JointState,
                    )

                    if not message.position:
                        continue

                    value = float(message.position[0])

                    if not math.isfinite(value):
                        continue

                    samples.append((int(timestamp_ns), value))

        finally:
            connection.close()

    if not samples:
        raise RuntimeError(
            f"No usable messages found on {RIGHT_GRIPPER_TOPIC}"
        )

    samples.sort(key=lambda item: item[0])

    # Remove exact duplicate timestamp/value entries if a split bag overlaps.
    deduplicated: list[tuple[int, float]] = []

    for sample in samples:
        if deduplicated and sample == deduplicated[-1]:
            continue
        deduplicated.append(sample)

    timestamps = np.asarray(
        [sample[0] for sample in deduplicated],
        dtype=np.int64,
    )
    values = np.asarray(
        [sample[1] for sample in deduplicated],
        dtype=np.float64,
    )

    if bag_start_ns is None:
        bag_start_ns = int(timestamps[0])

    return timestamps, values, bag_start_ns, len(db3_paths)


def first_sustained_crossing(
    values: np.ndarray,
    threshold: float,
    required_samples: int,
) -> Optional[int]:
    if len(values) < required_samples:
        return None

    for index in range(len(values) - required_samples + 1):
        window = values[index:index + required_samples]

        if np.all(window >= threshold):
            return index

    return None


def last_stable_open_index(
    values: np.ndarray,
    threshold: float,
    before_index: int,
    required_samples: int,
) -> Optional[int]:
    """
    Return the end of the final stable-open window before definitive closure.
    """
    last_index = None

    for end_index in range(
        required_samples - 1,
        before_index,
    ):
        start_index = end_index - required_samples + 1
        window = values[start_index:end_index + 1]

        if np.all(window <= threshold):
            last_index = end_index

    return last_index


def analyse_bag(bag_dir: Path) -> dict:
    timestamps, values, bag_start_ns, db3_count = (
        read_gripper_samples(bag_dir)
    )

    baseline_count = max(
        5,
        min(50, len(values) // 10),
    )

    baseline = float(np.median(values[:baseline_count]))
    peak = float(np.max(values))
    minimum = float(np.min(values))
    excursion = peak - baseline

    if excursion < 0.20:
        raise RuntimeError(
            f"Right-gripper excursion is too small: {excursion:.6f}"
        )

    open_threshold = baseline + OPEN_FRACTION * excursion
    closed_threshold = baseline + CLOSED_FRACTION * excursion

    closed_index = first_sustained_crossing(
        values,
        closed_threshold,
        SUSTAINED_SAMPLES,
    )

    if closed_index is None:
        raise RuntimeError(
            "No sustained definitive closing transition was found"
        )

    stable_open_index = last_stable_open_index(
        values,
        open_threshold,
        closed_index,
        SUSTAINED_SAMPLES,
    )

    review_reasons: list[str] = []

    if stable_open_index is not None:
        # The first movement sample comes immediately after this.
        onset_index = min(
            stable_open_index + 1,
            closed_index,
        )
        method = "last_stable_open_before_80pct_close"

        # Inclusive cut: keep the last open sample itself.
        cut_index = stable_open_index
    else:
        fallback_threshold = baseline + 0.15 * excursion

        fallback_index = first_sustained_crossing(
            values,
            fallback_threshold,
            SUSTAINED_SAMPLES,
        )

        if fallback_index is None:
            raise RuntimeError(
                "Could not locate a fallback closing onset"
            )

        onset_index = fallback_index
        cut_index = max(0, onset_index - 1)
        method = "fallback_15pct_previous_sample"
        review_reasons.append("no_stable_open_window")

    cut_timestamp_ns = int(timestamps[cut_index])
    onset_timestamp_ns = int(timestamps[onset_index])
    closed_timestamp_ns = int(timestamps[closed_index])

    cut_offset_s = (
        cut_timestamp_ns - bag_start_ns
    ) / 1e9

    onset_offset_s = (
        onset_timestamp_ns - bag_start_ns
    ) / 1e9

    closed_offset_s = (
        closed_timestamp_ns - bag_start_ns
    ) / 1e9

    close_duration_s = (
        closed_timestamp_ns - onset_timestamp_ns
    ) / 1e9

    if close_duration_s > 0.50:
        review_reasons.append(
            f"slow_close_{close_duration_s:.3f}s"
        )

    if baseline > 0.15:
        review_reasons.append(
            f"high_open_baseline_{baseline:.3f}"
        )

    if cut_offset_s <= 0:
        review_reasons.append("cut_at_bag_start")

    status = "REVIEW" if review_reasons else "OK"

    return {
        "bag_name": bag_dir.name,
        "source_bag": str(bag_dir),
        "source_root": str(bag_dir.parent),
        "db3_count": db3_count,
        "status": status,
        "review_reason": ";".join(review_reasons),
        "method": method,
        "gripper_topic": RIGHT_GRIPPER_TOPIC,
        "gripper_position_index": 0,
        "gripper_samples": len(values),
        "gripper_min": minimum,
        "gripper_open_baseline": baseline,
        "gripper_peak": peak,
        "gripper_excursion": excursion,
        "open_threshold": open_threshold,
        "closed_threshold": closed_threshold,
        "bag_start_timestamp_ns": bag_start_ns,
        "cut_timestamp_ns": cut_timestamp_ns,
        "onset_timestamp_ns": onset_timestamp_ns,
        "closed_80_timestamp_ns": closed_timestamp_ns,
        "cut_offset_s": cut_offset_s,
        "onset_offset_s": onset_offset_s,
        "closed_80_offset_s": closed_offset_s,
        "onset_to_closed_80_s": close_duration_s,
        "cut_policy": (
            "inclusive: retain every message with "
            "timestamp_ns >= cut_timestamp_ns"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create an inclusive right-gripper-closing cut manifest "
            "without writing any output rosbags."
        )
    )
    parser.add_argument(
        "--source24",
        required=True,
    )
    parser.add_argument(
        "--source28",
        required=True,
    )
    parser.add_argument(
        "--csv",
        required=True,
    )
    args = parser.parse_args()

    source24 = Path(args.source24)
    source28 = Path(args.source28)

    bags24 = discover_canonical_bags(
        source24,
        "session_20260724_",
    )
    bags28 = discover_canonical_bags(
        source28,
        "session_20260728_",
    )

    print(f"Canonical 24 July bags: {len(bags24)}")
    print(f"Canonical 28 July bags: {len(bags28)}")

    bags = bags24 + bags28

    duplicate_names = sorted(
        name
        for name in {bag.name for bag in bags}
        if sum(other.name == name for other in bags) > 1
    )

    if duplicate_names:
        raise RuntimeError(
            "Duplicate canonical bag names remain: "
            + ", ".join(duplicate_names)
        )

    rows: list[dict] = []

    for index, bag_dir in enumerate(bags, start=1):
        print(f"[{index}/{len(bags)}] {bag_dir.name}")

        try:
            row = analyse_bag(bag_dir)
            rows.append(row)

            print(
                f"  {row['status']}: "
                f"cut={row['cut_offset_s']:.3f}s, "
                f"onset={row['onset_offset_s']:.3f}s, "
                f"80%={row['closed_80_offset_s']:.3f}s"
            )

            if row["review_reason"]:
                print(
                    f"  reason: {row['review_reason']}"
                )

        except Exception as exc:
            rows.append({
                "bag_name": bag_dir.name,
                "source_bag": str(bag_dir),
                "source_root": str(bag_dir.parent),
                "status": "ERROR",
                "review_reason": str(exc),
                "cut_policy": (
                    "inclusive: retain every message with "
                    "timestamp_ns >= cut_timestamp_ns"
                ),
            })

            print(f"  ERROR: {exc}")

    csv_path = Path(args.csv).expanduser().resolve()
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = sorted({
        key
        for row in rows
        for key in row
    })

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)

    ok_count = sum(row["status"] == "OK" for row in rows)
    review_count = sum(
        row["status"] == "REVIEW"
        for row in rows
    )
    error_count = sum(
        row["status"] == "ERROR"
        for row in rows
    )

    print()
    print("=" * 72)
    print(f"Canonical bags : {len(bags)}")
    print(f"OK             : {ok_count}")
    print(f"REVIEW         : {review_count}")
    print(f"ERROR          : {error_count}")
    print(f"Manifest       : {csv_path}")
    print("=" * 72)

    if review_count or error_count:
        print()
        print("Bags requiring inspection:")

        for row in rows:
            if row["status"] != "OK":
                print(
                    f"  {row['status']:6s} "
                    f"{row['bag_name']}: "
                    f"{row.get('review_reason', '')}"
                )


if __name__ == "__main__":
    main()
