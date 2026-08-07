#!/usr/bin/env bash
set -eo pipefail

set +u
source /opt/ros/humble/setup.bash
set -u

SRC="/media/cartin/T7 Shield/24 Jul_thin_wristcam"
OUT="/media/cartin/T7 Shield/24-28Jul-edited_thin-wristcam_GripperClosed"
MANIFEST="/home/cartin/Downloads/24-28Jul_inclusive_cut_manifest.csv"
WRITER="/home/cartin/Downloads/write_inclusive_cut_rosbags.py"
LOG="/home/cartin/Downloads/24-28Jul_inclusive_cut_resume.log"

SNAP_BEFORE="/home/cartin/Downloads/24-28Jul_source_snapshot_before.txt"
SNAP_AFTER="/home/cartin/Downloads/24-28Jul_source_snapshot_after.txt"

echo "============================================================"
echo "FOOLPROOF INCLUSIVE ROSBAG RESUME"
echo "============================================================"
echo "READ-ONLY source:"
echo "  $SRC"
echo
echo "Output:"
echo "  $OUT"
echo

[[ -d "$SRC" ]] || {
    echo "ERROR: Source root does not exist."
    exit 1
}

[[ -f "$MANIFEST" ]] || {
    echo "ERROR: Manifest does not exist."
    exit 1
}

[[ -f "$WRITER" ]] || {
    echo "ERROR: Writer script does not exist."
    exit 1
}

echo "========== CURRENT DISK SPACE =========="
df -h / "/media/cartin/T7 Shield"

echo
echo "========== EXTERNAL-DRIVE TRASH =========="
du -sh "/media/cartin/T7 Shield/.Trash-1000" 2>/dev/null || \
    echo "No external-drive Trash directory found."

echo
echo "========== SOURCE SNAPSHOT =========="

find "$SRC" \
    -type f \
    \( -name '*.db3' -o -name 'metadata.yaml' \) \
    -printf '%P|%s|%T@\n' \
    | LC_ALL=C sort > "$SNAP_BEFORE"

echo "Source files recorded:"
wc -l < "$SNAP_BEFORE"

verify_source_unchanged() {
    find "$SRC" \
        -type f \
        \( -name '*.db3' -o -name 'metadata.yaml' \) \
        -printf '%P|%s|%T@\n' \
        | LC_ALL=C sort > "$SNAP_AFTER"

    if cmp -s "$SNAP_BEFORE" "$SNAP_AFTER"; then
        echo
        echo "SOURCE IMMUTABILITY CHECK: PASS"
        echo "No source DB3 or metadata size/mtime changed."
        return 0
    fi

    echo
    echo "CRITICAL: SOURCE SNAPSHOT CHANGED"
    echo "Differences:"
    diff -u "$SNAP_BEFORE" "$SNAP_AFTER" | head -n 100 || true
    return 90
}

on_exit() {
    status=$?
    trap - EXIT

    if ! verify_source_unchanged; then
        status=90
    fi

    exit "$status"
}

trap on_exit EXIT

mkdir -p "$OUT"

echo
echo "========== CLEANING ONLY OUR TEMP OUTPUTS =========="

find "$OUT" \
    -mindepth 1 -maxdepth 1 \
    -type d -name '.session_*.incomplete' \
    -print \
    -exec rm -rf -- {} +

echo
echo "========== PREFLIGHT VALIDATION AND SPACE ESTIMATE =========="

/usr/bin/python3 - <<'PY'
from __future__ import annotations

import csv
import shutil
import sqlite3
import sys
from pathlib import Path


SRC = Path(
    "/media/cartin/T7 Shield/24 Jul_thin_wristcam"
)
OUT = Path(
    "/media/cartin/T7 Shield/"
    "24-28Jul-edited_thin-wristcam_GripperClosed"
)
MANIFEST = Path(
    "/home/cartin/Downloads/"
    "24-28Jul_inclusive_cut_manifest.csv"
)

GIB = 1024 ** 3


def open_read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(
        f"file:{path.as_posix()}?mode=ro",
        uri=True,
    )


def database_stats(
    db3_paths: list[Path],
    cut_timestamp_ns: int | None = None,
) -> dict:
    total_messages = 0
    payload_bytes = 0
    minimum_timestamp = None
    maximum_timestamp = None
    earlier_messages = 0
    exact_messages = 0
    topics: set[tuple[str, str]] = set()

    for db3_path in db3_paths:
        connection = open_read_only(db3_path)

        try:
            row = connection.execute(
                """
                SELECT
                    COUNT(*),
                    MIN(timestamp),
                    MAX(timestamp),
                    COALESCE(SUM(LENGTH(data)), 0)
                FROM messages
                """
            ).fetchone()

            count = int(row[0])
            local_minimum = row[1]
            local_maximum = row[2]
            local_payload = int(row[3])

            total_messages += count
            payload_bytes += local_payload

            if local_minimum is not None:
                local_minimum = int(local_minimum)

                if minimum_timestamp is None:
                    minimum_timestamp = local_minimum
                else:
                    minimum_timestamp = min(
                        minimum_timestamp,
                        local_minimum,
                    )

            if local_maximum is not None:
                local_maximum = int(local_maximum)

                if maximum_timestamp is None:
                    maximum_timestamp = local_maximum
                else:
                    maximum_timestamp = max(
                        maximum_timestamp,
                        local_maximum,
                    )

            topics.update(
                (str(name), str(message_type))
                for name, message_type
                in connection.execute(
                    "SELECT name, type FROM topics"
                )
            )

            if cut_timestamp_ns is not None:
                earlier_messages += int(
                    connection.execute(
                        """
                        SELECT COUNT(*)
                        FROM messages
                        WHERE timestamp < ?
                        """,
                        (cut_timestamp_ns,),
                    ).fetchone()[0]
                )

                exact_messages += int(
                    connection.execute(
                        """
                        SELECT COUNT(*)
                        FROM messages
                        WHERE timestamp = ?
                        """,
                        (cut_timestamp_ns,),
                    ).fetchone()[0]
                )

        finally:
            connection.close()

    return {
        "messages": total_messages,
        "payload_bytes": payload_bytes,
        "minimum_timestamp": minimum_timestamp,
        "maximum_timestamp": maximum_timestamp,
        "earlier_messages": earlier_messages,
        "exact_messages": exact_messages,
        "topics": topics,
    }


with MANIFEST.open(
    "r",
    newline="",
    encoding="utf-8",
) as csv_file:
    rows = list(csv.DictReader(csv_file))

if len(rows) != 200:
    raise RuntimeError(
        f"Expected 200 manifest rows, found {len(rows)}."
    )

seen_names: set[str] = set()
complete_rows: list[dict] = []
missing_rows: list[dict] = []
size_to_payload_ratios: list[float] = []

for row in rows:
    bag_name = row["bag_name"].strip()
    cut_timestamp_ns = int(row["cut_timestamp_ns"])

    if bag_name in seen_names:
        raise RuntimeError(
            f"Duplicate manifest name: {bag_name}"
        )

    seen_names.add(bag_name)

    source_bag = SRC / bag_name
    output_bag = OUT / bag_name

    source_db3 = sorted(source_bag.glob("*.db3"))

    if not source_bag.is_dir() or not source_db3:
        raise RuntimeError(
            f"Missing source bag or DB3: {source_bag}"
        )

    if output_bag.exists():
        output_db3 = sorted(output_bag.glob("*.db3"))
        metadata = output_bag / "metadata.yaml"

        if not output_bag.is_dir():
            raise RuntimeError(
                f"Output path is not a directory: {output_bag}"
            )

        if not output_db3 or not metadata.is_file():
            raise RuntimeError(
                f"Incomplete existing output: {output_bag}"
            )

        output_stats = database_stats(
            output_db3,
            cut_timestamp_ns,
        )

        if output_stats["messages"] <= 0:
            raise RuntimeError(
                f"Existing output contains no messages: {bag_name}"
            )

        if output_stats["minimum_timestamp"] != cut_timestamp_ns:
            raise RuntimeError(
                f"Wrong first timestamp in existing output: "
                f"{bag_name}"
            )

        if output_stats["earlier_messages"] != 0:
            raise RuntimeError(
                f"Existing output contains pre-cut messages: "
                f"{bag_name}"
            )

        if output_stats["exact_messages"] < 1:
            raise RuntimeError(
                f"Existing output omitted the inclusive cut "
                f"message: {bag_name}"
            )

        output_size = sum(
            path.stat().st_size
            for path in output_bag.rglob("*")
            if path.is_file()
        )

        payload = output_stats["payload_bytes"]

        if payload > 0:
            size_to_payload_ratios.append(
                output_size / payload
            )

        complete_rows.append(row)

    else:
        missing_rows.append(row)

if len(complete_rows) + len(missing_rows) != 200:
    raise RuntimeError(
        "Complete plus missing output count is not 200."
    )

missing_payload_bytes = 0
missing_message_count = 0

for row in missing_rows:
    bag_name = row["bag_name"].strip()
    cut_timestamp_ns = int(row["cut_timestamp_ns"])
    source_bag = SRC / bag_name

    for db3_path in sorted(source_bag.glob("*.db3")):
        connection = open_read_only(db3_path)

        try:
            row_stats = connection.execute(
                """
                SELECT
                    COUNT(*),
                    COALESCE(SUM(LENGTH(data)), 0)
                FROM messages
                WHERE timestamp >= ?
                """,
                (cut_timestamp_ns,),
            ).fetchone()

            missing_message_count += int(row_stats[0])
            missing_payload_bytes += int(row_stats[1])

        finally:
            connection.close()

if size_to_payload_ratios:
    sorted_ratios = sorted(size_to_payload_ratios)
    percentile_index = min(
        len(sorted_ratios) - 1,
        int(0.95 * (len(sorted_ratios) - 1)),
    )
    observed_factor = sorted_ratios[percentile_index]
else:
    observed_factor = 1.0

# Never estimate less than 35% filesystem/database overhead.
overhead_factor = max(1.35, observed_factor)

# Add 12 GiB that remains unused as a safety reserve.
estimated_remaining_bytes = int(
    missing_payload_bytes * overhead_factor
)
required_free_bytes = estimated_remaining_bytes + 12 * GIB

free_bytes = shutil.disk_usage(OUT.parent).free

print(f"Manifest bags                 : {len(rows)}")
print(f"Validated existing outputs    : {len(complete_rows)}")
print(f"Missing outputs               : {len(missing_rows)}")
print(f"Missing retained messages     : {missing_message_count}")
print(
    "Missing serialized payload   : "
    f"{missing_payload_bytes / GIB:.2f} GiB"
)
print(
    "Observed/output factor used  : "
    f"{overhead_factor:.3f}x"
)
print(
    "Estimated additional output  : "
    f"{estimated_remaining_bytes / GIB:.2f} GiB"
)
print(
    "Required including reserve   : "
    f"{required_free_bytes / GIB:.2f} GiB"
)
print(
    "Currently free on T7         : "
    f"{free_bytes / GIB:.2f} GiB"
)

if not missing_rows:
    print()
    print("PREFLIGHT RESULT: ALREADY COMPLETE")
    sys.exit(0)

if free_bytes < required_free_bytes:
    print()
    print("PREFLIGHT RESULT: INSUFFICIENT SPACE")
    print(
        "The writer has NOT been started. Free more SSD "
        "space and rerun this same script."
    )
    sys.exit(2)

print()
print("PREFLIGHT RESULT: PASS")
print(
    "There is enough space to resume while preserving "
    "a 12 GiB reserve."
)
PY

echo
echo "========== RESUMING WRITER =========="

set -o pipefail

/usr/bin/python3 "$WRITER" \
    --source-root "$SRC" \
    --manifest "$MANIFEST" \
    --output-root "$OUT" \
    2>&1 | tee "$LOG"

echo
echo "========== FINAL 200-BAG AUDIT =========="

/usr/bin/python3 - <<'PY'
from __future__ import annotations

import csv
import sqlite3
from datetime import datetime
from pathlib import Path


SRC = Path(
    "/media/cartin/T7 Shield/24 Jul_thin_wristcam"
)
OUT = Path(
    "/media/cartin/T7 Shield/"
    "24-28Jul-edited_thin-wristcam_GripperClosed"
)
MANIFEST = Path(
    "/home/cartin/Downloads/"
    "24-28Jul_inclusive_cut_manifest.csv"
)
SUMMARY = OUT / "cut_write_summary.csv"
COMPLETE_MARKER = OUT / "DATASET_COMPLETE.txt"


def open_read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(
        f"file:{path.as_posix()}?mode=ro",
        uri=True,
    )


def collect_topics(db3_paths: list[Path]) -> set[tuple[str, str]]:
    topics: set[tuple[str, str]] = set()

    for db3_path in db3_paths:
        connection = open_read_only(db3_path)

        try:
            topics.update(
                (str(name), str(message_type))
                for name, message_type
                in connection.execute(
                    "SELECT name, type FROM topics"
                )
            )
        finally:
            connection.close()

    return topics


with MANIFEST.open(
    "r",
    newline="",
    encoding="utf-8",
) as csv_file:
    manifest_rows = list(csv.DictReader(csv_file))

if len(manifest_rows) != 200:
    raise RuntimeError(
        f"Manifest contains {len(manifest_rows)} rows, not 200."
    )

errors: list[str] = []
total_messages = 0

for index, row in enumerate(manifest_rows, start=1):
    bag_name = row["bag_name"].strip()
    cut_timestamp_ns = int(row["cut_timestamp_ns"])

    source_bag = SRC / bag_name
    output_bag = OUT / bag_name

    source_db3 = sorted(source_bag.glob("*.db3"))
    output_db3 = sorted(output_bag.glob("*.db3"))

    if not output_bag.is_dir():
        errors.append(f"{bag_name}: missing output directory")
        continue

    if not output_db3:
        errors.append(f"{bag_name}: missing output DB3")
        continue

    if not (output_bag / "metadata.yaml").is_file():
        errors.append(f"{bag_name}: missing metadata.yaml")
        continue

    message_count = 0
    minimum_timestamp = None
    earlier_count = 0
    exact_count = 0

    for db3_path in output_db3:
        connection = open_read_only(db3_path)

        try:
            row_stats = connection.execute(
                """
                SELECT COUNT(*), MIN(timestamp)
                FROM messages
                """
            ).fetchone()

            message_count += int(row_stats[0])

            if row_stats[1] is not None:
                local_minimum = int(row_stats[1])

                if minimum_timestamp is None:
                    minimum_timestamp = local_minimum
                else:
                    minimum_timestamp = min(
                        minimum_timestamp,
                        local_minimum,
                    )

            earlier_count += int(
                connection.execute(
                    """
                    SELECT COUNT(*)
                    FROM messages
                    WHERE timestamp < ?
                    """,
                    (cut_timestamp_ns,),
                ).fetchone()[0]
            )

            exact_count += int(
                connection.execute(
                    """
                    SELECT COUNT(*)
                    FROM messages
                    WHERE timestamp = ?
                    """,
                    (cut_timestamp_ns,),
                ).fetchone()[0]
            )

        finally:
            connection.close()

    if message_count <= 0:
        errors.append(f"{bag_name}: zero messages")

    if minimum_timestamp != cut_timestamp_ns:
        errors.append(
            f"{bag_name}: first timestamp is not the cut timestamp"
        )

    if earlier_count != 0:
        errors.append(
            f"{bag_name}: contains {earlier_count} pre-cut messages"
        )

    if exact_count < 1:
        errors.append(
            f"{bag_name}: inclusive cut message is missing"
        )

    source_topics = collect_topics(source_db3)
    output_topics = collect_topics(output_db3)

    if source_topics != output_topics:
        errors.append(
            f"{bag_name}: source/output topic sets differ"
        )

    total_messages += message_count

    if index == 1 or index % 20 == 0 or index == 200:
        print(f"[{index}/200] validated")

incomplete_directories = sorted(
    OUT.glob(".session_*.incomplete")
)

if incomplete_directories:
    errors.append(
        f"{len(incomplete_directories)} incomplete temp "
        f"directories remain"
    )

if not SUMMARY.is_file():
    errors.append("cut_write_summary.csv is missing")
else:
    with SUMMARY.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        summary_rows = list(csv.DictReader(csv_file))

    if len(summary_rows) != 200:
        errors.append(
            f"Summary has {len(summary_rows)} rows, not 200"
        )

    summary_errors = [
        row
        for row in summary_rows
        if row.get("write_status") == "ERROR"
    ]

    if summary_errors:
        errors.append(
            f"Summary contains {len(summary_errors)} errors"
        )

if errors:
    print()
    print("FINAL AUDIT: FAIL")

    for error in errors:
        print("  -", error)

    raise SystemExit(1)

marker_text = (
    "INCLUSIVE CUT DATASET COMPLETE\n"
    f"Validated at: {datetime.now().isoformat()}\n"
    "Validated bags: 200\n"
    f"Total retained messages: {total_messages}\n"
    "Cut policy: retain timestamp_ns >= cut_timestamp_ns\n"
    "Right gripper topic: /gripper2/joint_states\n"
    "Clamp motion included: YES\n"
    "All source/output topic sets identical: YES\n"
    "Pre-cut messages present: NO\n"
)

COMPLETE_MARKER.write_text(
    marker_text,
    encoding="utf-8",
)

print()
print("=" * 72)
print("FINAL AUDIT: PASS")
print("Validated bags             : 200")
print(f"Total retained messages    : {total_messages}")
print("Complete clamp included    : YES")
print("All original topics kept   : YES")
print("Pre-cut messages found     : 0")
print(f"Completion marker          : {COMPLETE_MARKER}")
print("=" * 72)
PY

echo
echo "========== FINAL DISK SPACE =========="
df -h "/media/cartin/T7 Shield"

echo
echo "ALL OPERATIONS COMPLETED SUCCESSFULLY."
