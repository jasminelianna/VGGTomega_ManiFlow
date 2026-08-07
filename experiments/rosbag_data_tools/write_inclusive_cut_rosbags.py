#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import heapq
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any


def quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def normalize_sqlite_value(value: Any) -> Any:
    if isinstance(value, memoryview):
        return bytes(value)
    return value


def open_read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(
        f"file:{path.as_posix()}?mode=ro",
        uri=True,
    )


def table_exists(
    connection: sqlite3.Connection,
    table_name: str,
) -> bool:
    row = connection.execute(
        """
        SELECT 1
        FROM sqlite_master
        WHERE type = 'table' AND name = ?
        """,
        (table_name,),
    ).fetchone()

    return row is not None


def table_columns(
    connection: sqlite3.Connection,
    table_name: str,
) -> list[str]:
    rows = connection.execute(
        f"PRAGMA table_info({quote_identifier(table_name)})"
    ).fetchall()

    return [str(row[1]) for row in rows]


def schema_sql(
    connection: sqlite3.Connection,
) -> tuple[list[str], list[str]]:
    rows = connection.execute(
        """
        SELECT type, name, sql
        FROM sqlite_master
        WHERE sql IS NOT NULL
          AND name NOT LIKE 'sqlite_%'
        ORDER BY
          CASE type
            WHEN 'table' THEN 0
            WHEN 'index' THEN 1
            WHEN 'trigger' THEN 2
            ELSE 3
          END,
          name
        """
    ).fetchall()

    table_statements: list[str] = []
    later_statements: list[str] = []

    for object_type, _name, sql in rows:
        if object_type == "table":
            table_statements.append(str(sql))
        elif object_type in {"index", "trigger"}:
            later_statements.append(str(sql))

    return table_statements, later_statements


def load_manifest(path: Path) -> list[dict]:
    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        rows = list(csv.DictReader(csv_file))

    if not rows:
        raise RuntimeError("The cut manifest is empty.")

    parsed: list[dict] = []
    seen_names: set[str] = set()

    for row in rows:
        bag_name = row.get("bag_name", "").strip()
        status = row.get("status", "").strip()

        if not bag_name:
            raise RuntimeError(
                "Manifest contains a row without bag_name."
            )

        if bag_name in seen_names:
            raise RuntimeError(
                f"Duplicate manifest bag name: {bag_name}"
            )

        seen_names.add(bag_name)

        if status not in {"OK", "REVIEW"}:
            raise RuntimeError(
                f"{bag_name} has unusable manifest status: {status}"
            )

        cut_text = row.get("cut_timestamp_ns", "").strip()

        if not cut_text:
            raise RuntimeError(
                f"{bag_name} has no cut_timestamp_ns."
            )

        parsed.append({
            "bag_name": bag_name,
            "manifest_status": status,
            "review_reason": row.get(
                "review_reason",
                "",
            ).strip(),
            "cut_timestamp_ns": int(cut_text),
            "cut_offset_s": float(
                row.get("cut_offset_s", "nan")
            ),
        })

    if len(parsed) != 200:
        raise RuntimeError(
            f"Expected 200 manifest rows, found {len(parsed)}."
        )

    return sorted(
        parsed,
        key=lambda item: item["bag_name"],
    )


def copy_auxiliary_tables(
    source_connections: list[sqlite3.Connection],
    output_connection: sqlite3.Connection,
) -> None:
    representative = source_connections[0]

    table_rows = representative.execute(
        """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
          AND name NOT LIKE 'sqlite_%'
        ORDER BY name
        """
    ).fetchall()

    auxiliary_tables = [
        str(row[0])
        for row in table_rows
        if str(row[0]) not in {"topics", "messages"}
    ]

    for table_name in auxiliary_tables:
        columns = table_columns(
            representative,
            table_name,
        )

        if not columns:
            continue

        column_sql = ", ".join(
            quote_identifier(column)
            for column in columns
        )
        placeholders = ", ".join(
            "?"
            for _ in columns
        )

        insert_sql = (
            f"INSERT OR IGNORE INTO "
            f"{quote_identifier(table_name)} "
            f"({column_sql}) VALUES ({placeholders})"
        )

        seen_rows: set[tuple] = set()

        for source_connection in source_connections:
            if not table_exists(
                source_connection,
                table_name,
            ):
                continue

            source_columns = table_columns(
                source_connection,
                table_name,
            )

            if source_columns != columns:
                raise RuntimeError(
                    f"Schema mismatch for table {table_name}."
                )

            select_sql = (
                f"SELECT {column_sql} "
                f"FROM {quote_identifier(table_name)}"
            )

            for raw_row in source_connection.execute(
                select_sql
            ):
                row = tuple(
                    normalize_sqlite_value(value)
                    for value in raw_row
                )

                if row in seen_rows:
                    continue

                seen_rows.add(row)
                output_connection.execute(
                    insert_sql,
                    row,
                )


def copy_topics(
    source_connections: list[sqlite3.Connection],
    output_connection: sqlite3.Connection,
) -> tuple[list[dict[int, int]], int]:
    representative = source_connections[0]
    columns = table_columns(
        representative,
        "topics",
    )

    if "id" not in columns:
        raise RuntimeError(
            "The topics table has no id column."
        )

    id_index = columns.index("id")
    non_id_columns = [
        column
        for column in columns
        if column != "id"
    ]

    select_sql = (
        "SELECT "
        + ", ".join(
            quote_identifier(column)
            for column in columns
        )
        + " FROM topics ORDER BY id"
    )

    insert_sql = (
        "INSERT INTO topics ("
        + ", ".join(
            quote_identifier(column)
            for column in non_id_columns
        )
        + ") VALUES ("
        + ", ".join(
            "?"
            for _ in non_id_columns
        )
        + ")"
    )

    topic_key_to_output_id: dict[tuple, int] = {}
    mappings: list[dict[int, int]] = []

    for source_connection in source_connections:
        source_columns = table_columns(
            source_connection,
            "topics",
        )

        if source_columns != columns:
            raise RuntimeError(
                "Topics schema differs between split DB3 files."
            )

        local_mapping: dict[int, int] = {}

        for raw_row in source_connection.execute(
            select_sql
        ):
            row = tuple(
                normalize_sqlite_value(value)
                for value in raw_row
            )

            source_topic_id = int(row[id_index])

            key = tuple(
                value
                for index, value in enumerate(row)
                if index != id_index
            )

            if key not in topic_key_to_output_id:
                cursor = output_connection.execute(
                    insert_sql,
                    key,
                )
                topic_key_to_output_id[key] = int(
                    cursor.lastrowid
                )

            local_mapping[source_topic_id] = (
                topic_key_to_output_id[key]
            )

        mappings.append(local_mapping)

    return mappings, len(topic_key_to_output_id)


def copy_messages_inclusively(
    source_connections: list[sqlite3.Connection],
    topic_mappings: list[dict[int, int]],
    output_connection: sqlite3.Connection,
    cut_timestamp_ns: int,
) -> dict:
    cursors: list[sqlite3.Cursor] = []
    heap: list[tuple[int, int, int, int, bytes]] = []

    for database_index, source_connection in enumerate(
        source_connections
    ):
        cursor = source_connection.execute(
            """
            SELECT id, topic_id, timestamp, data
            FROM messages
            WHERE timestamp >= ?
            ORDER BY timestamp ASC, id ASC
            """,
            (cut_timestamp_ns,),
        )

        cursors.append(cursor)
        first_row = cursor.fetchone()

        if first_row is not None:
            message_id, topic_id, timestamp_ns, data = (
                first_row
            )

            heapq.heappush(
                heap,
                (
                    int(timestamp_ns),
                    database_index,
                    int(message_id),
                    int(topic_id),
                    bytes(data),
                ),
            )

    insert_sql = """
        INSERT INTO messages (
            topic_id,
            timestamp,
            data
        )
        VALUES (?, ?, ?)
    """

    batch: list[tuple[int, int, sqlite3.Binary]] = []
    copied_messages = 0
    exact_cut_messages = 0
    first_timestamp_ns = None
    last_timestamp_ns = None

    while heap:
        (
            timestamp_ns,
            database_index,
            _message_id,
            source_topic_id,
            data,
        ) = heapq.heappop(heap)

        output_topic_id = topic_mappings[
            database_index
        ].get(source_topic_id)

        if output_topic_id is None:
            raise RuntimeError(
                f"No output mapping for source topic "
                f"{source_topic_id}."
            )

        batch.append(
            (
                output_topic_id,
                timestamp_ns,
                sqlite3.Binary(data),
            )
        )

        copied_messages += 1

        if timestamp_ns == cut_timestamp_ns:
            exact_cut_messages += 1

        if first_timestamp_ns is None:
            first_timestamp_ns = timestamp_ns

        last_timestamp_ns = timestamp_ns

        if len(batch) >= 2000:
            output_connection.executemany(
                insert_sql,
                batch,
            )
            batch.clear()

        next_row = cursors[
            database_index
        ].fetchone()

        if next_row is not None:
            (
                next_message_id,
                next_topic_id,
                next_timestamp_ns,
                next_data,
            ) = next_row

            heapq.heappush(
                heap,
                (
                    int(next_timestamp_ns),
                    database_index,
                    int(next_message_id),
                    int(next_topic_id),
                    bytes(next_data),
                ),
            )

    if batch:
        output_connection.executemany(
            insert_sql,
            batch,
        )

    if copied_messages == 0:
        raise RuntimeError(
            "No messages remained after the cut."
        )

    if exact_cut_messages == 0:
        raise RuntimeError(
            "No message exists exactly at the inclusive "
            "cut timestamp."
        )

    return {
        "copied_messages": copied_messages,
        "exact_cut_messages": exact_cut_messages,
        "first_timestamp_ns": first_timestamp_ns,
        "last_timestamp_ns": last_timestamp_ns,
    }


def validate_output_database(
    output_db3: Path,
    cut_timestamp_ns: int,
    expected_messages: int,
    expected_topics: int,
) -> dict:
    connection = sqlite3.connect(output_db3)

    try:
        (
            message_count,
            minimum_timestamp,
            maximum_timestamp,
        ) = connection.execute(
            """
            SELECT
                COUNT(*),
                MIN(timestamp),
                MAX(timestamp)
            FROM messages
            """
        ).fetchone()

        topic_count = connection.execute(
            "SELECT COUNT(*) FROM topics"
        ).fetchone()[0]

        earlier_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM messages
            WHERE timestamp < ?
            """,
            (cut_timestamp_ns,),
        ).fetchone()[0]

        exact_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM messages
            WHERE timestamp = ?
            """,
            (cut_timestamp_ns,),
        ).fetchone()[0]

    finally:
        connection.close()

    if int(message_count) != expected_messages:
        raise RuntimeError(
            f"Message-count mismatch: output={message_count}, "
            f"expected={expected_messages}."
        )

    if int(topic_count) != expected_topics:
        raise RuntimeError(
            f"Topic-count mismatch: output={topic_count}, "
            f"expected={expected_topics}."
        )

    if int(earlier_count) != 0:
        raise RuntimeError(
            f"Output contains {earlier_count} messages "
            f"before the cut."
        )

    if int(exact_count) == 0:
        raise RuntimeError(
            "Inclusive cut message is absent from output."
        )

    if int(minimum_timestamp) != cut_timestamp_ns:
        raise RuntimeError(
            "The first output timestamp does not equal "
            "the inclusive cut timestamp."
        )

    return {
        "output_message_count": int(message_count),
        "output_topic_count": int(topic_count),
        "output_first_timestamp_ns": int(
            minimum_timestamp
        ),
        "output_last_timestamp_ns": int(
            maximum_timestamp
        ),
        "messages_before_cut": int(earlier_count),
        "messages_exactly_at_cut": int(exact_count),
    }


def reindex_bag(bag_directory: Path) -> str:
    process = subprocess.run(
        [
            "ros2",
            "bag",
            "reindex",
            str(bag_directory),
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    if process.returncode != 0:
        raise RuntimeError(
            "ros2 bag reindex failed:\n"
            + process.stdout
        )

    metadata_path = bag_directory / "metadata.yaml"

    if not metadata_path.is_file():
        raise RuntimeError(
            "Reindex completed without creating metadata.yaml."
        )

    return process.stdout.strip()


def process_bag(
    source_bag: Path,
    final_directory: Path,
    temporary_directory: Path,
    cut_timestamp_ns: int,
) -> dict:
    db3_paths = sorted(source_bag.glob("*.db3"))

    if not db3_paths:
        raise RuntimeError(
            f"No DB3 files found in {source_bag}."
        )

    if temporary_directory.exists():
        shutil.rmtree(temporary_directory)

    temporary_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    output_db3 = temporary_directory / (
        source_bag.name + "_0.db3"
    )

    source_connections = [
        open_read_only(path)
        for path in db3_paths
    ]

    try:
        representative = source_connections[0]

        if not table_exists(
            representative,
            "topics",
        ):
            raise RuntimeError(
                "Source DB3 has no topics table."
            )

        if not table_exists(
            representative,
            "messages",
        ):
            raise RuntimeError(
                "Source DB3 has no messages table."
            )

        table_statements, later_statements = (
            schema_sql(representative)
        )

        output_connection = sqlite3.connect(
            output_db3
        )

        try:
            output_connection.execute(
                "PRAGMA journal_mode = OFF"
            )
            output_connection.execute(
                "PRAGMA synchronous = OFF"
            )
            output_connection.execute(
                "PRAGMA temp_store = MEMORY"
            )
            output_connection.execute(
                "PRAGMA foreign_keys = OFF"
            )

            for statement in table_statements:
                output_connection.execute(statement)

            copy_auxiliary_tables(
                source_connections,
                output_connection,
            )

            topic_mappings, topic_count = copy_topics(
                source_connections,
                output_connection,
            )

            copy_result = copy_messages_inclusively(
                source_connections,
                topic_mappings,
                output_connection,
                cut_timestamp_ns,
            )

            for statement in later_statements:
                output_connection.execute(statement)

            output_connection.commit()

        finally:
            output_connection.close()

    finally:
        for connection in source_connections:
            connection.close()

    validation = validate_output_database(
        output_db3,
        cut_timestamp_ns,
        copy_result["copied_messages"],
        topic_count,
    )

    reindex_bag(temporary_directory)

    if final_directory.exists():
        raise RuntimeError(
            f"Destination already exists: {final_directory}"
        )

    temporary_directory.rename(final_directory)

    return {
        "source_db3_count": len(db3_paths),
        **copy_result,
        **validation,
    }


def existing_output_is_complete(
    bag_directory: Path,
) -> bool:
    return (
        bag_directory.is_dir()
        and (bag_directory / "metadata.yaml").is_file()
        and bool(list(bag_directory.glob("*.db3")))
    )


def write_summary(
    summary_path: Path,
    rows: list[dict],
) -> None:
    fieldnames = sorted({
        key
        for row in rows
        for key in row
    })

    with summary_path.open(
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create inclusive right-gripper-closing ROS 2 "
            "bags while preserving all topics."
        )
    )
    parser.add_argument(
        "--source-root",
        required=True,
    )
    parser.add_argument(
        "--manifest",
        required=True,
    )
    parser.add_argument(
        "--output-root",
        required=True,
    )
    args = parser.parse_args()

    source_root = Path(
        args.source_root
    ).expanduser().resolve()
    manifest_path = Path(
        args.manifest
    ).expanduser().resolve()
    output_root = Path(
        args.output_root
    ).expanduser().resolve()

    if not source_root.is_dir():
        raise FileNotFoundError(
            f"Source root does not exist: {source_root}"
        )

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest does not exist: {manifest_path}"
        )

    manifest_rows = load_manifest(
        manifest_path
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        manifest_path,
        output_root / "inclusive_cut_manifest.csv",
    )

    summary_path = (
        output_root / "cut_write_summary.csv"
    )

    summaries: list[dict] = []

    for index, manifest_row in enumerate(
        manifest_rows,
        start=1,
    ):
        bag_name = manifest_row["bag_name"]
        source_bag = source_root / bag_name
        final_directory = output_root / bag_name
        temporary_directory = output_root / (
            "." + bag_name + ".incomplete"
        )

        print()
        print(
            f"[{index}/{len(manifest_rows)}] {bag_name}"
        )
        print(
            f"  cut offset : "
            f"{manifest_row['cut_offset_s']:.3f} s"
        )
        print(
            f"  manifest   : "
            f"{manifest_row['manifest_status']}"
        )

        base_summary = {
            **manifest_row,
            "source_bag": str(source_bag),
            "output_bag": str(final_directory),
        }

        if existing_output_is_complete(
            final_directory
        ):
            print("  SKIP: complete output already exists")

            summaries.append({
                **base_summary,
                "write_status": "SKIPPED_EXISTING",
            })

            write_summary(
                summary_path,
                summaries,
            )
            continue

        if final_directory.exists():
            print(
                "  ERROR: destination exists but is incomplete"
            )

            summaries.append({
                **base_summary,
                "write_status": "ERROR",
                "write_error": (
                    "Destination exists but is incomplete."
                ),
            })

            write_summary(
                summary_path,
                summaries,
            )
            continue

        try:
            result = process_bag(
                source_bag,
                final_directory,
                temporary_directory,
                manifest_row["cut_timestamp_ns"],
            )

            print(
                f"  WRITTEN: "
                f"{result['output_message_count']} messages, "
                f"{result['output_topic_count']} topics"
            )
            print(
                f"  exact cut messages retained: "
                f"{result['messages_exactly_at_cut']}"
            )

            summaries.append({
                **base_summary,
                "write_status": "WRITTEN",
                **result,
            })

        except Exception as exc:
            if temporary_directory.exists():
                shutil.rmtree(
                    temporary_directory,
                    ignore_errors=True,
                )

            print(f"  ERROR: {exc}")

            summaries.append({
                **base_summary,
                "write_status": "ERROR",
                "write_error": str(exc),
            })

        write_summary(
            summary_path,
            summaries,
        )

    written_count = sum(
        row["write_status"] == "WRITTEN"
        for row in summaries
    )
    skipped_count = sum(
        row["write_status"] == "SKIPPED_EXISTING"
        for row in summaries
    )
    error_count = sum(
        row["write_status"] == "ERROR"
        for row in summaries
    )

    print()
    print("=" * 76)
    print("INCLUSIVE CUT WRITING SUMMARY")
    print("=" * 76)
    print(f"Manifest bags      : {len(manifest_rows)}")
    print(f"Written            : {written_count}")
    print(f"Skipped existing   : {skipped_count}")
    print(f"Errors             : {error_count}")
    print(f"Output root        : {output_root}")
    print(f"Summary CSV        : {summary_path}")
    print("=" * 76)

    if error_count:
        print()
        print("Bags with errors:")

        for row in summaries:
            if row["write_status"] == "ERROR":
                print(
                    f"  {row['bag_name']}: "
                    f"{row.get('write_error', '')}"
                )

        sys.exit(1)


if __name__ == "__main__":
    main()
