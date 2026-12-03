# SPDX-License-Identifier: Apache-2.0
"""Export stable RQ4 summaries from an Nsight Systems SQLite database."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Iterable


def table_names(connection: sqlite3.Connection) -> list[str]:
    return [
        str(row[0])
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
    ]


def columns(connection: sqlite3.Connection, table: str) -> list[str]:
    return [str(row[1]) for row in connection.execute(f'PRAGMA table_info("{table}")')]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        if not keys:
            return
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def resolve_string(value: object, strings: dict[int, str]) -> object:
    return strings.get(value, value) if isinstance(value, int) else value


def load_strings(connection: sqlite3.Connection, tables: set[str]) -> dict[int, str]:
    if "StringIds" not in tables:
        return {}
    cols = set(columns(connection, "StringIds"))
    id_col = "id" if "id" in cols else None
    value_col = "value" if "value" in cols else None
    if id_col is None or value_col is None:
        return {}
    return {
        int(row[0]): str(row[1])
        for row in connection.execute(
            f'SELECT "{id_col}", "{value_col}" FROM "StringIds"'
        )
    }


def fetch_rows(connection: sqlite3.Connection, table: str) -> list[dict[str, object]]:
    cursor = connection.execute(f'SELECT * FROM "{table}"')
    names = [str(item[0]) for item in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor]


def first_key(row: dict[str, object], candidates: Iterable[str]) -> object | None:
    for key in candidates:
        if key in row:
            return row[key]
    return None


def activity_rows(
    connection: sqlite3.Connection,
    table: str,
    strings: dict[int, str],
) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for raw in fetch_rows(connection, table):
        start = first_key(raw, ("start", "startNs", "timestamp"))
        end = first_key(raw, ("end", "endNs"))
        name_value = first_key(
            raw,
            ("demangledName", "shortName", "name", "nameId", "textId"),
        )
        result.append(
            {
                **raw,
                "start_ns": start,
                "end_ns": end,
                "duration_ns": (
                    int(end) - int(start)
                    if isinstance(start, int) and isinstance(end, int)
                    else None
                ),
                "device_id": first_key(raw, ("deviceId", "device", "gpuId")),
                "context_id": first_key(raw, ("contextId", "context")),
                "stream_id": first_key(raw, ("streamId", "stream")),
                "global_tid": first_key(raw, ("globalTid", "globalTId", "tid")),
                "correlation_id": first_key(raw, ("correlationId", "correlation")),
                "name": resolve_string(name_value, strings),
            }
        )
    return result


def activity_rows_from_tables(
    connection: sqlite3.Connection,
    tables: list[str],
    strings: dict[int, str],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for table in tables:
        rows.extend(
            {"source_table": table, **row}
            for row in activity_rows(connection, table, strings)
        )
    return rows


def merged_busy(intervals: list[tuple[int, int]]) -> tuple[int, list[int], int | None, int | None]:
    valid = sorted((start, end) for start, end in intervals if end >= start)
    if not valid:
        return 0, [], None, None
    merged: list[tuple[int, int]] = []
    for start, end in valid:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    busy = sum(end - start for start, end in merged)
    gaps = [merged[index][0] - merged[index - 1][1] for index in range(1, len(merged))]
    return busy, gaps, merged[0][0], merged[-1][1]


def summarize(values: list[float]) -> dict[str, object]:
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}

    def pct(fraction: float) -> float:
        position = (len(ordered) - 1) * fraction
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

    return {
        "count": len(ordered),
        "mean": sum(ordered) / len(ordered),
        "p50": pct(0.50),
        "p95": pct(0.95),
        "max": ordered[-1],
    }


def analyze(database: Path) -> tuple[dict[str, object], dict[str, list[dict[str, object]]]]:
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        names = table_names(connection)
        tables = set(names)
        schema = {name: columns(connection, name) for name in names}
        strings = load_strings(connection, tables)
        activity_tables = [
            name for name in names if name.startswith("CUPTI_ACTIVITY_KIND_")
        ]
        kernel_tables = [name for name in activity_tables if "KERNEL" in name]
        memcpy_tables = [name for name in activity_tables if "MEMCPY" in name]
        memset_tables = [name for name in activity_tables if "MEMSET" in name]
        runtime_tables = [name for name in activity_tables if name.endswith("RUNTIME")]
        nvtx_table = "NVTX_EVENTS" if "NVTX_EVENTS" in tables else None

        kernels = activity_rows_from_tables(connection, kernel_tables, strings)
        memcpys = activity_rows_from_tables(connection, memcpy_tables, strings)
        memsets = activity_rows_from_tables(connection, memset_tables, strings)
        runtime = activity_rows_from_tables(connection, runtime_tables, strings)
        nvtx = activity_rows(connection, nvtx_table, strings) if nvtx_table else []

        gpu_intervals: dict[object, list[tuple[int, int]]] = defaultdict(list)
        for row in [*kernels, *memcpys, *memsets]:
            start, end = row.get("start_ns"), row.get("end_ns")
            if isinstance(start, int) and isinstance(end, int):
                gpu_intervals[row.get("device_id")].append((start, end))
        gpu_rows: list[dict[str, object]] = []
        for device, intervals in sorted(gpu_intervals.items(), key=lambda item: str(item[0])):
            busy_ns, gaps_ns, start_ns, end_ns = merged_busy(intervals)
            span_ns = end_ns - start_ns if start_ns is not None and end_ns is not None else 0
            gap_ms = [gap / 1e6 for gap in gaps_ns]
            gpu_rows.append(
                {
                    "device_id": device,
                    "capture_activity_start_ns": start_ns,
                    "capture_activity_end_ns": end_ns,
                    "activity_span_ns": span_ns,
                    "gpu_activity_busy_ns": busy_ns,
                    "gpu_activity_busy_ratio": busy_ns / span_ns if span_ns else None,
                    "idle_gap_count": len(gaps_ns),
                    "idle_gap_mean_ms": summarize(gap_ms)["mean"],
                    "idle_gap_p50_ms": summarize(gap_ms)["p50"],
                    "idle_gap_p95_ms": summarize(gap_ms)["p95"],
                    "idle_gap_max_ms": summarize(gap_ms)["max"],
                }
            )

        for row in memcpys:
            row["bytes"] = first_key(row, ("bytes", "size", "byteCount"))
            row["copy_kind"] = first_key(row, ("copyKind", "kind"))
        runtime_interesting = []
        for row in runtime:
            name = str(row.get("name", ""))
            if "Launch" in name or "Synchronize" in name or "WaitEvent" in name:
                runtime_interesting.append(row)

        scheduler_tables = [
            name
            for name in names
            if "SCHED" in name.upper() or "CONTEXT_SWITCH" in name.upper()
        ]
        missing_gpu_activity = []
        if not kernel_tables:
            missing_gpu_activity.append("kernel_activity_table")
        elif not kernels:
            missing_gpu_activity.append("kernel_activity_rows")
        if not runtime_tables:
            missing_gpu_activity.append("cuda_runtime_activity_table")
        elif not runtime:
            missing_gpu_activity.append("cuda_runtime_activity_rows")
        capture_level = (
            "gpu_execution"
            if kernels and runtime
            else "host_only"
            if nvtx or "OSRT_API" in tables
            else "metadata_only"
        )
        report: dict[str, object] = {
            "semantics": {
                "gpu_activity_busy_ratio": "union of kernel, memcpy, and memset intervals divided by their first-to-last activity span; this is not MFU",
                "gpu_intervals": "device execution timestamps from CUPTI",
                "runtime_api": "CPU-side CUDA API intervals; not device execution time",
                "nvtx": "CPU annotation intervals; CUDA Graph replay may not preserve nested Python NVTX ranges",
                "batch_cost": "join NVTX/model batch ranges to request-event batch_id separately; do not assign a shared interval to every request",
            },
            "database": str(database),
            "capture_level": capture_level,
            "gpu_activity_complete": not missing_gpu_activity,
            "missing_gpu_activity": missing_gpu_activity,
            "activity_tables": {
                "kernel": kernel_tables,
                "runtime": runtime_tables,
                "memcpy": memcpy_tables,
                "memset": memset_tables,
            },
            "tables": names,
            "schema": schema,
            "counts": {
                "kernels": len(kernels),
                "memcpys": len(memcpys),
                "memsets": len(memsets),
                "cuda_runtime_calls": len(runtime),
                "cuda_launch_or_sync_calls": len(runtime_interesting),
                "nvtx_events": len(nvtx),
            },
            "scheduler_tables": scheduler_tables,
            "cpu_scheduler_execution_wait_supported": bool(scheduler_tables),
            "gpu_summary": gpu_rows,
        }
        return report, {
            "gpu_summary": gpu_rows,
            "cuda_kernels": kernels,
            "cuda_memcpy": memcpys,
            "cuda_memset": memsets,
            "cuda_launch_sync": runtime_interesting,
            "nvtx_events": nvtx,
        }
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze an Nsight Systems SQLite export")
    parser.add_argument("database", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error(f"output directory must be empty: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report, tables = analyze(args.database)
    (args.out_dir / "nsys_summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for name, rows in tables.items():
        write_csv(args.out_dir / f"{name}.csv", rows)


if __name__ == "__main__":
    main()
