# SPDX-License-Identifier: Apache-2.0
"""Aggregate M2 speculative-decoding events without pooling request work."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from sglang_omni.profiler.views import (
    assess_completeness,
    event_timestamp_ns,
    events_share_monotonic_clock,
    load_events,
    percentile,
)
from sglang_omni.utils.json import JsonValue

SPEC_BOUNDARY_RE = re.compile(r"^spec_(?P<operation>.+)_(?P<boundary>start|end)$")


def _metadata(event: dict[str, JsonValue]) -> dict[str, JsonValue]:
    value = event.get("metadata")
    return value if isinstance(value, dict) else {}


def build_speculative_report(
    source: str | Path | Iterable[str | Path],
) -> dict[str, JsonValue]:
    """Build per-batch operation rows and per-request acceptance rows.

    Operation durations are monotonic host intervals. Shared boundaries are
    emitted for every request for correlation, then deduplicated here by
    process, stage, batch, iteration, and operation. They are not GPU timings.
    """
    events = load_events(source)
    use_monotonic = events_share_monotonic_clock(events)
    grouped: dict[
        tuple[int, str, int, int, str], dict[str, list[dict[str, JsonValue]]]
    ] = defaultdict(lambda: defaultdict(list))
    iteration_rows: list[dict[str, JsonValue]] = []

    for event in events:
        event_name = event.get("event_name")
        if event_name == "spec_iteration_result":
            metadata = _metadata(event)
            iteration_rows.append(
                {
                    "request_id": event.get("request_id"),
                    "pid": event.get("pid"),
                    "stage": event.get("stage"),
                    **metadata,
                }
            )
            continue
        else:
            pass
        if not isinstance(event_name, str):
            continue
        else:
            pass
        match = SPEC_BOUNDARY_RE.match(event_name)
        if match is None:
            continue
        else:
            pass
        metadata = _metadata(event)
        pid = event.get("pid")
        stage = event.get("stage")
        batch_id = metadata.get("batch_id")
        iteration_id = metadata.get("iteration_id")
        if not all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in (pid, batch_id, iteration_id)
        ) or not isinstance(stage, str):
            continue
        else:
            pass
        key = (
            int(pid),
            stage,
            int(batch_id),
            int(iteration_id),
            match.group("operation"),
        )
        grouped[key][match.group("boundary")].append(event)

    operation_rows: list[dict[str, JsonValue]] = []
    for key, boundaries in sorted(grouped.items()):
        pid, stage, batch_id, iteration_id, operation = key
        starts = boundaries.get("start", [])
        ends = boundaries.get("end", [])
        reference = starts[0] if starts else ends[0]
        metadata = _metadata(reference)
        actual_batch_size = metadata.get("actual_batch_size")
        expected_count = (
            actual_batch_size
            if isinstance(actual_batch_size, int)
            and not isinstance(actual_batch_size, bool)
            else None
        )
        start_ns = (
            max(
                event_timestamp_ns(event, use_monotonic=use_monotonic)
                for event in starts
            )
            if starts
            else None
        )
        end_ns = (
            min(
                event_timestamp_ns(event, use_monotonic=use_monotonic)
                for event in ends
            )
            if ends
            else None
        )
        boundary_complete = (
            expected_count is not None
            and len(starts) == expected_count
            and len(ends) == expected_count
            and start_ns is not None
            and end_ns is not None
            and end_ns >= start_ns
        )
        duration_ms = (
            round((end_ns - start_ns) / 1e6, 6)
            if start_ns is not None and end_ns is not None and end_ns >= start_ns
            else None
        )
        operation_rows.append(
            {
                "pid": pid,
                "stage": stage,
                "batch_id": batch_id,
                "iteration_id": iteration_id,
                "operation": operation,
                "algorithm": metadata.get("algorithm"),
                "phase": metadata.get("phase"),
                "actual_batch_size": expected_count,
                "host_interval_ms": duration_ms,
                "start_event_count": len(starts),
                "end_event_count": len(ends),
                "boundary_complete": boundary_complete,
                "cuda_graph_replay": metadata.get("cuda_graph_replay"),
                "cuda_graph_requested": metadata.get("cuda_graph_requested"),
                "graph_batch_size": metadata.get("graph_batch_size"),
                "clock": (
                    "CLOCK_MONOTONIC" if use_monotonic else "CLOCK_REALTIME"
                ),
            }
        )

    summary_rows: list[dict[str, JsonValue]] = []
    durations_by_operation: dict[str, list[float]] = defaultdict(list)
    incomplete_by_operation: dict[str, int] = defaultdict(int)
    for row in operation_rows:
        operation = row["operation"]
        duration = row["host_interval_ms"]
        assert isinstance(operation, str)
        if isinstance(duration, float):
            durations_by_operation[operation].append(duration)
        else:
            pass
        if row["boundary_complete"] is not True:
            incomplete_by_operation[operation] += 1
        else:
            pass
    for operation, durations in sorted(durations_by_operation.items()):
        durations.sort()
        summary_rows.append(
            {
                "operation": operation,
                "batch_count": len(durations),
                "p50_host_interval_ms": round(percentile(durations, 0.50), 6),
                "p95_host_interval_ms": round(percentile(durations, 0.95), 6),
                "mean_host_interval_ms": round(sum(durations) / len(durations), 6),
                "incomplete_batch_count": incomplete_by_operation[operation],
            }
        )

    completeness = assess_completeness(source)
    return {
        "semantics": {
            "operation_duration": (
                "host monotonic enqueue interval; not synchronized GPU execution time"
            ),
            "accepted_draft_tokens": "excludes the committed bonus token",
            "committed_output_tokens": "includes the committed bonus token",
        },
        "event_storage_completeness": completeness,
        "operation_rows": operation_rows,
        "operation_summary": summary_rows,
        "iteration_rows": iteration_rows,
        "operation_batch_count": len(operation_rows),
        "iteration_request_count": len(iteration_rows),
        "all_operation_boundaries_complete": all(
            row["boundary_complete"] is True for row in operation_rows
        ),
    }


def _write_csv(path: Path, rows: list[dict[str, JsonValue]]) -> None:
    columns = sorted({column for row in rows for column in row})
    with path.open("x", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate SGLang-Omni M2 speculative profiling events"
    )
    parser.add_argument("source", help="Profiler event directory or JSONL file")
    parser.add_argument("--out-dir", required=True, help="Fresh report directory")
    args = parser.parse_args(argv)

    output_dir = Path(args.out_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=False)
    report = build_speculative_report(args.source)
    (output_dir / "speculative_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    _write_csv(
        output_dir / "speculative_operations.csv",
        report["operation_rows"],
    )
    _write_csv(
        output_dir / "speculative_iterations.csv",
        report["iteration_rows"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
else:
    pass
