# SPDX-License-Identifier: Apache-2.0
"""M2 speculative report aggregation semantics."""

from __future__ import annotations

import json
import os
from pathlib import Path

from sglang_omni.profiler.speculative import build_speculative_report


def test_speculative_report_deduplicates_shared_batch_boundaries(
    tmp_path: Path,
) -> None:
    events = []
    for request_id, context_length in (("r1", 10), ("r2", 20)):
        for boundary, timestamp_ns in (("start", 1_000), ("end", 2_001_000)):
            events.append(
                {
                    "request_id": request_id,
                    "stage": "thinker",
                    "event_name": f"spec_target_verification_{boundary}",
                    "timestamp_ns": timestamp_ns,
                    "monotonic_ns": timestamp_ns,
                    "clock": "CLOCK_MONOTONIC",
                    "host_boot_id": "boot-1",
                    "run_id": "run",
                    "pid": os.getpid(),
                    "metadata": {
                        "batch_id": 7,
                        "iteration_id": 7,
                        "actual_batch_size": 2,
                        "algorithm": "eagle3",
                        "phase": "decode",
                        "context_length": context_length,
                    },
                }
            )
    event_path = tmp_path / f"events_thinker_{os.getpid()}.jsonl"
    event_path.write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )

    report = build_speculative_report(event_path)

    assert report["operation_batch_count"] == 1
    row = report["operation_rows"][0]
    assert row["host_interval_ms"] == 2.0
    assert row["start_event_count"] == 2
    assert row["end_event_count"] == 2
    assert row["boundary_complete"] is True
