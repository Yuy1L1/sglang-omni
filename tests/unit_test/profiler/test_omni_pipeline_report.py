# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path

from sglang_omni.profiler.omni_pipeline import build_report


def make_event(
    request_id: str, event_name: str, monotonic_ns: int, **metadata: object
) -> dict[str, object]:
    return {
        "request_id": request_id,
        "stage": "talker_ar",
        "event_name": event_name,
        "timestamp_ns": monotonic_ns + 100,
        "monotonic_ns": monotonic_ns,
        "clock": "CLOCK_MONOTONIC",
        "host_boot_id": "boot",
        "run_id": "pipeline-test",
        "pid": 7,
        "metadata": metadata,
    }


def test_pipeline_report_pairs_code_predictor_and_excludes_engine_row(
    tmp_path: Path,
) -> None:
    events = [
        make_event("r1", "request_admission", 1),
        make_event(
            "r1",
            "code_predictor_host_start",
            10,
            batch_id=3,
            phase="prefill",
            actual_batch_size=1,
        ),
        make_event(
            "r1",
            "code_predictor_host_end",
            30,
            batch_id=3,
            phase="prefill",
            actual_batch_size=1,
            status="success",
        ),
        make_event(
            "r1",
            "stage_stream_chunk_sent",
            35,
            to_stage="code2wav",
            chunk_id=8,
        ),
        make_event("r1", "terminal_response", 50),
        make_event("__memory_engine__", "memory_static_census_complete", 60),
    ]
    event_path = tmp_path / "events_talker_7.jsonl"
    event_path.write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )

    report, tables = build_report(tmp_path)

    assert report["request_count"] == 1
    assert report["counts"]["code_predictor_host_windows"] == 1
    assert tables["code_predictor_host_windows"][0]["host_enqueue_wall_ms"] == 0.00002
    assert report["event_pair_completeness"]["unmatched_transfer_send_count"] == 1

