# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sglang_omni.profiler.memory import (
    build_memory_report,
    kv_allocator_snapshot,
    module_storage_snapshot,
    process_memory_snapshot,
    shared_storage_bytes,
)
from sglang_omni.utils.gpu_memory import GpuMemorySnapshot


class SharedModule(torch.nn.Module):
    def __init__(self, weight: torch.nn.Parameter) -> None:
        super().__init__()
        self.weight = weight
        self.register_buffer("persistent", torch.zeros(7, dtype=torch.float32))


def test_module_storage_snapshot_deduplicates_and_reports_overlap() -> None:
    shared = torch.nn.Parameter(torch.zeros(11, dtype=torch.float32))
    left = SharedModule(shared)
    right = SharedModule(shared)

    left_snapshot = module_storage_snapshot(left)
    right_snapshot = module_storage_snapshot(right)

    assert left_snapshot.parameter_bytes == shared.untyped_storage().nbytes()
    assert left_snapshot.buffer_bytes == left.persistent.untyped_storage().nbytes()
    assert shared_storage_bytes(left_snapshot, right_snapshot) == (
        shared.untyped_storage().nbytes()
    )


def test_kv_allocator_snapshot_keeps_capacity_and_occupancy_distinct() -> None:
    allocator = SimpleNamespace(
        size=100,
        available_size=lambda: 40,
        get_kvcache=lambda: SimpleNamespace(mem_usage=2.0),
    )

    snapshot = kv_allocator_snapshot(allocator, role="target")

    assert snapshot["capacity_tokens"] == 100
    assert snapshot["occupied_tokens"] == 60
    assert snapshot["capacity_bytes"] == 2 * (1 << 30)
    assert snapshot["occupied_bytes_estimate"] == int(1.2 * (1 << 30))


def test_memory_report_flags_batch_rows_without_static_census(tmp_path: Path) -> None:
    event_path = tmp_path / "events_thinker_123.jsonl"
    status_path = tmp_path / "run_status_123.json"
    event = {
        "request_id": "r1",
        "stage": "thinker",
        "event_name": "memory_batch_snapshot",
        "timestamp_ns": 10,
        "monotonic_ns": 9,
        "clock": "CLOCK_MONOTONIC",
        "host_boot_id": "boot",
        "run_id": "m4-test",
        "pid": 123,
        "metadata": {"target_kv_occupied_tokens": 12},
    }
    event_path.write_text(json.dumps(event) + "\n", encoding="utf-8")
    status_path.write_text(
        json.dumps(
            {
                "run_id": "m4-test",
                "pid": 123,
                "complete": True,
                "written_events": 1,
                "dropped_events": 0,
                "unwritten_events": 0,
                "incomplete_reasons": [],
            }
        ),
        encoding="utf-8",
    )

    report = build_memory_report(tmp_path)

    assert report["summary"]["peak_target_kv_occupied_tokens"] == 12
    assert report["summary"]["missing_static_census"] == [
        {"run_id": "m4-test", "pid": 123, "stage": "thinker"}
    ]


def test_process_memory_snapshot_keeps_device_and_process_domains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "sglang_omni.profiler.memory.get_gpu_memory_snapshot",
        lambda gpu_id: GpuMemorySnapshot(
            logical_gpu_id=gpu_id,
            device_id=7,
            process_used_bytes=100,
            device_used_bytes=900,
            device_free_bytes=1100,
            device_total_bytes=2000,
        ),
    )

    snapshot = process_memory_snapshot(0)

    assert snapshot["nvml_process_used_bytes"] == 100
    assert snapshot["nvml_device_used_bytes"] == 900
    assert snapshot["nvml_device_free_bytes"] == 1100
    assert snapshot["nvml_device_total_bytes"] == 2000


def test_memory_report_flags_unclosed_process_window(tmp_path: Path) -> None:
    event_path = tmp_path / "events_thinker_123.jsonl"
    status_path = tmp_path / "run_status_123.json"
    event = {
        "request_id": "__memory_engine__",
        "stage": "thinker",
        "event_name": "memory_process_snapshot",
        "timestamp_ns": 10,
        "monotonic_ns": 9,
        "clock": "CLOCK_MONOTONIC",
        "host_boot_id": "boot",
        "run_id": "m4-test",
        "pid": 123,
        "metadata": {"snapshot": "m4_start"},
    }
    event_path.write_text(json.dumps(event) + "\n", encoding="utf-8")
    status_path.write_text(
        json.dumps(
            {
                "run_id": "m4-test",
                "pid": 123,
                "complete": True,
                "written_events": 1,
                "dropped_events": 0,
                "unwritten_events": 0,
                "incomplete_reasons": [],
            }
        ),
        encoding="utf-8",
    )

    report = build_memory_report(tmp_path)

    assert report["summary"]["missing_final_process_snapshot"] == [
        {"run_id": "m4-test", "pid": 123, "stage": "thinker"}
    ]


def test_m4_timeseries_events_fit_recorder_metadata_limits() -> None:
    from sglang_omni.profiler.event_recorder_types import snapshot_metadata

    kv_row = {
        "batch_id": 67,
        "iteration_id": 67,
        "actual_batch_size": 4,
        "phase": "decode",
        "algorithm": "eagle3",
        "target_kv_capacity_tokens": 1_926_080,
        "target_kv_occupied_tokens": 1_856,
        "target_kv_capacity_bytes": 189_347_659_776,
        "target_kv_occupied_bytes_estimate": 182_452_224,
        "draft_kv_capacity_tokens": 1_926_080,
        "draft_kv_occupied_tokens": 1_856,
        "draft_kv_capacity_bytes": 189_347_659_776,
        "draft_kv_occupied_bytes_estimate": 182_452_224,
        "draft_kv_shares_target_allocator": True,
        "request_pool_occupied_rows": 4,
        "context_length": 500,
        "committed_output_tokens": 32,
    }
    allocator_row = {
        "batch_id": 67,
        "iteration_id": 67,
        "actual_batch_size": 4,
        "phase": "decode",
        "algorithm": "eagle3",
        "allocated_bytes": 270_848_304_640,
        "reserved_bytes": 272_738_811_904,
        "max_allocated_bytes": 270_967_369_728,
        "max_reserved_bytes": 272_738_811_904,
        "inactive_reserved_bytes": 1_890_507_264,
        "peak_allocator_growth_since_m4_start_bytes": 119_425_536,
        "cuda_synchronization": False,
    }
    process_row = {
        "batch_id": 67,
        "iteration_id": 67,
        "pid": 123,
        "gpu_id": 0,
        "nvml_device_id": 0,
        "nvml_process_used_bytes": 274_341_036_032,
        "nvml_device_used_bytes": 275_341_770_752,
        "nvml_device_free_bytes": 13_058_572_288,
        "nvml_device_total_bytes": 288_400_343_040,
        "snapshot": "periodic",
        "sample_interval_batches": 16,
        "cuda_synchronization": False,
    }

    assert "__metadata_truncated__" not in snapshot_metadata(kv_row)
    assert "__metadata_truncated__" not in snapshot_metadata(allocator_row)
    assert "__metadata_truncated__" not in snapshot_metadata(process_row)

