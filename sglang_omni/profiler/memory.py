# SPDX-License-Identifier: Apache-2.0
"""Synchronization-free memory snapshots for M4 runtime characterization.

The helpers in this module deliberately inspect allocator metadata and tensor
storage descriptors only.  They never read CUDA tensor contents and never call
``torch.cuda.synchronize``.  Capacity, occupancy, allocator accounting, and
NVML process accounting remain separate because they answer different
questions and are not generally additive.
"""

from __future__ import annotations

import os
import argparse
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from sglang_omni.utils.gpu_memory import get_gpu_memory_snapshot

GIB = 1 << 30


def _plain_int(value: object) -> int | None:
    """Return a host scalar without ever materializing a device tensor."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _storage_record(tensor: object) -> tuple[tuple[str, int, int], int] | None:
    if not isinstance(tensor, torch.Tensor) or tensor.device.type == "meta":
        return None
    try:
        storage = tensor.untyped_storage()
        nbytes = int(storage.nbytes())
        key = (str(tensor.device), int(storage.data_ptr()), nbytes)
    except (RuntimeError, TypeError, ValueError):
        return None
    return key, nbytes


@dataclass(frozen=True)
class ModuleStorageSnapshot:
    parameter_bytes: int
    buffer_bytes: int
    total_unique_bytes: int
    parameter_tensor_count: int
    buffer_tensor_count: int
    unique_storage_count: int
    storage_keys: frozenset[tuple[str, int, int]] = field(repr=False)

    def metadata(self) -> dict[str, object]:
        return {
            "parameter_bytes": self.parameter_bytes,
            "buffer_bytes": self.buffer_bytes,
            "total_unique_bytes": self.total_unique_bytes,
            "parameter_tensor_count": self.parameter_tensor_count,
            "buffer_tensor_count": self.buffer_tensor_count,
            "unique_storage_count": self.unique_storage_count,
            "semantics": "unique_storage_capacity",
        }


def module_storage_snapshot(module: object | None) -> ModuleStorageSnapshot:
    """Measure unique backing storages for parameters and persistent buffers."""
    if module is None:
        return ModuleStorageSnapshot(0, 0, 0, 0, 0, 0, frozenset())

    parameter_storages: dict[tuple[str, int, int], int] = {}
    buffer_storages: dict[tuple[str, int, int], int] = {}
    parameter_count = 0
    buffer_count = 0

    parameters = getattr(module, "parameters", None)
    if callable(parameters):
        for tensor in parameters(recurse=True):
            parameter_count += 1
            record = _storage_record(tensor)
            if record is not None:
                parameter_storages.setdefault(*record)

    buffers = getattr(module, "buffers", None)
    if callable(buffers):
        for tensor in buffers(recurse=True):
            buffer_count += 1
            record = _storage_record(tensor)
            if record is not None and record[0] not in parameter_storages:
                buffer_storages.setdefault(*record)

    all_storages = {**parameter_storages, **buffer_storages}
    return ModuleStorageSnapshot(
        parameter_bytes=sum(parameter_storages.values()),
        buffer_bytes=sum(buffer_storages.values()),
        total_unique_bytes=sum(all_storages.values()),
        parameter_tensor_count=parameter_count,
        buffer_tensor_count=buffer_count,
        unique_storage_count=len(all_storages),
        storage_keys=frozenset(all_storages),
    )


def shared_storage_bytes(
    left: ModuleStorageSnapshot, right: ModuleStorageSnapshot
) -> int:
    return sum(key[2] for key in left.storage_keys & right.storage_keys)


def tensor_collection_storage_snapshot(value: object) -> dict[str, int]:
    """Count unique storages in a tensor/container tree, without object crawling."""
    storages: dict[tuple[str, int, int], int] = {}
    tensor_count = 0
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, torch.Tensor):
            tensor_count += 1
            record = _storage_record(current)
            if record is not None:
                storages.setdefault(*record)
        elif isinstance(current, dict):
            stack.extend(current.values())
        elif isinstance(current, (list, tuple)):
            stack.extend(current)
    return {
        "tensor_count": tensor_count,
        "unique_storage_count": len(storages),
        "total_unique_bytes": sum(storages.values()),
    }


def kv_allocator_snapshot(
    allocator: object | None, *, role: str
) -> dict[str, object]:
    """Read KV capacity and occupancy from allocator shape metadata.

    ``occupied_bytes_estimate`` assumes the allocator's reported pool bytes are
    uniform across its logical token capacity.  It is an occupancy estimate,
    not another allocation.  The capacity bytes remain authoritative.
    """
    result: dict[str, object] = {
        "role": role,
        "available": allocator is not None,
    }
    if allocator is None:
        return result

    capacity_tokens = _plain_int(getattr(allocator, "size", None))
    available_tokens: int | None = None
    available_size = getattr(allocator, "available_size", None)
    if callable(available_size):
        try:
            available_tokens = _plain_int(available_size())
        except Exception:
            available_tokens = None

    cache = None
    get_cache = getattr(allocator, "get_kvcache", None)
    if callable(get_cache):
        try:
            cache = get_cache()
        except Exception:
            cache = None
    capacity_bytes = None
    mem_usage_gib = getattr(cache, "mem_usage", None)
    if isinstance(mem_usage_gib, (int, float)) and not isinstance(
        mem_usage_gib, bool
    ):
        capacity_bytes = max(0, int(float(mem_usage_gib) * GIB))

    occupied_tokens = None
    occupied_bytes = None
    if capacity_tokens is not None and available_tokens is not None:
        occupied_tokens = max(0, capacity_tokens - available_tokens)
        if capacity_bytes is not None and capacity_tokens > 0:
            occupied_bytes = int(
                capacity_bytes * occupied_tokens / capacity_tokens
            )

    result.update(
        {
            "allocator_type": type(allocator).__name__,
            "pool_type": type(cache).__name__ if cache is not None else None,
            "capacity_tokens": capacity_tokens,
            "available_tokens": available_tokens,
            "occupied_tokens": occupied_tokens,
            "capacity_bytes": capacity_bytes,
            "occupied_bytes_estimate": occupied_bytes,
            "occupancy_bytes_semantics": "capacity_bytes_scaled_by_token_occupancy",
        }
    )
    return result


def request_pool_snapshot(pool: object | None) -> dict[str, object]:
    result: dict[str, object] = {"available": pool is not None}
    if pool is None:
        return result
    tensor = getattr(pool, "req_to_token", None)
    record = _storage_record(tensor)
    capacity_rows = _plain_int(getattr(pool, "size", None))
    available_rows = None
    available_size = getattr(pool, "available_size", None)
    if callable(available_size):
        try:
            available_rows = _plain_int(available_size())
        except Exception:
            available_rows = None
    result.update(
        {
            "pool_type": type(pool).__name__,
            "capacity_rows": capacity_rows,
            "available_rows": available_rows,
            "occupied_rows": (
                max(0, capacity_rows - available_rows)
                if capacity_rows is not None and available_rows is not None
                else None
            ),
            "mapping_buffer_bytes": record[1] if record is not None else None,
        }
    )
    return result


def torch_allocator_snapshot(device: object) -> dict[str, object]:
    """Read PyTorch allocator counters; these APIs do not synchronize CUDA."""
    module = torch.get_device_module(device)
    return {
        "allocated_bytes": int(module.memory_allocated(device)),
        "reserved_bytes": int(module.memory_reserved(device)),
        "max_allocated_bytes": int(module.max_memory_allocated(device)),
        "max_reserved_bytes": int(module.max_memory_reserved(device)),
        "inactive_reserved_bytes": max(
            0,
            int(module.memory_reserved(device))
            - int(module.memory_allocated(device)),
        ),
    }


def reset_torch_allocator_peaks(device: object) -> None:
    torch.get_device_module(device).reset_peak_memory_stats(device)


def process_memory_snapshot(gpu_id: int) -> dict[str, object]:
    snapshot = get_gpu_memory_snapshot(gpu_id)
    return {
        "pid": os.getpid(),
        "gpu_id": gpu_id,
        "nvml_device_id": snapshot.device_id,
        "nvml_process_used_bytes": snapshot.process_used_bytes,
        "nvml_device_used_bytes": snapshot.device_used_bytes,
        "nvml_device_free_bytes": snapshot.device_free_bytes,
        "nvml_device_total_bytes": snapshot.device_total_bytes,
    }


def graph_memory_snapshot(model_runner: object | None) -> dict[str, object]:
    usage = getattr(model_runner, "graph_memory_usage", None)
    if not isinstance(usage, dict):
        return {"available": False}
    result: dict[str, object] = {
        "available": True,
        "semantics": "free_memory_delta_during_graph_capture",
    }
    total = 0
    for phase, gib in sorted(usage.items()):
        if isinstance(gib, (int, float)) and not isinstance(gib, bool):
            value = int(float(gib) * GIB)
            result[f"{phase}_bytes"] = value
            total += value
    result["total_bytes"] = total
    return result


def find_draft_model_runner(draft_worker: object | None) -> object | None:
    if draft_worker is None:
        return None
    for name in ("draft_model_runner", "draft_runner"):
        value = getattr(draft_worker, name, None)
        if value is not None:
            return value
    nested = getattr(draft_worker, "draft_worker", None)
    return getattr(nested, "model_runner", None)


def find_draft_allocator(draft_worker: object | None) -> object | None:
    runner = find_draft_model_runner(draft_worker)
    allocator = getattr(runner, "token_to_kv_pool_allocator", None)
    if allocator is not None:
        return allocator
    return getattr(draft_worker, "token_to_kv_pool_allocator", None)


def _event_row(event: dict[str, Any]) -> dict[str, Any]:
    metadata = event.get("metadata")
    return {
        "run_id": event.get("run_id"),
        "request_id": event.get("request_id"),
        "pid": event.get("pid"),
        "stage": event.get("stage"),
        "event_name": event.get("event_name"),
        "timestamp_ns": event.get("timestamp_ns"),
        "monotonic_ns": event.get("monotonic_ns"),
        **(metadata if isinstance(metadata, dict) else {}),
    }


def build_memory_report(source: str | Path) -> dict[str, Any]:
    """Aggregate M4 events while preserving every per-request batch row."""
    from sglang_omni.profiler.views import assess_completeness, load_events

    events = load_events(source)
    memory_events = [
        event
        for event in events
        if str(event.get("event_name", "")).startswith("memory_")
    ]
    static_rows = [
        _event_row(event)
        for event in memory_events
        if event.get("event_name")
        not in {
            "memory_batch_snapshot",
            "memory_allocator_snapshot",
            "memory_process_snapshot",
        }
    ]
    batch_rows = [
        _event_row(event)
        for event in memory_events
        if event.get("event_name") == "memory_batch_snapshot"
    ]
    allocator_rows = [
        _event_row(event)
        for event in memory_events
        if event.get("event_name") == "memory_allocator_snapshot"
    ]
    process_rows = [
        _event_row(event)
        for event in memory_events
        if event.get("event_name") == "memory_process_snapshot"
    ]
    batch_engine_rows: list[dict[str, Any]] = []
    seen_batches: set[tuple[object, object, object, object]] = set()
    for row in batch_rows:
        key = (
            row.get("run_id"),
            row.get("pid"),
            row.get("stage"),
            row.get("batch_id"),
        )
        if key in seen_batches:
            continue
        seen_batches.add(key)
        engine_row = dict(row)
        engine_row.pop("request_id", None)
        engine_row.pop("context_length", None)
        engine_row.pop("committed_output_tokens", None)
        batch_engine_rows.append(engine_row)

    component_rows = [
        row
        for row in static_rows
        if row.get("event_name")
        in {
            "memory_static_module",
            "memory_static_submodule",
            "memory_static_storage_overlap",
            "memory_kv_capacity",
            "memory_request_pool_capacity",
            "memory_persistent_buffer",
            "memory_cuda_graph_capture",
            "memory_accounting_summary",
        }
    ]

    census_keys = {
        (row.get("run_id"), row.get("pid"), row.get("stage"))
        for row in static_rows
        if row.get("event_name") == "memory_static_census_complete"
    }
    batch_keys = {
        (row.get("run_id"), row.get("pid"), row.get("stage"))
        for row in batch_rows
    }
    missing_census = [
        {"run_id": run_id, "pid": pid, "stage": stage}
        for run_id, pid, stage in sorted(batch_keys - census_keys, key=str)
    ]
    process_start_keys = {
        (row.get("run_id"), row.get("pid"), row.get("stage"))
        for row in process_rows
        if row.get("event_name") == "memory_process_snapshot"
        and row.get("snapshot") == "m4_start"
    }
    process_stop_keys = {
        (row.get("run_id"), row.get("pid"), row.get("stage"))
        for row in process_rows
        if row.get("event_name") == "memory_process_snapshot"
        and row.get("snapshot") == "m4_stop"
    }
    missing_stop = [
        {"run_id": run_id, "pid": pid, "stage": stage}
        for run_id, pid, stage in sorted(
            process_start_keys - process_stop_keys, key=str
        )
    ]

    def maximum(column: str, rows: list[dict[str, Any]]) -> int | None:
        values = [row.get(column) for row in rows]
        integers = [value for value in values if isinstance(value, int)]
        return max(integers) if integers else None

    all_rows = [*static_rows, *batch_rows, *allocator_rows, *process_rows]

    return {
        "semantics": {
            "module_bytes": "unique backing-storage capacity, not allocator charge",
            "submodule_bytes": (
                "nested component storage already included in its parent module"
            ),
            "kv_capacity_bytes": "preallocated KV pool capacity",
            "kv_occupied_bytes_estimate": (
                "capacity bytes scaled by logical token occupancy"
            ),
            "allocated_reserved_peak": "PyTorch process allocator counters",
            "nvml_process_used_bytes": "whole CUDA process accounting",
            "nvml_device_used_bytes": (
                "whole-device accounting, including colocated and external processes"
            ),
            "cuda_graph_bytes": "free-memory delta observed during graph capture",
            "timing": "host snapshots with no CUDA synchronization",
            "additivity": (
                "rows from different accounting domains must not be blindly summed"
            ),
        },
        "event_storage_completeness": assess_completeness(source),
        "memory_event_count": len(memory_events),
        "static_rows": static_rows,
        "batch_rows": batch_rows,
        "batch_engine_rows": batch_engine_rows,
        "allocator_rows": allocator_rows,
        "process_rows": process_rows,
        "component_rows": component_rows,
        "summary": {
            "static_census_count": len(census_keys),
            "batch_request_snapshot_count": len(batch_rows),
            "missing_static_census": missing_census,
            "missing_final_process_snapshot": missing_stop,
            "peak_pytorch_allocated_bytes": maximum(
                "max_allocated_bytes", all_rows
            ),
            "peak_pytorch_reserved_bytes": maximum(
                "max_reserved_bytes", all_rows
            ),
            "peak_target_kv_occupied_tokens": maximum(
                "target_kv_occupied_tokens", batch_rows
            ),
            "peak_draft_kv_occupied_tokens": maximum(
                "draft_kv_occupied_tokens", batch_rows
            ),
            "peak_nvml_process_used_bytes": maximum(
                "nvml_process_used_bytes", all_rows
            ),
            "peak_nvml_device_used_bytes": maximum(
                "nvml_device_used_bytes", all_rows
            ),
            "peak_allocator_growth_since_m4_start_bytes": maximum(
                "peak_allocator_growth_since_m4_start_bytes", all_rows
            ),
        },
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = sorted({column for row in rows for column in row})
    with path.open("x", newline="", encoding="utf-8") as file_handle:
        if not columns:
            file_handle.write("")
            return
        writer = csv.DictWriter(file_handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate SGLang-Omni M4 memory profiling events"
    )
    parser.add_argument("source", help="Profiler event directory or JSONL file")
    parser.add_argument("--out-dir", required=True, help="Fresh report directory")
    args = parser.parse_args(argv)

    output_dir = Path(args.out_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=False)
    report = build_memory_report(args.source)
    (output_dir / "memory_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    _write_csv(output_dir / "memory_static.csv", report["static_rows"])
    _write_csv(output_dir / "memory_timeseries.csv", report["batch_rows"])
    _write_csv(
        output_dir / "memory_batch_timeseries.csv", report["batch_engine_rows"]
    )
    _write_csv(
        output_dir / "memory_allocator_timeseries.csv", report["allocator_rows"]
    )
    _write_csv(
        output_dir / "memory_process_timeseries.csv", report["process_rows"]
    )
    _write_csv(
        output_dir / "memory_component_summary.csv", report["component_rows"]
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

