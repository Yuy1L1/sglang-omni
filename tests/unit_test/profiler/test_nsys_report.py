# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sqlite3
from pathlib import Path

from sglang_omni.profiler.nsys import analyze


def create_database(path: Path, statements: list[str]) -> None:
    connection = sqlite3.connect(path)
    try:
        for statement in statements:
            connection.execute(statement)
        connection.commit()
    finally:
        connection.close()


def test_nsys_report_does_not_mistake_host_trace_for_gpu_execution(
    tmp_path: Path,
) -> None:
    database = tmp_path / "host.sqlite"
    create_database(
        database,
        [
            "CREATE TABLE OSRT_API (start INTEGER, end INTEGER)",
            "INSERT INTO OSRT_API VALUES (1, 2)",
            "CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, textId INTEGER)",
            "INSERT INTO NVTX_EVENTS VALUES (2, 5, 7)",
        ],
    )

    report, tables = analyze(database)

    assert report["capture_level"] == "host_only"
    assert report["gpu_activity_complete"] is False
    assert report["missing_gpu_activity"] == [
        "kernel_activity_table",
        "cuda_runtime_activity_table",
    ]
    assert report["counts"]["nvtx_events"] == 1
    assert tables["cuda_kernels"] == []


def test_nsys_report_computes_gpu_busy_union_from_cupti_intervals(
    tmp_path: Path,
) -> None:
    database = tmp_path / "gpu.sqlite"
    create_database(
        database,
        [
            "CREATE TABLE StringIds (id INTEGER, value TEXT)",
            "INSERT INTO StringIds VALUES (1, 'kernel_a')",
            "INSERT INTO StringIds VALUES (2, 'cudaLaunchKernel')",
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL "
            "(start INTEGER, end INTEGER, deviceId INTEGER, streamId INTEGER, "
            "demangledName INTEGER)",
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (10, 30, 0, 4, 1)",
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (20, 40, 0, 5, 1)",
            "CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME "
            "(start INTEGER, end INTEGER, nameId INTEGER, correlationId INTEGER)",
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (5, 9, 2, 11)",
            "CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY "
            "(start INTEGER, end INTEGER, deviceId INTEGER, bytes INTEGER, "
            "copyKind INTEGER)",
            "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (50, 60, 0, 4096, 1)",
        ],
    )

    report, tables = analyze(database)

    assert report["capture_level"] == "gpu_execution"
    assert report["gpu_activity_complete"] is True
    assert report["counts"]["kernels"] == 2
    assert report["counts"]["cuda_runtime_calls"] == 1
    assert report["counts"]["memcpys"] == 1
    # Kernel union is [10, 40], memcpy is [50, 60]: 40 busy over a 50 ns span.
    assert report["gpu_summary"][0]["gpu_activity_busy_ns"] == 40
    assert report["gpu_summary"][0]["gpu_activity_busy_ratio"] == 0.8
    assert tables["cuda_launch_sync"][0]["name"] == "cudaLaunchKernel"
    assert tables["cuda_memcpy"][0]["bytes"] == 4096
