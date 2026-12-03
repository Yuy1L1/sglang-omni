# SPDX-License-Identifier: Apache-2.0
"""Request correlation and batch metadata for runtime profiling events."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.profiler.event_recorder import get_recorder
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from tests.unit_test.profiler.event_recorder_test_utils import read_events, read_status


@pytest.fixture(autouse=True)
def reset_recorder() -> Iterator[None]:
    recorder = get_recorder()
    if recorder.is_active():
        recorder.stop(wait=True)
    else:
        pass
    recorder.wait_for_finalizations(timeout_seconds=5)
    yield
    if recorder.is_active():
        recorder.stop(wait=True)
    else:
        pass
    recorder.wait_for_finalizations(timeout_seconds=5)


def make_request(
    request_id: str, input_tokens: int, output_tokens: int
) -> SimpleNamespace:
    req = SimpleNamespace(
        origin_input_ids=list(range(input_tokens)),
        output_ids=list(range(output_tokens)),
        prefix_len=input_tokens // 2,
        seqlen=input_tokens + output_tokens,
    )
    return SimpleNamespace(request_id=request_id, data=SimpleNamespace(req=req))


def test_model_forward_events_preserve_request_and_batch_metadata(
    tmp_path: Path,
) -> None:
    recorder = get_recorder()
    path = recorder.start("runtime-batch", str(tmp_path), "thinker")
    schedule_batch = SimpleNamespace(
        spec_algorithm=SimpleNamespace(name="EAGLE3"),
        forward_iter=17,
    )
    requests = [make_request("r1", 8, 2), make_request("r2", 12, 3)]

    ModelRunner.emit_model_forward_event(
        object(),
        "model_forward_host_start",
        schedule_batch,
        requests,
        is_prefill=False,
    )
    ModelRunner.emit_model_forward_event(
        object(),
        "model_forward_host_end",
        schedule_batch,
        requests,
        is_prefill=False,
        status="success",
        can_run_cuda_graph=True,
    )
    recorder.stop(wait=True)

    events = read_events(path)
    assert len(events) == 4
    assert {event["request_id"] for event in events} == {"r1", "r2"}
    assert all(event["monotonic_ns"] is not None for event in events)
    assert all(event["metadata"]["batch_id"] == 17 for event in events)
    assert all(event["metadata"]["actual_batch_size"] == 2 for event in events)
    assert all(event["metadata"]["phase"] == "decode" for event in events)
    assert all(event["metadata"]["algorithm"] == "eagle3" for event in events)
    assert {
        event["request_id"]: event["metadata"]["cached_prompt_tokens"]
        for event in events
        if event["event_name"] == "model_forward_host_start"
    } == {"r1": 4, "r2": 6}
    assert {
        event["request_id"]: event["metadata"]["context_length"]
        for event in events
        if event["event_name"] == "model_forward_host_start"
    } == {"r1": 10, "r2": 15}
    assert read_status(path)["complete"] is True


class FakeForwardMode:
    def is_extend(self) -> bool:
        return False

    def is_decode(self) -> bool:
        return True


def test_m2_core_spans_are_request_correlated(tmp_path: Path) -> None:
    from sglang.srt.speculative.profiling import (
        speculative_profile_span,
        speculative_profiling_enabled,
    )

    recorder = get_recorder()
    path = recorder.start(
        "runtime-m2",
        str(tmp_path),
        "thinker",
        profile_mode="M2",
    )
    batch = SimpleNamespace(
        reqs=[
            SimpleNamespace(rid="r1", seqlen=10),
            SimpleNamespace(rid="r2", seqlen=20),
        ],
        spec_algorithm=SimpleNamespace(name="DFLASH"),
        forward_mode=FakeForwardMode(),
        forward_iter=9,
    )

    with speculative_profile_span(
        batch,
        "draft_model_forward",
        metadata={"cuda_graph_replay": True},
    ):
        pass
    recorder.stop(wait=True)
    assert speculative_profiling_enabled() is False

    events = read_events(path)
    assert len(events) == 4
    assert {event["request_id"] for event in events} == {"r1", "r2"}
    assert {event["event_name"] for event in events} == {
        "spec_draft_model_forward_start",
        "spec_draft_model_forward_end",
    }
    assert all(event["metadata"]["batch_id"] == 9 for event in events)
    assert all(event["metadata"]["actual_batch_size"] == 2 for event in events)
    assert all(event["metadata"]["algorithm"] == "dflash" for event in events)
    assert all(event["monotonic_ns"] is not None for event in events)


def test_m2_acceptance_result_uses_existing_cpu_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = get_recorder()
    recorder.start(
        "acceptance-m2",
        str(tmp_path),
        "thinker",
        profile_mode="M2",
    )
    emitted: list[dict[str, object]] = []

    def capture_event(**event: object) -> None:
        emitted.append(event)

    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler._emit_event", capture_event
    )
    batch = SimpleNamespace(
        reqs=[
            SimpleNamespace(rid="r1", seqlen=101),
            SimpleNamespace(rid="r2", seqlen=202),
        ],
        spec_algorithm=SimpleNamespace(name="EAGLE3"),
        forward_iter=12,
    )
    result = SimpleNamespace(
        accept_lens=torch.tensor([4, 2], dtype=torch.int32),
        num_correct_drafts_per_req_cpu=[3, 1],
        speculative_num_draft_tokens=4,
        num_non_draft_tokens_per_req=1,
        block_accept_lens=None,
        can_run_cuda_graph=True,
    )

    OmniScheduler.emit_speculative_iteration_result(object(), batch, result)
    recorder.stop(wait=True)

    assert len(emitted) == 2
    first_metadata = emitted[0]["metadata"]
    assert isinstance(first_metadata, dict)
    assert first_metadata["proposed_draft_tokens"] == 3
    assert first_metadata["accepted_draft_tokens"] == 3
    assert first_metadata["committed_output_tokens"] == 4
    assert first_metadata["acceptance_rate"] == 1.0
    assert first_metadata["accepted_count_excludes_bonus"] is True


def test_m4_scheduler_emits_static_census_and_request_correlated_batch_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = get_recorder()
    recorder.start(
        "runtime-m4",
        str(tmp_path),
        "thinker",
        profile_mode="M4",
    )
    emitted: list[dict[str, object]] = []
    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler._emit_event",
        lambda **event: emitted.append(event),
    )
    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler.reset_torch_allocator_peaks",
        lambda device: None,
    )
    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler.torch_allocator_snapshot",
        lambda device: {
            "allocated_bytes": 100,
            "reserved_bytes": 120,
            "max_allocated_bytes": 110,
            "max_reserved_bytes": 120,
        },
    )
    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler.process_memory_snapshot",
        lambda gpu_id: {"gpu_id": gpu_id, "nvml_process_used_bytes": 1000},
    )

    target_model = torch.nn.Module()
    target_model.main = torch.nn.Linear(2, 3)
    target_model.code_predictor = torch.nn.Linear(3, 4)
    target_runner = SimpleNamespace(model=target_model, graph_memory_usage={})
    allocator = SimpleNamespace(
        size=100,
        available_size=lambda: 75,
        get_kvcache=lambda: SimpleNamespace(mem_usage=1.0),
    )
    req_pool = SimpleNamespace(
        size=8,
        available_size=lambda: 6,
        req_to_token=torch.zeros((9, 16), dtype=torch.int32),
    )
    scheduler = SimpleNamespace(
        _m4_run_id=None,
        _m4_batch_count=0,
        device=torch.device("cpu"),
        gpu_id=0,
        tp_worker=SimpleNamespace(model_runner=target_runner),
        draft_worker=None,
        token_to_kv_pool_allocator=allocator,
        req_to_token_pool=req_pool,
    )
    scheduler.prepare_m4_memory_profile = lambda: (
        OmniScheduler.prepare_m4_memory_profile(scheduler)
    )

    OmniScheduler.prepare_m4_memory_profile(scheduler)
    batch = SimpleNamespace(
        forward_iter=4,
        forward_mode=FakeForwardMode(),
        spec_algorithm=SimpleNamespace(name="NONE"),
        reqs=[SimpleNamespace(rid="r1", seqlen=20, output_ids=[1, 2])],
    )
    OmniScheduler.emit_m4_batch_memory_snapshot(scheduler, batch)
    OmniScheduler.emit_m4_memory_profile_end(scheduler)
    recorder.stop(wait=True)

    names = [event["event_name"] for event in emitted]
    assert "memory_static_census_complete" in names
    code_predictor = next(
        event
        for event in emitted
        if event["event_name"] == "memory_static_submodule"
    )
    assert code_predictor["metadata"]["component"] == "code_predictor"
    assert code_predictor["metadata"]["included_in_parent"] is True
    batch_event = next(
        event for event in emitted if event["event_name"] == "memory_batch_snapshot"
    )
    assert batch_event["request_id"] == "r1"
    assert batch_event["metadata"]["actual_batch_size"] == 1
    assert batch_event["metadata"]["target_kv_occupied_tokens"] == 25
    allocator_event = next(
        event
        for event in emitted
        if event["event_name"] == "memory_allocator_snapshot"
    )
    assert allocator_event["request_id"] == "__memory_engine__"
    assert allocator_event["metadata"]["actual_batch_size"] == 1
    stop_event = next(
        event
        for event in emitted
        if event["event_name"] == "memory_process_snapshot"
        and event["metadata"].get("snapshot") == "m4_stop"
    )
    assert stop_event["metadata"]["batch_snapshot_count"] == 1
    assert stop_event["metadata"][
        "peak_allocator_growth_since_m4_start_bytes"
    ] == 10
