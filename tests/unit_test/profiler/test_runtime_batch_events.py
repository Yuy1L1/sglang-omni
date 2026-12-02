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
