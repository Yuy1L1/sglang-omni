# SPDX-License-Identifier: Apache-2.0
"""Request-level event recorder API and deferred event buffer."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable, Mapping

from sglang_omni.profiler.event_recorder_types import (
    DEFAULT_FINALIZATION_TIMEOUT_SECONDS,
    MAX_EVENT_TEXT_LENGTH,
    PendingRequestEvent,
    ProducerBuffer,
    RequestEvent,
    RequestEventFinalization,
    RequestEventSnapshot,
    active_stage_context,
    get_active_stage,
    json_default,
    read_host_boot_id,
    reset_active_stage,
    set_active_stage,
    snapshot_metadata,
    snapshot_metadata_value,
    thread_active_stage,
)
from sglang_omni.profiler.event_recorder_writer import RequestEventRecorder

__all__ = [
    "DEFAULT_FINALIZATION_TIMEOUT_SECONDS",
    "PendingRequestEvent",
    "RequestEvent",
    "RequestEventBuffer",
    "RequestEventFinalization",
    "RequestEventRecorder",
    "RequestEventSnapshot",
    "active_stage_context",
    "emit",
    "emit_model_path",
    "emit_model_path_end",
    "emit_model_path_start",
    "get_active_stage",
    "get_recorder",
    "json_default",
    "read_host_boot_id",
    "reset_active_stage",
    "set_active_stage",
    "snapshot_metadata",
    "snapshot_metadata_value",
    "thread_active_stage",
]


class RequestEventBuffer(threading.local):
    """Defer bounded event records until serving locks are released."""

    def __init__(self) -> None:
        self.producer_buffer: ProducerBuffer | None = None
        self.pending_events: list[PendingRequestEvent] = []

    def capture(
        self,
        event_name: str,
        snapshots: Iterable[RequestEventSnapshot],
        metadata: dict[str, object],
    ) -> None:
        """Snapshot one cohort once into the current producer's buffer."""
        recorder = get_recorder()
        try:
            producer_buffer = recorder.begin_buffer_operation()
        except Exception:
            return
        else:
            pass
        if producer_buffer is None:
            return
        else:
            pass
        run_state = producer_buffer.run_state
        timestamp_ns = time.time_ns()
        monotonic_ns = time.monotonic_ns()
        worker_name = threading.current_thread().name
        try:
            if self.producer_buffer is not producer_buffer:
                producer_buffer.deferred_event_buffers.append(self.pending_events)
                self.producer_buffer = producer_buffer
            else:
                pass
            for snapshot in snapshots:
                if (
                    len(producer_buffer.events) + producer_buffer.pending_event_count
                    >= producer_buffer.capacity
                ):
                    producer_buffer.dropped_events += 1
                    producer_buffer.incomplete_reasons.add("producer_buffer_overflow")
                    continue
                else:
                    pass
                if (
                    len(snapshot.request_id) > MAX_EVENT_TEXT_LENGTH
                    or len(event_name) > MAX_EVENT_TEXT_LENGTH
                ):
                    producer_buffer.dropped_events += 1
                    producer_buffer.incomplete_reasons.add("event_payload_too_large")
                    continue
                else:
                    pass
                try:
                    captured_metadata = snapshot_metadata(
                        {
                            **metadata,
                            **snapshot.metadata,
                            "worker": worker_name,
                        }
                    )
                except Exception:
                    producer_buffer.metadata_snapshot_failures += 1
                    producer_buffer.dropped_events += 1
                    producer_buffer.incomplete_reasons.add("metadata_snapshot_failure")
                    continue
                else:
                    pass
                if "__metadata_truncated__" in captured_metadata:
                    producer_buffer.metadata_truncations += 1
                    producer_buffer.incomplete_reasons.add("metadata_truncated")
                else:
                    pass
                self.pending_events.append(
                    PendingRequestEvent(
                        request_id=snapshot.request_id,
                        event_name=event_name,
                        metadata=captured_metadata,
                        timestamp_ns=timestamp_ns,
                        monotonic_ns=monotonic_ns,
                    )
                )
                producer_buffer.pending_event_count += 1
        except Exception:
            producer_buffer.dropped_events += 1
            producer_buffer.incomplete_reasons.add("deferred_buffer_capture_failure")
        finally:
            producer_buffer.in_flight -= 1

    def flush(self, *, stage: str | None) -> None:
        """Move captured events to the main producer buffer outside serving locks."""
        producer_buffer = self.producer_buffer
        pending_events = self.pending_events
        if producer_buffer is None or not pending_events:
            return
        else:
            pass
        run_state = producer_buffer.run_state
        producer_buffer.in_flight += 1
        if get_recorder().active_state is not run_state:
            producer_buffer.in_flight -= 1
            return
        else:
            pass

        resolved_stage = stage or get_active_stage() or run_state.stage or "unknown"
        pending_event_count = len(pending_events)
        try:
            for pending_event in pending_events:
                try:
                    if not RequestEventRecorder.event_text_is_bounded(
                        pending_event.request_id,
                        resolved_stage,
                        pending_event.event_name,
                        run_state.run_id,
                    ):
                        producer_buffer.dropped_events += 1
                        producer_buffer.incomplete_reasons.add(
                            "event_payload_too_large"
                        )
                    else:
                        request_event = RequestEvent(
                            request_id=pending_event.request_id,
                            stage=resolved_stage,
                            event_name=pending_event.event_name,
                            timestamp_ns=pending_event.timestamp_ns,
                            monotonic_ns=pending_event.monotonic_ns,
                            clock="CLOCK_MONOTONIC",
                            host_boot_id=read_host_boot_id(),
                            run_id=run_state.run_id,
                            pid=get_recorder().pid,
                            metadata=pending_event.metadata,
                        )
                        producer_buffer.events.append(request_event)
                        producer_buffer.accepted_events += 1
                except Exception:
                    producer_buffer.dropped_events += 1
                    producer_buffer.incomplete_reasons.add(
                        "deferred_buffer_flush_failure"
                    )
        finally:
            producer_buffer.pending_event_count -= pending_event_count
            pending_events.clear()
            producer_buffer.in_flight -= 1


RECORDER = RequestEventRecorder()


def get_recorder() -> RequestEventRecorder:
    """Return the process-local recorder singleton."""
    return RECORDER


def emit(
    *,
    request_id: str,
    stage: str | None,
    event_name: str,
    metadata: Mapping[str, object] | None = None,
    timestamp_ns: int | None = None,
    monotonic_ns: int | None = None,
) -> None:
    """Module-level shortcut for the process recorder."""
    RECORDER.emit(
        request_id=request_id,
        stage=stage,
        event_name=event_name,
        metadata=metadata,
        timestamp_ns=timestamp_ns,
        monotonic_ns=monotonic_ns,
    )


def emit_model_path(event_name: str, request_id: str, **extra: str) -> None:
    if not RECORDER.is_active():
        return
    else:
        pass
    emit(
        request_id=request_id,
        stage=None,
        event_name=event_name,
        metadata=extra,
    )


def emit_model_path_start(request_id: str) -> None:
    emit_model_path("model_path_start", request_id)


def emit_model_path_end(request_id: str, *, status: str) -> None:
    emit_model_path("model_path_end", request_id, status=status)
