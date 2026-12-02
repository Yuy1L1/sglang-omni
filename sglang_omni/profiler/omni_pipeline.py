# SPDX-License-Identifier: Apache-2.0
"""Aggregate request-correlated full-Omni (RQ5) profiler events.

All durations in this report use the same-node monotonic host clock.  They are
request/stage wall intervals, not synchronized GPU execution time; M3/Nsight
is the source of GPU intervals.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Iterable

from sglang_omni.profiler.views import assess_completeness, iter_events


def timestamp_ns(event: dict[str, object]) -> int:
    value = event.get("monotonic_ns")
    if isinstance(value, int):
        return value
    return int(event["timestamp_ns"])


def metadata(event: dict[str, object]) -> dict[str, object]:
    value = event.get("metadata")
    return value if isinstance(value, dict) else {}


def percentile(values: Iterable[float], fraction: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        if not keys:
            handle.write("")
            return
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize_values(values: list[float]) -> dict[str, object]:
    return {
        "count": len(values),
        "mean": sum(values) / len(values) if values else None,
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "max": max(values) if values else None,
    }


def build_report(source: Path) -> tuple[dict[str, object], dict[str, list[dict[str, object]]]]:
    events = [event for raw in iter_events(source) if isinstance(raw, dict) for event in [raw]]
    events.sort(key=timestamp_ns)
    by_request: dict[str, list[dict[str, object]]] = defaultdict(list)
    for event in events:
        request_id = event.get("request_id")
        if isinstance(request_id, str):
            by_request[request_id].append(event)

    transfers: list[dict[str, object]] = []
    pending_sends: dict[tuple[str, str, str, object], deque[dict[str, object]]] = defaultdict(deque)
    queue_rows: list[dict[str, object]] = []
    starvation_rows: list[dict[str, object]] = []
    starvation_starts: dict[str, dict[str, object]] = {}
    code2wav_rows: list[dict[str, object]] = []
    code2wav_starts: dict[tuple[str, object], deque[dict[str, object]]] = defaultdict(deque)
    request_rows: list[dict[str, object]] = []
    overlap_rows: list[dict[str, object]] = []

    for event in events:
        name = event.get("event_name")
        rid = event.get("request_id")
        stage = event.get("stage")
        md = metadata(event)
        ts = timestamp_ns(event)
        if not isinstance(rid, str):
            continue
        if name == "stage_stream_chunk_sent":
            key = (rid, str(stage), str(md.get("to_stage")), md.get("chunk_id"))
            pending_sends[key].append(event)
        elif name == "stage_stream_chunk_received":
            key = (rid, str(md.get("from_stage")), str(stage), md.get("chunk_id"))
            candidates = pending_sends.get(key)
            if candidates:
                sent = candidates.popleft()
                sent_md = metadata(sent)
                duration_ns = ts - timestamp_ns(sent)
                payload_bytes = sent_md.get("payload_bytes", md.get("payload_bytes"))
                transfers.append(
                    {
                        "request_id": rid,
                        "from_stage": key[1],
                        "to_stage": key[2],
                        "chunk_id": key[3],
                        "send_monotonic_ns": timestamp_ns(sent),
                        "receive_monotonic_ns": ts,
                        "hop_wall_ms": duration_ns / 1e6,
                        "payload_bytes": payload_bytes,
                        "payload_numel": sent_md.get("payload_numel"),
                        "payload_shape": json.dumps(sent_md.get("payload_shape")),
                        "transport": sent_md.get("transport"),
                        "token_id": sent_md.get("token_id"),
                        "wall_bandwidth_gib_s": (
                            float(payload_bytes) / duration_ns * 1e9 / (1024**3)
                            if isinstance(payload_bytes, int) and duration_ns > 0
                            else None
                        ),
                        "timing_semantics": "send_to_receive_host_wall_interval",
                    }
                )
        elif name in (
            "scheduler_stream_chunk_enqueued",
            "talker_decode_row_selected",
            "talker_decode_input_consumed",
        ):
            queue_rows.append(
                {
                    "request_id": rid,
                    "stage": stage,
                    "event_name": name,
                    "monotonic_ns": ts,
                    **md,
                }
            )
        elif name == "talker_thinker_starvation_start":
            starvation_starts[rid] = event
        elif name == "talker_thinker_starvation_end":
            start = starvation_starts.pop(rid, None)
            if start is not None:
                starvation_rows.append(
                    {
                        "request_id": rid,
                        "start_monotonic_ns": timestamp_ns(start),
                        "end_monotonic_ns": ts,
                        "duration_ms": (ts - timestamp_ns(start)) / 1e6,
                        **metadata(start),
                    }
                )
        elif name == "code2wav_decode_start":
            key = (rid, md.get("start_frame"))
            code2wav_starts[key].append(event)
        elif name == "code2wav_decode_end":
            key = (rid, md.get("start_frame"))
            starts = code2wav_starts.get(key)
            start = starts.popleft() if starts else None
            start_ts = timestamp_ns(start) if start is not None else None
            row_md = metadata(start) if start is not None else {}
            row_md = {**row_md, **md}
            samples = row_md.get("audio_samples")
            sample_rate = row_md.get("sample_rate")
            code2wav_rows.append(
                {
                    "request_id": rid,
                    "start_monotonic_ns": start_ts,
                    "end_monotonic_ns": ts,
                    "host_wall_ms": (ts - start_ts) / 1e6 if start_ts is not None else None,
                    "audio_samples": samples,
                    "sample_rate": sample_rate,
                    "audio_seconds": (
                        float(samples) / float(sample_rate)
                        if isinstance(samples, int)
                        and isinstance(sample_rate, int)
                        and sample_rate > 0
                        else None
                    ),
                    "timing_semantics": "host_wall_interval_including_enqueued_device_work_and_copy_waits",
                    **row_md,
                }
            )

    for rid, request_events in sorted(by_request.items()):
        starts = [event for event in request_events if event.get("event_name") == "request_admission"]
        terminals = [event for event in request_events if event.get("event_name") == "terminal_response"]
        first_audio = [event for event in request_events if event.get("event_name") == "code2wav_first_audio"]
        text_sends = [
            event
            for event in request_events
            if event.get("event_name") == "stage_stream_chunk_sent"
            and metadata(event).get("to_stage") == "talker_ar"
        ]
        speech_sends = [
            event
            for event in request_events
            if event.get("event_name") == "stage_stream_chunk_sent"
            and metadata(event).get("to_stage") == "code2wav"
        ]
        audio_windows = [row for row in code2wav_rows if row["request_id"] == rid]
        admission_ns = timestamp_ns(starts[0]) if starts else None
        terminal_ns = timestamp_ns(terminals[-1]) if terminals else None
        first_audio_ns = timestamp_ns(first_audio[0]) if first_audio else None
        audio_seconds = sum(
            float(row["audio_seconds"])
            for row in audio_windows
            if row.get("audio_seconds") is not None
        )
        wall_s = (
            (terminal_ns - admission_ns) / 1e9
            if admission_ns is not None and terminal_ns is not None
            else None
        )
        text_span_s = (
            (timestamp_ns(text_sends[-1]) - timestamp_ns(text_sends[0])) / 1e9
            if len(text_sends) > 1
            else None
        )
        request_rows.append(
            {
                "request_id": rid,
                "admission_monotonic_ns": admission_ns,
                "terminal_monotonic_ns": terminal_ns,
                "request_wall_s": wall_s,
                "first_audio_monotonic_ns": first_audio_ns,
                "internal_ttfa_s": (
                    (first_audio_ns - admission_ns) / 1e9
                    if first_audio_ns is not None and admission_ns is not None
                    else None
                ),
                "thinker_to_talker_chunks": len(text_sends),
                "thinker_output_chunks_per_s": (
                    (len(text_sends) - 1) / text_span_s
                    if text_span_s is not None and text_span_s > 0
                    else None
                ),
                "talker_to_code2wav_chunks": len(speech_sends),
                "audio_samples": sum(
                    int(row["audio_samples"])
                    for row in audio_windows
                    if isinstance(row.get("audio_samples"), int)
                ),
                "audio_seconds": audio_seconds or None,
                "real_time_factor": (
                    wall_s / audio_seconds
                    if wall_s is not None and audio_seconds > 0
                    else None
                ),
            }
        )

        stage_intervals: dict[str, tuple[int, int]] = {}
        stage_starts: dict[str, deque[int]] = defaultdict(deque)
        for event in request_events:
            event_stage = str(event.get("stage"))
            if event.get("event_name") == "stage_input_received":
                stage_starts[event_stage].append(timestamp_ns(event))
            elif event.get("event_name") == "stage_complete" and stage_starts[event_stage]:
                start_ns = stage_starts[event_stage].popleft()
                stage_intervals[event_stage] = (start_ns, timestamp_ns(event))
        names = sorted(stage_intervals)
        for index, left in enumerate(names):
            for right in names[index + 1 :]:
                overlap_ns = max(
                    0,
                    min(stage_intervals[left][1], stage_intervals[right][1])
                    - max(stage_intervals[left][0], stage_intervals[right][0]),
                )
                if overlap_ns:
                    overlap_rows.append(
                        {
                            "request_id": rid,
                            "stage_a": left,
                            "stage_b": right,
                            "overlap_ms": overlap_ns / 1e6,
                        }
                    )

    incomplete_starvation = sorted(starvation_starts)
    transfer_ms = [float(row["hop_wall_ms"]) for row in transfers]
    starvation_ms = [float(row["duration_ms"]) for row in starvation_rows]
    ttfa_s = [float(row["internal_ttfa_s"]) for row in request_rows if row.get("internal_ttfa_s") is not None]
    rtfs = [float(row["real_time_factor"]) for row in request_rows if row.get("real_time_factor") is not None]
    report: dict[str, object] = {
        "semantics": {
            "clock": "CLOCK_MONOTONIC on one host",
            "request_and_stage_intervals": "host wall time",
            "hop_latency": "send-event to receive-event wall time, not pure transport time",
            "code_predictor_host": "enqueue/wall scope only; use M3 for GPU execution",
            "gpu_execution": "not present in this report; use the Nsight report",
            "rtf": "request admission-to-terminal wall time divided by emitted audio seconds",
        },
        "completeness": assess_completeness(source),
        "request_count": len(request_rows),
        "transfer_hop_wall_ms": summarize_values(transfer_ms),
        "talker_starvation_ms": summarize_values(starvation_ms),
        "internal_ttfa_s": summarize_values(ttfa_s),
        "real_time_factor": summarize_values(rtfs),
        "unclosed_talker_starvation_request_ids": incomplete_starvation,
        "counts": {
            "chunk_transfers": len(transfers),
            "talker_queue_events": len(queue_rows),
            "talker_starvation_intervals": len(starvation_rows),
            "code2wav_windows": len(code2wav_rows),
            "stage_overlap_intervals": len(overlap_rows),
        },
    }
    tables = {
        "chunk_transfers": transfers,
        "talker_queue": queue_rows,
        "talker_starvation": starvation_rows,
        "code2wav_windows": code2wav_rows,
        "per_request_omni": request_rows,
        "stage_overlap": overlap_rows,
    }
    return report, tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate full-Omni M1/M2/M3 events")
    parser.add_argument("source", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error(f"output directory must be empty: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report, tables = build_report(args.source)
    (args.out_dir / "omni_pipeline_summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for name, rows in tables.items():
        write_csv(args.out_dir / f"{name}.csv", rows)


if __name__ == "__main__":
    main()
