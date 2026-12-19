"""Streaming chunked frame worker.

Fetches bounded chunks via ``adapter.iter_frames(...)`` (never loads the entire video
into memory), checkpoints every chunk into the durable DB, preserves track IDs across
chunk boundaries, flags missing/uncertain frames honestly, and releases chunk memory
before moving on. Duplicate deliveries are idempotent.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Callable

import numpy as np
from sqlalchemy import select

from ..geometry import box_iou, box_from_mask, encode_mask_points
from ..server.contracts import RunState, canonical_digest
from ..server.db import HostedRun, ProposalRecord, RunChunk, SaaSDatabase
from ..server.events import EventLog

ProposeFn = Callable[[np.ndarray, int, dict[str, Any]], list[dict[str, Any]]]


class WorkerLeaseLost(RuntimeError):
    """The broker lease is no longer owned by this worker."""


def process_run_streaming(
    db: SaaSDatabase,
    events: EventLog,
    adapter: Any,
    run_id: str,
    propose_fn: ProposeFn,
    *,
    crash_after_chunk: int | None = None,
    lease_is_valid: Callable[[], bool] | None = None,
) -> RunState:
    """Execute a queued/running hosted run chunk-by-chunk with durable checkpoints."""
    def assert_lease() -> None:
        if lease_is_valid is not None and not lease_is_valid():
            raise WorkerLeaseLost("Worker lost its queue lease; stopping before checkpoint commit")

    assert_lease()
    with db.Session.begin() as s:
        run = s.get(HostedRun, run_id)
        if run is None:
            return RunState.FAILED
        if run.cancel_requested:
            run.status = RunState.CANCELLED.value
            return RunState.CANCELLED
        if run.status in (RunState.COMPLETED.value, RunState.CHUNK_REVIEW.value, RunState.CANCELLED.value):
            return RunState(run.status)
        run.status = RunState.RUNNING.value
        org_id = run.organization_id
        proj_id = run.project_id
        task_id = run.task_id
        frame_start = run.frame_start
        frame_end = run.frame_end
        chunk_frames = max(1, run.chunk_frames)
        trace_id = run.trace_id
        selection = run.selection_json
        classes = list(run.classes_json or [])

    events.append(
        organization_id=org_id,
        run_id=run_id,
        event_type="run_running",
        state=RunState.RUNNING,
        trace_id=trace_id,
        payload={"task_id": task_id, "frame_start": frame_start, "frame_end": frame_end},
    )

    prev_tracks: list[dict[str, Any]] = []
    next_track_num = 1
    total_decisions: Counter[str] = Counter()
    label_names = list(classes)
    if not label_names and hasattr(adapter, "get_label_names"):
        label_names = list(adapter.get_label_names(task_id))
    if not label_names:
        raise ValueError(
            "No CVAT project labels are available for this run; segmentation must not guess labels"
        )

    # Load last completed chunk's checkpoint so restarts preserve track IDs seamlessly.
    with db.Session() as s:
        existing_chunks = list(
            s.scalars(
                select(RunChunk)
                .where(RunChunk.run_id == run_id)
                .order_by(RunChunk.chunk_index.asc())
            ).all()
        )
        done_indices = {c.chunk_index for c in existing_chunks}
        if existing_chunks:
            last_ckpt = existing_chunks[-1].checkpoint_json or {}
            prev_tracks = list(last_ckpt.get("tail_tracks", []))
            next_track_num = int(last_ckpt.get("next_track_num", 1))

    # Stream bounded chunks via adapter.iter_frames (falls back to sliced get_frames if absent).
    if hasattr(adapter, "iter_frames"):
        chunk_iter = adapter.iter_frames(task_id, frame_start, frame_end, chunk_frames)
    else:
        all_frames = adapter.get_frames(task_id)
        chunk_iter = (
            (a, min(frame_end, a + chunk_frames - 1), list(all_frames[a : min(frame_end, a + chunk_frames - 1) + 1]))
            for a in range(frame_start, frame_end + 1, chunk_frames)
        )

    for chunk_index, (c_start, c_end, frames) in enumerate(chunk_iter):
        assert_lease()
        with db.Session() as s:
            if s.get(HostedRun, run_id).cancel_requested:
                with db.Session.begin() as s2:
                    r2 = s2.get(HostedRun, run_id)
                    r2.status = RunState.CANCELLED.value
                events.append(
                    organization_id=org_id,
                    run_id=run_id,
                    event_type="run_cancelled",
                    state=RunState.CANCELLED,
                    trace_id=trace_id,
                    payload={"before_chunk": chunk_index},
                )
                return RunState.CANCELLED

        if chunk_index in done_indices:
            # Already durably checkpointed; skip to avoid duplicate proposals on redelivery/restart.
            continue

        chunk_proposals: list[dict[str, Any]] = []
        chunk_counts: Counter[str] = Counter()
        unresolved_frames: list[int] = []
        ctx_info = {
            "selection": selection,
            "classes": classes or label_names,
            "label_names": label_names,
            "task_id": task_id,
            "job_id": None,
            "frame_start": c_start,
            "frame_end": c_end,
        }

        for offset, image in enumerate(frames):
            assert_lease()
            fi = c_start + offset
            raw_cands = propose_fn(image, fi, ctx_info)
            if not raw_cands:
                unresolved_frames.append(fi)
                continue
            # Link detections across consecutive frames and chunk boundaries by box IoU.
            cur_tracks: list[dict[str, Any]] = []
            for obj_i, cand in enumerate(raw_cands):
                box = [int(v) for v in cand["box"]]
                best_tid = None
                best_iou = 0.0
                for prev in prev_tracks:
                    ov = box_iou(box, prev["box"])
                    if ov >= 0.3 and ov > best_iou:
                        best_iou = ov
                        best_tid = prev["track_id"]
                if best_tid is None:
                    best_tid = f"t{next_track_num:04d}"
                    next_track_num += 1
                decision = str(cand.get("decision", "review"))
                chunk_counts[decision] += 1
                total_decisions[decision] += 1
                if cand.get("mask") is not None:
                    mask = np.asarray(cand["mask"]).astype(bool)
                    if mask.ndim != 2 or not mask.any():
                        unresolved_frames.append(fi)
                        continue
                    if mask.shape != image.shape[:2]:
                        raise ValueError(
                            f"proposer mask shape {mask.shape} does not match frame shape {image.shape[:2]}"
                        )
                    box = list(box_from_mask(mask))
                    geometry = {
                        "type": "mask",
                        "points": encode_mask_points(mask),
                    }
                else:
                    geometry = {
                        "type": "rectangle",
                        "points": [int(v) for v in box],
                    }
                prop = {
                    "frame": fi,
                    "object_key": f"{fi}:{obj_i}",
                    "label": str(cand["label"]),
                    "box": box,
                    "geometry": geometry,
                    "score": float(cand.get("score", 0.0)),
                    "track_id": best_tid,
                    "decision": decision,
                    "model_id": str(cand.get("model_id", "unknown")),
                    "model_version": str(cand.get("model_version", "unknown")),
                    "provenance": str(cand.get("provenance", "deterministic_rules")),
                    "reasons": list(cand.get("reasons", [])),
                }
                chunk_proposals.append(prop)
                if decision != "reject":
                    cur_tracks.append({"track_id": best_tid, "box": box})
            prev_tracks = cur_tracks

        # Release frame chunk memory immediately before database commit.
        del frames
        assert_lease()

        write_shapes = [
            {
                "frame": p["frame"],
                "label": p["label"],
                "type": p["geometry"]["type"],
                "points": p["geometry"]["points"],
                "attributes": {
                    "needs_review": p["decision"] == "review",
                    "confidence": round(float(p["score"]), 3),
                    "source": "cvat-harness",
                    "run_id": run_id,
                    "track_id": p["track_id"] or "",
                },
            }
            for p in sorted(chunk_proposals, key=lambda r: (r["frame"], r["object_key"]))
            if p["decision"] != "reject"
        ]
        payload_digest = canonical_digest(write_shapes)
        summary = {
            "range": [c_start, c_end],
            "frames": c_end - c_start + 1,
            "decisions": dict(chunk_counts),
            "unresolved_frames": unresolved_frames,
            "track_ids": sorted({p["track_id"] for p in chunk_proposals if p["track_id"]}),
        }

        assert_lease()
        with db.Session.begin() as s:
            chunk = RunChunk(
                organization_id=org_id,
                project_id=proj_id,
                run_id=run_id,
                chunk_index=chunk_index,
                frame_start=c_start,
                frame_end=c_end,
                status="pending_review",
                payload_digest=payload_digest,
                summary_json=summary,
                checkpoint_json={"tail_tracks": prev_tracks, "next_track_num": next_track_num},
            )
            s.add(chunk)
            s.flush()
            for p in chunk_proposals:
                s.add(
                    ProposalRecord(
                        organization_id=org_id,
                        project_id=proj_id,
                        run_id=run_id,
                        chunk_id=chunk.id,
                        frame=p["frame"],
                        object_key=p["object_key"],
                        label=p["label"],
                        geometry_json=p["geometry"],
                        score=p["score"],
                        track_id=p["track_id"],
                        review_state=p["decision"],
                        model_id=p["model_id"],
                        model_version=p["model_version"],
                        provenance=p["provenance"],
                        reasons_json=p["reasons"],
                    )
                )
            run = s.get(HostedRun, run_id)
            run.checkpoint_frame = c_end
            run.summary_json = {"decisions": dict(total_decisions)}

        events.append(
            organization_id=org_id,
            run_id=run_id,
            event_type="chunk_preview",
            state=RunState.RUNNING,
            trace_id=trace_id,
            payload={"chunk_index": chunk_index, "summary": summary, "payload_digest": payload_digest},
        )

        if crash_after_chunk is not None and chunk_index == crash_after_chunk:
            raise RuntimeError(f"Simulated worker crash after chunk {chunk_index}")

    assert_lease()
    with db.Session.begin() as s:
        run = s.get(HostedRun, run_id)
        run.status = RunState.CHUNK_REVIEW.value
        run.summary_json = {"decisions": dict(total_decisions)}
    events.append(
        organization_id=org_id,
        run_id=run_id,
        event_type="chunk_review_ready",
        state=RunState.CHUNK_REVIEW,
        trace_id=trace_id,
        payload={"decisions": dict(total_decisions)},
    )
    return RunState.CHUNK_REVIEW
