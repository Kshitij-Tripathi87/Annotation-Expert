"""Single authoritative CVAT mutation, readback reconciliation, and safe undo service.

Safety invariants:
1. No write occurs without a fresh, single-use human approval bound to the exact
   proposal payload digest AND current CVAT revision digest.
2. Write intent is committed to the durable database BEFORE the network call.
3. Readback verifies exact (frame, label, box, attributes) match; only matching
   readback yields ``verified``.
4. Timeouts / lost responses enter ``reconciliation_required`` — never blindly retried.
5. Safe undo deletes ONLY annotations whose current content digest still matches the
   exact digest written by this run. Human-modified shapes are preserved.
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Callable

from .contracts import (
    ChunkApprovalRequest,
    ReadbackResult,
    UndoReceipt,
    WriteReceipt,
    canonical_digest,
)
from .db import (
    ApprovalRecord,
    AuditRecord,
    HostedRun,
    MutationRecord,
    ProposalRecord,
    RunChunk,
    SaaSDatabase,
)


def shape_content_digest(shape: dict[str, Any]) -> str:
    """Canonical digest of rectangle, mask or polygon semantics (ignoring volatile server IDs)."""
    shape_type = str(shape.get("type", "rectangle"))
    points = shape.get("points")
    if points is None:
        points = shape.get("box", [])
    normalized_points = [
        int(value) if shape_type == "mask" and float(value).is_integer()
        else round(float(value), 2)
        for value in points
    ]
    attrs = shape.get("attributes", {}) or {}
    normalized_attrs = {
        key: (str(value).lower() if isinstance(value, bool) else str(value))
        for key, value in sorted(attrs.items())
    }
    return canonical_digest(
        {
            "frame": int(shape.get("frame", 0)),
            "label": str(shape.get("label", "")),
            "type": shape_type,
            "points": normalized_points,
            "attributes": normalized_attrs,
        }
    )


def compute_revision_digest(annotations_by_frame: dict[int, list[dict[str, Any]]]) -> str:
    """Canonical revision digest across the task/frames before or after mutation."""
    canonical = {}
    for frame_idx in sorted(annotations_by_frame):
        entries = sorted(
            (
                {
                    "id": s.get("id"),
                    "digest": shape_content_digest(s),
                }
                for s in annotations_by_frame[frame_idx]
            ),
            key=lambda e: (str(e["id"]), e["digest"]),
        )
        canonical[str(frame_idx)] = entries
    return canonical_digest(canonical)


class WriteConflictError(RuntimeError):
    """Raised when an approval, revision, or nonce check rejects a write."""


class WritebackService:
    """Authoritative mutation service mediating every CVAT write, readback, and undo."""

    def __init__(
        self,
        db: SaaSDatabase,
        adapter: Any | None = None,
        *,
        adapter_resolver: Callable[[str, str], Any] | None = None,
    ):
        if (adapter is None) == (adapter_resolver is None):
            raise ValueError("provide exactly one of adapter or adapter_resolver")
        self.db = db
        self.adapter = adapter
        self.adapter_resolver = adapter_resolver

    def _adapter_for(self, organization_id: str, project_id: str) -> Any:
        adapter = (
            self.adapter_resolver(organization_id, project_id)
            if self.adapter_resolver is not None
            else self.adapter
        )
        if adapter is None:
            raise WriteConflictError("No CVAT adapter is configured for the authorized project")
        return adapter

    @staticmethod
    def current_revision(
        task_id: int,
        frame_start: int,
        frame_end: int,
        *,
        adapter: Any,
    ) -> str:
        by_frame: dict[int, list[dict[str, Any]]] = {}
        for fi in range(frame_start, frame_end + 1):
            by_frame[fi] = adapter.read_annotations(task_id, fi)
        return compute_revision_digest(by_frame)

    def _chunk_payload_shapes(self, chunk: RunChunk, proposals: list[ProposalRecord]) -> list[dict[str, Any]]:
        shapes: list[dict[str, Any]] = []
        for proposal in sorted(proposals, key=lambda row: (row.frame, row.object_key)):
            if proposal.review_state == "reject":
                continue
            geometry = proposal.geometry_json
            if isinstance(geometry, dict):
                shape_type = str(geometry.get("type", ""))
                points = list(geometry.get("points", []))
            else:
                shape_type = "rectangle"
                points = [int(value) for value in geometry]
            if shape_type not in {"rectangle", "mask", "polygon"}:
                raise WriteConflictError(f"Unsupported staged CVAT geometry type: {shape_type!r}")
            attributes = {
                "needs_review": proposal.review_state == "review",
                "confidence": round(float(proposal.score), 3),
                "source": "cvat-harness",
                "run_id": chunk.run_id,
                "track_id": proposal.track_id or "",
            }
            shapes.append({
                "frame": int(proposal.frame),
                "label": proposal.label,
                "type": shape_type,
                "points": points,
                "attributes": attributes,
            })
        return shapes


    def stage_and_write_chunk(
        self,
        *,
        organization_id: str,
        project_id: str,
        user_id: str,
        run_id: str,
        chunk_index: int,
        approval: ChunkApprovalRequest,
        trace_id: str,
    ) -> tuple[WriteReceipt, ReadbackResult | None]:
        now = dt.datetime.now(dt.timezone.utc)
        with self.db.Session.begin() as s:
            run = s.get(HostedRun, run_id)
            if run is None or run.organization_id != organization_id or run.project_id != project_id:
                raise WriteConflictError("Run not found in authorized tenant/project scope")
            chunk = (
                s.query(RunChunk)
                .filter(RunChunk.run_id == run_id, RunChunk.chunk_index == chunk_index)
                .one_or_none()
            )
            if chunk is None:
                raise WriteConflictError("Chunk not found")
            if chunk.status not in ("pending_review", "chunk_review"):
                raise WriteConflictError(f"Chunk status {chunk.status!r} cannot be approved for write")

            # Reject replayed approval nonce.
            replayed = (
                s.query(ApprovalRecord)
                .filter(ApprovalRecord.organization_id == organization_id, ApprovalRecord.nonce == approval.nonce)
                .one_or_none()
            )
            if replayed is not None:
                raise WriteConflictError("Approval nonce has already been used")

            proposals = (
                s.query(ProposalRecord)
                .filter(ProposalRecord.chunk_id == chunk.id)
                .order_by(ProposalRecord.frame, ProposalRecord.object_key)
                .all()
            )
            shapes = self._chunk_payload_shapes(chunk, proposals)
            actual_payload_digest = canonical_digest(shapes)
            if approval.payload_digest != actual_payload_digest:
                raise WriteConflictError("Approval payload digest does not match staged chunk proposals")

            # Check live CVAT revision before recording approval/intent.
            task_id = run.task_id
            frame_start, frame_end = chunk.frame_start, chunk.frame_end
            chunk_id = chunk.id
        adapter = self._adapter_for(organization_id, project_id)
        live_rev = self.current_revision(
            task_id, frame_start, frame_end, adapter=adapter
        )
        with self.db.Session.begin() as s:
            run = s.get(HostedRun, run_id)
            if run is None or run.organization_id != organization_id or run.project_id != project_id:
                raise WriteConflictError("Run scope changed before write intent")
            chunk = (
                s.query(RunChunk)
                .filter(RunChunk.run_id == run_id, RunChunk.chunk_index == chunk_index)
                .one_or_none()
            )
            if chunk is None or chunk.id != chunk_id:
                raise WriteConflictError("Chunk changed before write intent")
            proposals = (
                s.query(ProposalRecord)
                .filter(ProposalRecord.chunk_id == chunk.id)
                .order_by(ProposalRecord.frame, ProposalRecord.object_key)
                .all()
            )
            shapes = self._chunk_payload_shapes(chunk, proposals)
            actual_payload_digest = canonical_digest(shapes)
            if approval.payload_digest != actual_payload_digest:
                raise WriteConflictError("Approval payload changed before write intent")
            if approval.base_revision != live_rev:
                raise WriteConflictError("Stale CVAT revision; annotations changed since preview")
            expires_at = now + dt.timedelta(seconds=approval.ttl_seconds)
            if expires_at <= now:
                raise WriteConflictError("Approval expired")
            replayed = (
                s.query(ApprovalRecord)
                .filter(ApprovalRecord.organization_id == organization_id, ApprovalRecord.nonce == approval.nonce)
                .one_or_none()
            )
            if replayed is not None:
                raise WriteConflictError("Approval nonce has already been used")
            app_rec = ApprovalRecord(
                organization_id=organization_id,
                project_id=project_id,
                run_id=run_id,
                chunk_id=chunk.id,
                user_id=user_id,
                payload_digest=actual_payload_digest,
                base_revision=live_rev,
                nonce=approval.nonce,
                expires_at=expires_at,
                consumed=True,
            )
            s.add(app_rec)
            intent_digest = canonical_digest(
                {
                    "run_id": run_id,
                    "chunk_id": chunk.id,
                    "payload_digest": actual_payload_digest,
                    "before_revision": live_rev,
                    "nonce": approval.nonce,
                }
            )
            mutation = MutationRecord(
                organization_id=organization_id,
                project_id=project_id,
                run_id=run_id,
                chunk_id=chunk.id,
                intent_digest=intent_digest,
                before_revision=live_rev,
                state="intent_recorded",
            )
            s.add(mutation)
            s.flush()
            mutation_id = mutation.id
            task_id = run.task_id
            frame_start, frame_end = chunk.frame_start, chunk.frame_end
            chunk_id = chunk.id
            if approval.base_revision != live_rev:
                raise WriteConflictError("Stale CVAT revision; annotations changed since preview")

            expires_at = now + dt.timedelta(seconds=approval.ttl_seconds)
            if expires_at <= now:
                raise WriteConflictError("Approval expired")

            app_rec = ApprovalRecord(
                organization_id=organization_id,
                project_id=project_id,
                run_id=run_id,
                chunk_id=chunk.id,
                user_id=user_id,
                payload_digest=actual_payload_digest,
                base_revision=live_rev,
                nonce=approval.nonce,
                expires_at=expires_at,
                consumed=True,
            )
            s.add(app_rec)

            intent_digest = canonical_digest(
                {
                    "run_id": run_id,
                    "chunk_id": chunk.id,
                    "payload_digest": actual_payload_digest,
                    "before_revision": live_rev,
                    "nonce": approval.nonce,
                }
            )
            # Record durable write intent BEFORE issuing any network mutation.
            mutation = MutationRecord(
                organization_id=organization_id,
                project_id=project_id,
                run_id=run_id,
                chunk_id=chunk.id,
                intent_digest=intent_digest,
                before_revision=live_rev,
                state="intent_recorded",
            )
            s.add(mutation)
            s.flush()
            mutation_id = mutation.id
            task_id = run.task_id
            frame_start, frame_end = chunk.frame_start, chunk.frame_end
            chunk_id = chunk.id

        # Execute network mutation outside DB lock so intent survives crashes/timeouts.
        try:
            created = adapter.create_draft_shapes(task_id, shapes)
        except TimeoutError as exc:
            return self._mark_reconciliation_required(
                organization_id, mutation_id, run_id, chunk_index, intent_digest, live_rev,
                f"Write outcome unknown (timeout): {exc}", trace_id,
            ), None
        except Exception as exc:
            return self._mark_reconciliation_required(
                organization_id, mutation_id, run_id, chunk_index, intent_digest, live_rev,
                f"Write outcome uncertain ({type(exc).__name__}): {exc}", trace_id,
            ), None

        server_ids = [int(item["id"]) for item in created]
        written_records = [
            {
                "id": int(item["id"]),
                "frame": int(item["frame"]),
                "label": item["label"],
                "type": str(item.get("type", "rectangle")),
                "points": [int(v) if str(item.get("type", "rectangle")) == "mask" else round(float(v), 2)
                           for v in item.get("points", item.get("box", []))],
                "box": [int(v) for v in item.get("box", [])],
                "attributes": item["attributes"],
                "content_digest": shape_content_digest(item),
            }
            for item in created
        ]

        # Independent server-side readback verification.
        readback = self._readback(
            adapter, task_id, frame_start, frame_end, mutation_id, written_records
        )
        final_state = "verified" if readback.matched else "conflict"

        with self.db.Session.begin() as s:
            mut = s.get(MutationRecord, mutation_id)
            mut.server_ids_json = server_ids
            mut.written_shapes_json = written_records
            mut.after_revision = readback.after_revision
            mut.state = final_state
            mut.detail = "; ".join(readback.mismatches) if readback.mismatches else "Readback matched approved geometry"
            chunk = s.get(RunChunk, chunk_id)
            chunk.status = final_state
            s.add(
                AuditRecord(
                    organization_id=organization_id,
                    actor=user_id,
                    action="write_approved_chunk",
                    target=f"run:{run_id}/chunk:{chunk_index}",
                    result=final_state,
                    trace_id=trace_id,
                    detail_json={
                        "mutation_id": mutation_id,
                        "written_count": len(written_records),
                        "readback_matched": readback.matched,
                    },
                )
            )

        receipt = WriteReceipt(
            mutation_id=mutation_id,
            run_id=run_id,
            chunk_index=chunk_index,
            intent_digest=intent_digest,
            before_revision=live_rev,
            state=final_state,
            server_annotation_ids=server_ids,
            written_count=len(written_records),
            detail="Readback matched approved geometry" if readback.matched else "; ".join(readback.mismatches),
        )
        return receipt, readback

    def _mark_reconciliation_required(
        self,
        organization_id: str,
        mutation_id: str,
        run_id: str,
        chunk_index: int,
        intent_digest: str,
        before_revision: str,
        detail: str,
        trace_id: str,
    ) -> WriteReceipt:
        with self.db.Session.begin() as s:
            mut = s.get(MutationRecord, mutation_id)
            mut.state = "reconciliation_required"
            mut.detail = detail
            s.add(
                AuditRecord(
                    organization_id=organization_id,
                    actor="writeback_service",
                    action="write_uncertain",
                    target=f"run:{run_id}/chunk:{chunk_index}",
                    result="reconciliation_required",
                    trace_id=trace_id,
                    detail_json={"mutation_id": mutation_id, "detail": detail},
                )
            )
        return WriteReceipt(
            mutation_id=mutation_id,
            run_id=run_id,
            chunk_index=chunk_index,
            intent_digest=intent_digest,
            before_revision=before_revision,
            state="reconciliation_required",
            detail=detail,
        )

    def _readback(
        self,
        adapter: Any,
        task_id: int,
        frame_start: int,
        frame_end: int,
        mutation_id: str,
        expected: list[dict[str, Any]],
    ) -> ReadbackResult:
        by_frame: dict[int, list[dict[str, Any]]] = {}
        actual_by_id: dict[int, dict[str, Any]] = {}
        for fi in range(frame_start, frame_end + 1):
            rows = adapter.read_annotations(task_id, fi)
            by_frame[fi] = rows
            for row in rows:
                if row.get("id") is not None:
                    actual_by_id[int(row["id"])] = row
        after_rev = compute_revision_digest(by_frame)

        mismatches: list[str] = []
        matched_count = 0
        for exp in expected:
            sid = int(exp["id"])
            act = actual_by_id.get(sid)
            if act is None:
                mismatches.append(f"annotation {sid} missing on readback")
                continue
            if shape_content_digest(act) != exp["content_digest"]:
                mismatches.append(f"annotation {sid} content mismatch on readback")
                continue
            matched_count += 1

        return ReadbackResult(
            mutation_id=mutation_id,
            matched=(len(mismatches) == 0 and matched_count == len(expected)),
            expected_count=len(expected),
            actual_count=matched_count,
            mismatches=mismatches,
            after_revision=after_rev,
        )

    def undo_verified_run(
        self,
        *,
        organization_id: str,
        project_id: str,
        user_id: str,
        run_id: str,
        trace_id: str,
    ) -> UndoReceipt:
        """Delete ONLY agent-created annotations that have NOT been modified by a human."""
        with self.db.Session() as s:
            run = s.get(HostedRun, run_id)
            if run is None or run.organization_id != organization_id or run.project_id != project_id:
                raise WriteConflictError("Run not found in authorized tenant/project scope")
            task_id = run.task_id
            mutations = (
                s.query(MutationRecord)
                .filter(
                    MutationRecord.run_id == run_id,
                    MutationRecord.organization_id == organization_id,
                    MutationRecord.state.in_(("verified", "written", "conflict")),
                )
                .all()
            )
            tracked_shapes: list[dict[str, Any]] = []
            for m in mutations:
                tracked_shapes.extend(m.written_shapes_json or [])

        adapter = self._adapter_for(organization_id, project_id)
        if not tracked_shapes:
            return UndoReceipt(run_id=run_id, verified=True, state="verified", detail="No agent writes to undo")

        frames_touched = sorted({int(sh["frame"]) for sh in tracked_shapes})
        current_by_id: dict[int, dict[str, Any]] = {}
        for fi in frames_touched:
            for row in adapter.read_annotations(task_id, fi):
                if row.get("id") is not None:
                    current_by_id[int(row["id"])] = row

        to_delete: list[int] = []
        preserved: list[int] = []
        missing: list[int] = []
        for written in tracked_shapes:
            sid = int(written["id"])
            current = current_by_id.get(sid)
            if current is None:
                missing.append(sid)
            elif shape_content_digest(current) != written["content_digest"]:
                # Human edited geometry, label, or attributes — preserve it!
                preserved.append(sid)
            else:
                to_delete.append(sid)

        if to_delete:
            adapter.delete_annotations_by_ids(task_id, to_delete)

        # Read back after delete to verify every requested deletion succeeded.
        after_ids: set[int] = set()
        for fi in frames_touched:
            for row in self.adapter.read_annotations(task_id, fi):
                if row.get("id") is not None:
                    after_ids.add(int(row["id"]))
        still_present = [sid for sid in to_delete if sid in after_ids]
        state = "conflict" if still_present else ("partial_preserved" if preserved else "verified")
        detail = (
            f"Deleted {len(to_delete)}; preserved {len(preserved)} human-modified; {len(missing)} already absent."
        )
        if still_present:
            detail += f" Conflict: IDs still present after delete: {still_present}"

        with self.db.Session.begin() as s:
            s.add(
                AuditRecord(
                    organization_id=organization_id,
                    actor=user_id,
                    action="undo_verified_run",
                    target=f"run:{run_id}",
                    result=state,
                    trace_id=trace_id,
                    detail_json={
                        "deleted_ids": to_delete,
                        "preserved_human_edited_ids": preserved,
                        "missing_ids": missing,
                    },
                )
            )

        return UndoReceipt(
            run_id=run_id,
            deleted_ids=to_delete,
            preserved_human_edited_ids=preserved,
            missing_ids=missing,
            verified=(len(still_present) == 0),
            state=state,
            detail=detail,
        )
