"""Reconciliation worker resolving uncertain CVAT write mutations via readback."""
from __future__ import annotations

from typing import Any

from sqlalchemy import select

from ..server.db import HostedRun, MutationRecord, SaaSDatabase
from ..server.writeback import compute_revision_digest, shape_content_digest


class ReconciliationWorker:
    def __init__(self, db: SaaSDatabase, adapter: Any):
        self.db = db
        self.adapter = adapter

    def reconcile_all(self, organization_id: str) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        with self.db.Session() as s:
            pending = list(
                s.scalars(
                    select(MutationRecord).where(
                        MutationRecord.organization_id == organization_id,
                        MutationRecord.state == "reconciliation_required",
                    )
                ).all()
            )
        for mut in pending:
            with self.db.Session() as s:
                run = s.get(HostedRun, mut.run_id)
                if run is None:
                    continue
                task_id, f_start, f_end = run.task_id, run.frame_start, run.frame_end
            by_frame = {fi: self.adapter.read_annotations(task_id, fi) for fi in range(f_start, f_end + 1)}
            after_rev = compute_revision_digest(by_frame)
            written = mut.written_shapes_json or []
            actual_digests = {
                shape_content_digest(row)
                for rows in by_frame.values()
                for row in rows
            }
            if written and all(w.get("content_digest") in actual_digests for w in written):
                new_state = "verified"
                detail = "Reconciled: expected shapes confirmed present on CVAT"
            else:
                new_state = "conflict"
                detail = "Manual review required: uncertain write could not be safely confirmed"
            with self.db.Session.begin() as s:
                m2 = s.get(MutationRecord, mut.id)
                m2.state = new_state
                m2.after_revision = after_rev
                m2.detail = detail
            results.append({"mutation_id": mut.id, "state": new_state, "detail": detail})
        return results
