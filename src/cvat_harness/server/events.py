"""Durable sequenced event log and Server-Sent Events (SSE) formatting."""
from __future__ import annotations

import json

from sqlalchemy import func, select

from .contracts import EventEnvelope, RunState, canonical_digest
from .db import EventRecord, SaaSDatabase


class EventLog:
    def __init__(self, db: SaaSDatabase):
        self.db = db

    def append(
        self,
        *,
        organization_id: str,
        run_id: str,
        event_type: str,
        state: RunState,
        trace_id: str,
        payload: dict | None = None,
    ) -> EventEnvelope:
        body = payload or {}
        digest = canonical_digest(body)
        with self.db.Session.begin() as s:
            max_seq = s.scalar(
                select(func.max(EventRecord.sequence)).where(EventRecord.run_id == run_id)
            )
            seq = int(max_seq or 0) + 1
            rec = EventRecord(
                organization_id=organization_id,
                run_id=run_id,
                sequence=seq,
                event_type=event_type,
                state=state.value,
                payload_json=body,
                payload_digest=digest,
                trace_id=trace_id,
            )
            s.add(rec)
            s.flush()
            ts = rec.created_at.isoformat()
        return EventEnvelope(
            organization_id=organization_id,
            run_id=run_id,
            sequence=seq,
            event_type=event_type,
            state=state,
            payload=body,
            payload_digest=digest,
            trace_id=trace_id,
            timestamp=ts,
        )

    def list_after(
        self, organization_id: str, run_id: str, after_sequence: int = 0
    ) -> list[EventEnvelope]:
        with self.db.Session() as s:
            rows = list(
                s.scalars(
                    select(EventRecord)
                    .where(
                        EventRecord.organization_id == organization_id,
                        EventRecord.run_id == run_id,
                        EventRecord.sequence > after_sequence,
                    )
                    .order_by(EventRecord.sequence.asc())
                ).all()
            )
        return [
            EventEnvelope(
                organization_id=r.organization_id,
                run_id=r.run_id,
                sequence=r.sequence,
                event_type=r.event_type,
                state=RunState(r.state),
                payload=r.payload_json or {},
                payload_digest=r.payload_digest,
                trace_id=r.trace_id,
                timestamp=r.created_at.isoformat(),
            )
            for r in rows
        ]

    @staticmethod
    def format_sse(env: EventEnvelope) -> str:
        return f"id: {env.sequence}\nevent: {env.event_type}\ndata: {json.dumps(env.model_dump(mode='json'))}\n\n"
