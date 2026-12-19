"""Leased inference worker pulling queued runs from the WorkQueue."""
from __future__ import annotations

from typing import Any

from ..server.db import SaaSDatabase
from ..server.events import EventLog
from ..server.orchestrator import INFERENCE_QUEUE
from ..server.queue import WorkQueue
from .frame_worker import ProposeFn, process_run_streaming


class InferenceWorker:
    def __init__(
        self,
        db: SaaSDatabase,
        queue: WorkQueue,
        events: EventLog,
        adapter: Any,
        propose_fn: ProposeFn,
    ):
        self.db = db
        self.queue = queue
        self.events = events
        self.adapter = adapter
        self.propose_fn = propose_fn

    def process_one(self, *, lease_seconds: float = 60.0, crash_after_chunk: int | None = None) -> bool:
        """Lease and process a single queued message. Returns False when queue is empty."""
        msg = self.queue.lease(INFERENCE_QUEUE, lease_seconds=lease_seconds)
        if msg is None:
            return False
        run_id = str(msg.payload["run_id"])
        try:
            process_run_streaming(
                self.db,
                self.events,
                self.adapter,
                run_id,
                self.propose_fn,
                crash_after_chunk=crash_after_chunk,
            )
            self.queue.ack(msg.message_id, msg.lease_token)
        except Exception:
            self.queue.nack(msg.message_id, msg.lease_token, requeue=True)
            raise
        return True
