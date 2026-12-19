"""Leased inference worker with run-scoped CVAT adapter resolution."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..server.db import HostedRun, SaaSDatabase
from ..server.events import EventLog
from ..server.orchestrator import INFERENCE_QUEUE
from ..server.queue import WorkQueue
from .frame_worker import ProposeFn, process_run_streaming


AdapterResolver = Callable[[str, str], Any]


class InferenceWorker:
    def __init__(
        self,
        db: SaaSDatabase,
        queue: WorkQueue,
        events: EventLog,
        adapter: Any | None,
        propose_fn: ProposeFn,
        *,
        adapter_resolver: AdapterResolver | None = None,
    ):
        if (adapter is None) == (adapter_resolver is None):
            raise ValueError("provide exactly one of adapter or adapter_resolver")
        self.db = db
        self.queue = queue
        self.events = events
        self.adapter = adapter
        self.adapter_resolver = adapter_resolver
        self.propose_fn = propose_fn

    def _adapter_for_run(self, run_id: str) -> Any:
        if self.adapter_resolver is None:
            return self.adapter
        with self.db.Session() as session:
            run = session.get(HostedRun, run_id)
            if run is None:
                raise LookupError(f"run {run_id!r} does not exist")
            organization_id = run.organization_id
            project_id = run.project_id
        adapter = self.adapter_resolver(organization_id, project_id)
        if adapter is None:
            raise RuntimeError("CVAT adapter resolver returned no adapter for authorized run scope")
        return adapter

    def process_one(
        self,
        *,
        lease_seconds: float = 60.0,
        crash_after_chunk: int | None = None,
    ) -> bool:
        """Lease and process one run. Each run resolves its own organization/project CVAT connection."""
        message = self.queue.lease(INFERENCE_QUEUE, lease_seconds=lease_seconds)
        if message is None:
            return False
        run_id = str(message.payload["run_id"])
        try:
            adapter = self._adapter_for_run(run_id)
            process_run_streaming(
                self.db,
                self.events,
                adapter,
                run_id,
                self.propose_fn,
                crash_after_chunk=crash_after_chunk,
            )
            self.queue.ack(message.message_id, message.lease_token)
        except Exception:
            self.queue.nack(message.message_id, message.lease_token, requeue=True)
            raise
        return True
