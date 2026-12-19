"""Leased inference worker with CVAT routing and lease heartbeat fencing."""
from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from ..server.db import HostedRun, SaaSDatabase
from ..server.events import EventLog
from ..server.orchestrator import INFERENCE_QUEUE
from ..server.queue import WorkQueue
from .frame_worker import ProposeFn, WorkerLeaseLost, process_run_streaming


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
        lease_seconds: float = 120.0,
        crash_after_chunk: int | None = None,
    ) -> bool:
        """Lease one run, heartbeat while processing and stop at safe boundaries on lease loss."""
        message = self.queue.lease(INFERENCE_QUEUE, lease_seconds=lease_seconds)
        if message is None:
            return False
        run_id = str(message.payload["run_id"])
        heartbeat_stop = threading.Event()
        lease_lost = threading.Event()
        heartbeat_interval = max(0.5, min(float(lease_seconds) / 3.0, 20.0))

        def heartbeat() -> None:
            while not heartbeat_stop.wait(heartbeat_interval):
                try:
                    renewed = self.queue.extend(
                        message.message_id,
                        message.lease_token,
                        lease_seconds=lease_seconds,
                    )
                except Exception:
                    renewed = False
                if not renewed:
                    lease_lost.set()
                    return

        heartbeat_thread = threading.Thread(
            target=heartbeat,
            name=f"pvh-lease-{message.message_id[:8]}",
            daemon=True,
        )
        heartbeat_thread.start()
        try:
            adapter = self._adapter_for_run(run_id)
            process_run_streaming(
                self.db,
                self.events,
                adapter,
                run_id,
                self.propose_fn,
                crash_after_chunk=crash_after_chunk,
                lease_is_valid=lambda: not lease_lost.is_set(),
            )
            if lease_lost.is_set():
                raise WorkerLeaseLost("Queue lease expired before worker completion")
            if not self.queue.ack(message.message_id, message.lease_token):
                raise WorkerLeaseLost("Queue rejected acknowledgement because lease ownership changed")
        except Exception:
            # Once lease ownership is lost, the broker has either reclaimed or reassigned
            # the message. Never nack or ack with a stale token.
            if not lease_lost.is_set():
                self.queue.nack(message.message_id, message.lease_token, requeue=True)
            raise
        finally:
            heartbeat_stop.set()
            heartbeat_thread.join(timeout=max(1.0, heartbeat_interval + 0.5))
        return True
