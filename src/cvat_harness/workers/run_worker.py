"""Runnable background worker loop for hosted deployments (referenced by deploy/Dockerfile.worker)."""
from __future__ import annotations

import os
import signal
import time

from ..cvat_adapter import MockCVAT
from ..server.db import SaaSDatabase
from ..server.events import EventLog
from ..server.queue import InMemoryWorkQueue, RedisWorkQueue
from .frame_worker import ProposeFn
from .inference_worker import InferenceWorker


def run_worker_loop(
    worker: InferenceWorker,
    *,
    poll_interval: float = 0.25,
    max_iterations: int | None = None,
    stop_flag: list[bool] | None = None,
) -> int:
    """Continuously lease and execute queued jobs until stopped or ``max_iterations`` reached."""
    processed = 0
    iterations = 0
    stopped = stop_flag if stop_flag is not None else [False]

    def _handle_stop(_signum, _frame):
        stopped[0] = True

    if stop_flag is None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handle_stop)
            except ValueError:
                pass  # non-main thread

    while not stopped[0]:
        if max_iterations is not None and iterations >= max_iterations:
            break
        iterations += 1
        did_work = worker.process_one()
        if did_work:
            processed += 1
        else:
            time.sleep(poll_interval)
    return processed


def main() -> int:
    db_url = os.environ.get("PVH_DATABASE_URL", "sqlite:///pvh_local.db")
    db = SaaSDatabase(db_url)
    db.create_all()
    redis_url = os.environ.get("PVH_REDIS_URL")
    queue = RedisWorkQueue(redis_url) if redis_url else InMemoryWorkQueue()
    events = EventLog(db)
    adapter = MockCVAT()

    default_propose: ProposeFn = lambda _img, _fi, _ctx: []
    worker = InferenceWorker(db, queue, events, adapter, default_propose)
    count = run_worker_loop(worker)
    print(f"Worker exited cleanly after processing {count} run(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
