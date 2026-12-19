"""Simulated API/queue concurrency smoke test (5 and 10 concurrent clients).

IMPORTANT: Measures API gateway and queue throughput only — NOT end-to-end GPU inference
or real annotator capacity claims.
"""
from __future__ import annotations

import concurrent.futures
import secrets
import statistics
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from cvat_harness.cvat_adapter import MockCVAT
from cvat_harness.server.app import create_hosted_app
from cvat_harness.server.auth import Principal, TokenAuthenticator
from cvat_harness.server.contracts import Role, RunCreateRequest
from cvat_harness.server.db import Organization, Project, SaaSDatabase
from cvat_harness.server.model_registry import ModelRegistry
from cvat_harness.server.object_store import LocalObjectStore
from cvat_harness.server.queue import InMemoryWorkQueue
from cvat_harness.server.run_service import build_hosted_service
from cvat_harness.server.secrets import EnvSecretProvider
from cvat_harness.workers.inference_worker import InferenceWorker


def test_api_queue_concurrency_smoke_5_and_10(tmp_path: Path):
    db = SaaSDatabase(f"sqlite:///{tmp_path / 'load.db'}")
    db.create_all()
    with db.Session.begin() as s:
        s.add(Organization(id="org-load", name="Load Org"))
        s.add(Project(id="proj-load", organization_id="org-load", name="Load Proj"))

    adapter = MockCVAT()
    adapter.add_task(1, [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(4)])

    auth = TokenAuthenticator()
    tokens = []
    for i in range(10):
        t = secrets.token_urlsafe(32)
        auth.register(t, Principal(f"u-{i}", "org-load", Role.ANNOTATOR, frozenset({"proj-load"})))
        tokens.append(t)

    queue = InMemoryWorkQueue()
    svc = build_hosted_service(
        db=db, auth=auth, queue=queue, object_store=LocalObjectStore(tmp_path / "obj"),
        model_registry=ModelRegistry(), secrets=EnvSecretProvider({}), adapter=adapter,
    )
    client = TestClient(create_hosted_app(svc))
    worker = InferenceWorker(db, queue, svc.events, adapter, lambda _img, fi, _c: [])

    for level in (5, 10):
        latencies_ms: list[float] = []

        def submit(idx: int) -> int:
            req = RunCreateRequest(
                project_id="proj-load", task_id=1, job_id=1, frame_start=0, frame_end=3,
                command_text="Track part.", idempotency_key=f"load-{level}-{idx}",
            )
            t0 = time.perf_counter()
            resp = client.post("/v1/runs", headers={"Authorization": f"Bearer {tokens[idx]}"}, json=req.model_dump(mode="json"))
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            return resp.status_code

        with concurrent.futures.ThreadPoolExecutor(max_workers=level) as pool:
            statuses = list(pool.map(submit, range(level)))
        assert all(st == 202 for st in statuses)

        processed = 0
        while worker.process_one():
            processed += 1
        assert processed == level
        p50 = statistics.median(latencies_ms)
        p95 = max(latencies_ms) if len(latencies_ms) < 20 else sorted(latencies_ms)[int(len(latencies_ms) * 0.95)]
        assert p50 >= 0 and p95 >= p50
