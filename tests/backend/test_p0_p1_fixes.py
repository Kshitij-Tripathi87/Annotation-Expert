"""Tests for all P0/P1 backend fixes: ASGI, worker loop, SSE, Redis recovery, RLS, jobs, gateway."""
from __future__ import annotations

import json
import secrets
import time
from pathlib import Path

import httpx
import numpy as np
from fastapi.testclient import TestClient

from cvat_harness.cvat_adapter import MockCVAT
from cvat_harness.server.app import create_hosted_app
from cvat_harness.server.asgi import app as asgi_app
from cvat_harness.server.auth import Principal, TokenAuthenticator
from cvat_harness.server.connection_factory import ConnectionFactory
from cvat_harness.server.contracts import ModelRole, Role, RunCreateRequest, RunState
from cvat_harness.server.db import CvatConnection, CvatJobRecord, Organization, Project, SaaSDatabase
from cvat_harness.server.events import EventLog
from cvat_harness.server.model_gateway import ModelGateway
from cvat_harness.server.model_registry import ModelArtifact, ModelRegistry
from cvat_harness.server.object_store import LocalObjectStore
from cvat_harness.server.queue import InMemoryWorkQueue, RedisWorkQueue
from cvat_harness.server.run_service import build_hosted_service
from cvat_harness.server.secrets import EnvSecretProvider
from cvat_harness.server.tenancy import TenantAccessError
from cvat_harness.workers.inference_worker import InferenceWorker
from cvat_harness.workers.run_worker import run_worker_loop


def test_p0_asgi_entrypoint_health():
    client = TestClient(asgi_app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["ok"] is True


def test_p0_worker_loop_processes_queued_runs_and_exits_cleanly(tmp_path: Path):
    db = SaaSDatabase(f"sqlite:///{tmp_path / 'w.db'}")
    db.create_all()
    with db.Session.begin() as s:
        s.add(Organization(id="o1", name="Org 1"))
        s.add(Project(id="p1", organization_id="o1", name="Proj 1"))
    adapter = MockCVAT()
    adapter.add_task(1, [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(3)])
    queue = InMemoryWorkQueue()
    events = EventLog(db)
    tok = secrets.token_urlsafe(32)
    auth = TokenAuthenticator()
    principal = Principal("u1", "o1", Role.ANNOTATOR, frozenset({"p1"}))
    auth.register(tok, principal)
    svc = build_hosted_service(
        db=db, auth=auth, queue=queue, object_store=LocalObjectStore(tmp_path / "obj"),
        model_registry=ModelRegistry(), secrets=EnvSecretProvider({}), adapter=adapter,
    )
    svc.orchestrator.create_and_enqueue_run(
        principal,
        RunCreateRequest(
            project_id="p1", task_id=1, job_id=1, frame_start=0, frame_end=2,
            command_text="Track.", idempotency_key="worker-loop-001",
        ),
    )
    worker = InferenceWorker(db, queue, events, adapter, lambda _img, fi, _c: [])
    processed = run_worker_loop(worker, poll_interval=0.01, max_iterations=2)
    assert processed == 1


def test_p0_redis_lease_recovery_reclaims_expired_messages():
    class _FakePipe:
        def __init__(self, r):
            self._r = r
            self._ops = []

        def set(self, *a, **kw):
            self._ops.append(("set", a, kw)); return self

        def setex(self, *a, **kw):
            self._ops.append(("setex", a, kw)); return self

        def rpush(self, *a, **kw):
            self._ops.append(("rpush", a, kw)); return self

        def zadd(self, *a, **kw):
            self._ops.append(("zadd", a, kw)); return self

        def zrem(self, *a, **kw):
            self._ops.append(("zrem", a, kw)); return self

        def delete(self, *a, **kw):
            self._ops.append(("delete", a, kw)); return self

        def execute(self):
            for name, a, kw in self._ops:
                getattr(self._r, name)(*a, **kw)
            self._ops.clear()

    class _FakeRedis:
        def __init__(self):
            self.kv = {}
            self.hashes = {}
            self.lists = {}
            self.zsets = {}

        def pipeline(self):
            return _FakePipe(self)

        def hget(self, k, f):
            return self.hashes.get(k, {}).get(f)

        def hsetnx(self, k, f, v):
            d = self.hashes.setdefault(k, {})
            if f in d:
                return 0
            d[f] = v
            return 1

        def set(self, k, v):
            self.kv[k] = v

        def setex(self, k, _ttl, v):
            self.kv[k] = v

        def get(self, k):
            return self.kv.get(k)

        def delete(self, *keys):
            for k in keys:
                self.kv.pop(k, None)

        def rpush(self, k, v):
            self.lists.setdefault(k, []).append(v)

        def lpop(self, k):
            lst = self.lists.get(k, [])
            return lst.pop(0) if lst else None

        def incr(self, k):
            val = int(self.kv.get(k, 0)) + 1
            self.kv[k] = str(val)
            return val

        def zadd(self, k, mapping):
            self.zsets.setdefault(k, {}).update(mapping)

        def zrem(self, k, member):
            z = self.zsets.get(k, {})
            return 1 if z.pop(member, None) is not None else 0

        def zrangebyscore(self, k, _min, max_score):
            return [m for m, sc in self.zsets.get(k, {}).items() if sc <= max_score]

    fake = _FakeRedis()
    rq = RedisWorkQueue("redis://unused", client=fake)
    mid = rq.enqueue("inf", "idem-1", {"run_id": "r1"})
    # Duplicate enqueue returns same ID.
    assert rq.enqueue("inf", "idem-1", {"run_id": "r1"}) == mid

    m1 = rq.lease("inf", lease_seconds=0.01)
    assert m1 is not None and m1.attempts == 1
    assert rq.lease("inf") is None  # currently leased

    # Simulate lease expiration (crashed worker) -> automatically reclaimed!
    time.sleep(0.02)
    m2 = rq.lease("inf", lease_seconds=10.0)
    assert m2 is not None and m2.message_id == mid and m2.attempts == 2
    assert rq.ack(m2.message_id, m1.lease_token) is False  # stale lease rejected
    assert rq.ack(m2.message_id, m2.lease_token) is True


def test_p0_jobs_endpoint_returns_real_jobs_and_continuous_sse(tmp_path: Path):
    db = SaaSDatabase(f"sqlite:///{tmp_path / 'jobs.db'}")
    db.create_all()
    with db.Session.begin() as s:
        s.add_all([Organization(id="o1", name="Org 1"), Organization(id="o2", name="Org 2")])
        s.add_all([Project(id="p1", organization_id="o1", name="P1"), Project(id="p2", organization_id="o2", name="P2")])
        s.add_all(
            [
                CvatJobRecord(id="j1", organization_id="o1", project_id="p1", task_id=100, job_id=200, display_name="Primary Cube", frame_start=0, frame_end=15, enabled=True),
                CvatJobRecord(id="j-dis", organization_id="o1", project_id="p1", task_id=101, job_id=201, display_name="Disabled", frame_start=0, frame_end=15, enabled=False),
                CvatJobRecord(id="j-o2", organization_id="o2", project_id="p2", task_id=102, job_id=202, display_name="Other Org", frame_start=0, frame_end=15, enabled=True),
            ]
        )
    tok = secrets.token_urlsafe(32)
    auth = TokenAuthenticator()
    auth.register(tok, Principal("u1", "o1", Role.ANNOTATOR, frozenset({"p1"})))
    svc = build_hosted_service(
        db=db, auth=auth, queue=InMemoryWorkQueue(), object_store=LocalObjectStore(tmp_path / "obj"),
        model_registry=ModelRegistry(), secrets=EnvSecretProvider({}), adapter=MockCVAT(),
    )
    client = TestClient(create_hosted_app(svc))
    h = {"Authorization": f"Bearer {tok}"}

    jobs = client.get("/v1/jobs", headers=h).json()["jobs"]
    assert [j["id"] for j in jobs] == ["j1"]
    assert jobs[0]["task_id"] == 100 and jobs[0]["job_id"] == 200

    # Continuous SSE stops cleanly on terminal state.
    created = client.post(
        "/v1/runs", headers=h,
        json=RunCreateRequest(
            project_id="p1", task_id=100, job_id=200, frame_start=0, frame_end=2,
            command_text="Track.", idempotency_key="sse-test-001",
        ).model_dump(mode="json"),
    ).json()
    svc.events.append(
        organization_id="o1", run_id=created["run_id"], event_type="run_done",
        state=RunState.COMPLETED, trace_id=created["trace_id"], payload={"done": True},
    )
    sse = client.get(f"/v1/runs/{created['run_id']}/events?follow=true&max_polls=2&poll_interval=0.01", headers=h)
    assert sse.status_code == 200
    assert "event: run_created" in sse.text
    assert "event: run_done" in sse.text


def test_p0_tenant_session_and_p1_connection_factory_and_all_model_roles(tmp_path: Path):
    db = SaaSDatabase(f"sqlite:///{tmp_path / 'conn.db'}")
    db.create_all()
    with db.tenant_session("o1") as s:
        s.add(Organization(id="o1", name="Org 1"))
        s.add(CvatConnection(id="c1", organization_id="o1", host="https://app.cvat.ai", edition="mock", secret_ref="env://NONE", allowed_project_ids=["p1"]))
    factory = ConnectionFactory(db, EnvSecretProvider({}))
    assert isinstance(factory.get_adapter("o1", "p1"), MockCVAT)
    try:
        factory.get_adapter("o1", "p-forbidden")
        assert False, "expected TenantAccessError"
    except TenantAccessError:
        pass

    # Model gateway executes all specialist roles with strict validation.
    def router(request: httpx.Request) -> httpx.Response:
        msg = json.loads(request.content.decode())["messages"][1]["content"]
        if "Task 1, frame 0" in msg:
            out = {"description": "Industrial cube on bench", "visible_objects": ["cube"]}
        elif "Detect" in msg:
            out = {"boxes": [{"label": "cube", "box": [1, 2, 3, 4], "score": 0.9}]}
        elif "Verify candidate" in msg:
            out = {"verdict": "accept", "confidence": 0.92, "reason": "whole object"}
        else:
            out = {"vector": [0.1, 0.2, 0.3]}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(out)}}]})

    mreg = ModelRegistry()
    for role in (ModelRole.CONTEXT_VLM, ModelRole.DETECTOR, ModelRole.VERIFIER_VLM, ModelRole.EMBEDDER):
        mreg.register(
            ModelArtifact(
                model_id=f"m-{role.value}", version="v1", role=role, sha256_digest="d" * 64,
                architecture="test", modality="multimodal", license="Apache-2.0",
                provenance="mock", endpoint_url="https://internal.example/v1",
            )
        )
    gw = ModelGateway(mreg, transport=httpx.MockTransport(router))
    assert gw.describe_frame("o1", 1, 0, trace_id="t1").data["visible_objects"] == ["cube"]
    assert len(gw.detect("o1", 1, 0, ["cube"], trace_id="t1").data["boxes"]) == 1
    assert gw.verify("o1", {"label": "cube"}, trace_id="t1").data["verdict"] == "accept"
    assert gw.embed("o1", "cube", trace_id="t1").data["vector"] == [0.1, 0.2, 0.3]
