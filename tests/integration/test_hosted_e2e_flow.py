"""End-to-end hosted SaaS integration tests against a simulated CVAT adapter.

Proves the complete control flow: auth -> transcript confirm -> planner gateway ->
streaming chunk worker -> crash/resume & duplicate delivery -> chunk reject (0 writes) ->
chunk approve (intent + write + readback) -> human edit -> safe undo preserves human edit ->
stale revision & replayed nonce denied -> timeout enters reconciliation_required.
"""
from __future__ import annotations

import json
import secrets
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cvat_harness.cvat_adapter import MockCVAT
from cvat_harness.server.app import create_hosted_app
from cvat_harness.server.auth import Principal, TokenAuthenticator
from cvat_harness.server.contracts import (
    ChunkApprovalRequest,
    ModelRole,
    Role,
    RunCreateRequest,
    SelectionBox,
)
from cvat_harness.server.db import MutationRecord, Organization, Project, SaaSDatabase
from cvat_harness.server.model_gateway import ModelGateway
from cvat_harness.server.model_registry import ModelArtifact, ModelRegistry
from cvat_harness.server.object_store import LocalObjectStore
from cvat_harness.server.queue import InMemoryWorkQueue
from cvat_harness.server.run_service import build_hosted_service
from cvat_harness.server.secrets import EnvSecretProvider
from cvat_harness.workers.inference_worker import InferenceWorker
from cvat_harness.workers.reconciliation_worker import ReconciliationWorker


def _planner_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer test-planner-key"
        user_content = json.loads(request.content.decode())["messages"][1]["content"]
        is_annotation = "Annotate the visible part" in user_content
        intent = {
            "action": "annotate_range" if is_annotation else "track_selected_part",
            "summary": "Prepare a draft annotation for review." if is_annotation else "Track the selected part across the current frame range.",
            "scope_kind": "current_context",
            "frame_start": None,
            "frame_end": None,
        }
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(intent)}}]},
        )

    return httpx.MockTransport(handler)


def _propose_fn(image: np.ndarray, frame_idx: int, ctx: dict) -> list[dict]:
    # Deterministic non-empty proposal shifting by 2px per frame; frame 4 intentionally empty (unresolved).
    if frame_idx == 4:
        return []
    dx = frame_idx * 2
    return [
        {
            "label": "part",
            "box": [20 + dx, 30, 60 + dx, 70],
            "score": 0.92,
            "decision": "accept" if frame_idx < 3 else "review",
            "model_id": "stub-detector",
            "model_version": "v1",
            "provenance": "deterministic_rules",
            "reasons": [],
        }
    ]


def _setup(tmp_path: Path):
    db = SaaSDatabase(f"sqlite:///{tmp_path / 'e2e.db'}")
    db.create_all()
    with db.Session.begin() as s:
        s.add(Organization(id="org-1", name="Org One"))
        s.add(Project(id="proj-1", organization_id="org-1", name="Proj One", cvat_project_id=42))

    adapter = MockCVAT()
    frames = [np.zeros((100, 120, 3), dtype=np.uint8) for _ in range(6)]
    adapter.add_task(task_id=100, frames=frames)

    auth = TokenAuthenticator()
    tok = secrets.token_urlsafe(32)
    auth.register(tok, Principal("u-1", "org-1", Role.ANNOTATOR, frozenset({"proj-1"})))

    mreg = ModelRegistry()
    mreg.register(
        ModelArtifact(
            model_id="test-llm",
            version="v1",
            role=ModelRole.PLANNER_LLM,
            sha256_digest="b" * 64,
            architecture="llm",
            modality="text",
            license="Apache-2.0",
            provenance="mock-endpoint-test",
            endpoint_url="https://internal.example/llm/v1",
            api_key_ref="env://PLANNER_KEY",
            status="approved",
        )
    )
    sp = EnvSecretProvider({"PLANNER_KEY": "test-planner-key"})
    gw = ModelGateway(mreg, secrets=sp, transport=_planner_transport())
    queue = InMemoryWorkQueue()
    svc = build_hosted_service(
        db=db,
        auth=auth,
        queue=queue,
        object_store=LocalObjectStore(tmp_path / "obj"),
        model_registry=mreg,
        secrets=sp,
        adapter=adapter,
        model_gateway=gw,
    )
    worker = InferenceWorker(db, queue, svc.events, adapter, _propose_fn)
    client = TestClient(create_hosted_app(svc))
    return client, svc, worker, adapter, tok


def test_hosted_e2e_voice_stream_approve_readback_human_edit_safe_undo(tmp_path: Path):
    client, svc, worker, adapter, tok = _setup(tmp_path)
    h = {"Authorization": f"Bearer {tok}"}

    # 1. Create voice run -> pauses in TRANSCRIPT_REVIEW (does NOT auto-execute!)
    req = RunCreateRequest(
        project_id="proj-1",
        task_id=100,
        job_id=200,
        frame_start=0,
        frame_end=5,
        command_text="track this par",
        input_source="voice_confirmed",
        selection=SelectionBox(x1=20, y1=30, x2=60, y2=70, frame=0, image_width=120, image_height=100),
        chunk_frames=3,
        idempotency_key="e2e-run-voice-001",
    )
    r = client.post("/v1/runs", headers=h, json=req.model_dump(mode="json"))
    assert r.status_code == 202
    body = r.json()
    run_id = body["run_id"]
    assert body["status"] == "TRANSCRIPT_REVIEW"
    assert body["plan"]["provenance"] == "deterministic_rules"
    assert body["plan"]["model_id"] == "awaiting-transcript-confirmation"

    # Idempotent retry returns same run_id
    r_dup = client.post("/v1/runs", headers=h, json=req.model_dump(mode="json"))
    assert r_dup.json()["run_id"] == run_id

    # 2. Confirm corrected transcript -> USER_CONFIRMATION -> confirm plan -> QUEUED
    tr = client.post(
        f"/v1/runs/{run_id}/transcript/confirm",
        headers=h,
        json={"transcript": "Track this part through the remaining frames.", "confirmed": True},
    )
    assert tr.status_code == 200 and tr.json()["status"] == "USER_CONFIRMATION"
    cf = client.post(f"/v1/runs/{run_id}/plan/confirm", headers=h)
    assert cf.status_code == 202 and cf.json()["status"] == "QUEUED"

    # 3. Simulate crash after chunk 0 -> message requeued -> worker resumes without duplicating chunk 0!
    with pytest.raises(RuntimeError, match="Simulated worker crash"):
        worker.process_one(crash_after_chunk=0)
    assert worker.process_one() is True

    run = client.get(f"/v1/runs/{run_id}", headers=h).json()
    assert run["status"] == "CHUNK_REVIEW"
    assert len(run["chunks"]) == 2
    assert run["chunks"][0]["summary"]["range"] == [0, 2]
    assert run["chunks"][1]["summary"]["range"] == [3, 5]
    assert run["chunks"][1]["summary"]["unresolved_frames"] == [4]
    # Track ID persisted seamlessly across chunk boundary!
    t_chunk0 = run["chunks"][0]["proposals"][-1]["track_id"]
    t_chunk1 = run["chunks"][1]["proposals"][0]["track_id"]
    assert t_chunk0 == t_chunk1

    # 4. Reject chunk 1 -> ZERO writes for chunk 1
    rej = client.post(f"/v1/runs/{run_id}/chunks/1/reject", headers=h, json={"reason": "occluded interval"})
    assert rej.status_code == 200
    assert len(adapter.tasks[100]["annotations"]) == 0

    # 5. Stale revision rejected with 409 (zero writes)
    c0 = run["chunks"][0]
    stale = client.post(
        f"/v1/runs/{run_id}/chunks/0/approve",
        headers=h,
        json=ChunkApprovalRequest(
            payload_digest=c0["payload_digest"],
            base_revision="stale-revision-0000",
            nonce="nonce-stale-0001",
        ).model_dump(),
    )
    assert stale.status_code == 409
    assert len(adapter.tasks[100]["annotations"]) == 0

    # 6. Approve chunk 0 with live base_revision -> WRITE_INTENT -> WRITE -> READBACK -> VERIFIED
    ok = client.post(
        f"/v1/runs/{run_id}/chunks/0/approve",
        headers=h,
        json=ChunkApprovalRequest(
            payload_digest=c0["payload_digest"],
            base_revision=c0["base_revision"],
            nonce="nonce-approve-0001",
        ).model_dump(),
    )
    assert ok.status_code == 200
    res = ok.json()
    assert res["write_receipt"]["state"] == "verified"
    assert res["readback"]["matched"] is True
    assert res["run"]["status"] == "COMPLETED"
    created_ids = res["write_receipt"]["server_annotation_ids"]
    assert len(created_ids) == 3

    # Replay same approval nonce rejected with 409
    replay = client.post(
        f"/v1/runs/{run_id}/chunks/0/approve",
        headers=h,
        json=ChunkApprovalRequest(
            payload_digest=c0["payload_digest"],
            base_revision=c0["base_revision"],
            nonce="nonce-approve-0001",
        ).model_dump(),
    )
    assert replay.status_code == 409

    # 7. Simulate a human editing annotation #1 AFTER the agent wrote it.
    edited_id = created_ids[0]
    adapter.simulate_human_edit(100, edited_id, box=[25, 35, 65, 75])

    # 8. Safe undo MUST preserve the human-edited shape and delete only unchanged shapes!
    undo = client.post(f"/v1/runs/{run_id}/undo", headers=h)
    assert undo.status_code == 200
    u = undo.json()
    assert u["verified"] is True
    assert u["state"] == "partial_preserved"
    assert u["preserved_human_edited_ids"] == [edited_id]
    assert set(u["deleted_ids"]) == set(created_ids[1:])
    assert list(adapter.tasks[100]["annotations"].keys()) == [edited_id]

    # 9. SSE events endpoint returns sequenced durable events
    sse = client.get(f"/v1/runs/{run_id}/events", headers=h)
    assert sse.status_code == 200
    assert "event: run_created" in sse.text
    assert "event: write_verified" in sse.text
    assert "event: undo_completed" in sse.text


def test_write_timeout_enters_reconciliation_required_never_blind_retry(tmp_path: Path):
    client, svc, worker, adapter, tok = _setup(tmp_path)
    h = {"Authorization": f"Bearer {tok}"}
    req = RunCreateRequest(
        project_id="proj-1",
        task_id=100,
        job_id=200,
        frame_start=0,
        frame_end=2,
        command_text="Track this part.",
        selection=SelectionBox(x1=20, y1=30, x2=60, y2=70, frame=0, image_width=120, image_height=100),
        chunk_frames=3,
        idempotency_key="e2e-timeout-001",
    )
    run_id = client.post("/v1/runs", headers=h, json=req.model_dump(mode="json")).json()["run_id"]
    assert worker.process_one() is True
    run = client.get(f"/v1/runs/{run_id}", headers=h).json()
    c0 = run["chunks"][0]

    # Inject lost write response (timeout).
    adapter.inject_write_timeout = True
    out = client.post(
        f"/v1/runs/{run_id}/chunks/0/approve",
        headers=h,
        json=ChunkApprovalRequest(
            payload_digest=c0["payload_digest"],
            base_revision=c0["base_revision"],
            nonce="nonce-timeout-001",
        ).model_dump(),
    )
    assert out.status_code == 200
    assert out.json()["write_receipt"]["state"] == "reconciliation_required"
    assert out.json()["run"]["status"] == "RECONCILIATION_REQUIRED"

    # Reconciliation worker resolves uncertain mutation via readback check (never blind retry).
    recon = ReconciliationWorker(svc.db, adapter)
    settled = recon.reconcile_all("org-1")
    assert len(settled) == 1
    assert settled[0]["state"] == "conflict"
    with svc.db.Session() as s:
        assert s.query(MutationRecord).one().state == "conflict"



def test_mask_geometry_survives_proposal_review_cvat_writeback_and_readback(tmp_path: Path):
    client, svc, worker, adapter, tok = _setup(tmp_path)
    h = {"Authorization": f"Bearer {tok}"}

    req = RunCreateRequest(
        project_id="proj-1",
        task_id=100,
        job_id=200,
        frame_start=0,
        frame_end=1,
        command_text="Annotate the visible part on these frames.",
        classes=["part"],
        chunk_frames=2,
        idempotency_key="e2e-mask-writeback-001",
    )
    created = client.post("/v1/runs", headers=h, json=req.model_dump(mode="json"))
    assert created.status_code == 202
    run_id = created.json()["run_id"]

    def propose_mask(image: np.ndarray, frame: int, ctx: dict) -> list[dict]:
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[20 + frame : 45 + frame, 30 + frame : 60 + frame] = True
        return [{
            "label": "part",
            "mask": mask,
            "box": [30 + frame, 20 + frame, 60 + frame, 45 + frame],
            "score": 0.94,
            "decision": "review",
            "model_id": "test-sam-mask",
            "model_version": "v1",
            "provenance": "local_model",
            "reasons": ["mask-proposal"],
        }]

    mask_worker = InferenceWorker(
        svc.db,
        svc.queue,
        svc.events,
        adapter,
        propose_mask,
    )
    assert mask_worker.process_one() is True

    run = client.get(f"/v1/runs/{run_id}", headers=h).json()
    assert run["status"] == "CHUNK_REVIEW"
    assert len(run["chunks"]) == 1
    proposals = run["chunks"][0]["proposals"]
    assert len(proposals) == 2
    assert all(item["geometry_json"]["type"] == "mask" for item in proposals)
    assert proposals[0]["track_id"] == proposals[1]["track_id"]
    assert all(len(item["geometry_json"]["points"]) > 4 for item in proposals)

    chunk = run["chunks"][0]
    approval = client.post(
        f"/v1/runs/{run_id}/chunks/0/approve",
        headers=h,
        json=ChunkApprovalRequest(
            payload_digest=chunk["payload_digest"],
            base_revision=chunk["base_revision"],
            nonce="nonce-mask-approve-001",
        ).model_dump(),
    )
    assert approval.status_code == 200
    result = approval.json()
    assert result["write_receipt"]["state"] == "verified"
    assert result["readback"]["matched"] is True

    annotation_rows = [
        row for frame in range(2)
        for row in adapter.read_annotations(100, frame)
        if row["attributes"].get("run_id") == run_id
    ]
    assert len(annotation_rows) == 2
    assert all(row["type"] == "mask" for row in annotation_rows)
    assert all(row["points"][-4:] for row in annotation_rows)
    assert annotation_rows[0]["attributes"]["track_id"] == annotation_rows[1]["attributes"]["track_id"]


def test_pixel_mask_track_identity_is_checkpointed_across_chunks(tmp_path: Path):
    client, svc, worker, adapter, tok = _setup(tmp_path)
    headers = {"Authorization": f"Bearer {tok}"}
    request = RunCreateRequest(
        project_id="proj-1",
        task_id=100,
        job_id=200,
        frame_start=0,
        frame_end=1,
        command_text="Annotate the visible part across these frames.",
        classes=["part"],
        chunk_frames=1,
        idempotency_key="e2e-mask-track-checkpoint-001",
    )
    response = client.post("/v1/runs", headers=headers, json=request.model_dump(mode="json"))
    assert response.status_code == 202
    run_id = response.json()["run_id"]

    def propose_mask(image: np.ndarray, frame: int, ctx: dict) -> list[dict]:
        mask = np.zeros(image.shape[:2], dtype=bool)
        # The object shifts slightly; the mask overlap stays high while geometry is pixel-based.
        mask[20 + frame : 45 + frame, 30 + frame : 60 + frame] = True
        return [{
            "label": "part",
            "mask": mask,
            "box": [30 + frame, 20 + frame, 60 + frame, 45 + frame],
            "score": 0.94,
            "decision": "review",
            "model_id": "test-sam-mask",
            "model_version": "v1",
            "provenance": "local_model",
            "reasons": ["mask-proposal"],
        }]

    mask_worker = InferenceWorker(
        svc.db, svc.queue, svc.events, adapter, propose_mask
    )
    assert mask_worker.process_one() is True

    run = client.get(f"/v1/runs/{run_id}", headers=headers).json()
    assert run["status"] == "CHUNK_REVIEW"
    assert len(run["chunks"]) == 2
    first = run["chunks"][0]["proposals"][0]
    second = run["chunks"][1]["proposals"][0]
    assert first["geometry_json"]["type"] == "mask"
    assert second["geometry_json"]["type"] == "mask"
    assert first["track_id"] == second["track_id"]

    with svc.db.Session() as session:
        from cvat_harness.server.db import RunChunk
        persisted = session.query(RunChunk).filter(
            RunChunk.run_id == run_id,
            RunChunk.chunk_index == 0,
        ).one()
        tail = persisted.checkpoint_json["tail_tracks"][0]
        assert tail["track_id"] == first["track_id"]
        assert tail["mask_points"]
        assert tail["mask_shape"] == [100, 120]
        assert tail["frame"] == 0


def test_pixel_mask_track_identity_is_checkpointed_across_chunks(tmp_path: Path):
    client, svc, worker, adapter, tok = _setup(tmp_path)
    headers = {"Authorization": f"Bearer {tok}"}
    request = RunCreateRequest(
        project_id="proj-1",
        task_id=100,
        job_id=200,
        frame_start=0,
        frame_end=1,
        command_text="Annotate the visible part across these frames.",
        classes=["part"],
        chunk_frames=1,
        idempotency_key="e2e-mask-track-checkpoint-001",
    )
    response = client.post("/v1/runs", headers=headers, json=request.model_dump(mode="json"))
    assert response.status_code == 202
    run_id = response.json()["run_id"]

    def propose_mask(image: np.ndarray, frame: int, ctx: dict) -> list[dict]:
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[20 + frame : 45 + frame, 30 + frame : 60 + frame] = True
        return [{
            "label": "part",
            "mask": mask,
            "box": [30 + frame, 20 + frame, 60 + frame, 45 + frame],
            "score": 0.94,
            "decision": "review",
            "model_id": "test-sam-mask",
            "model_version": "v1",
            "provenance": "local_model",
            "reasons": ["mask-proposal"],
        }]

    mask_worker = InferenceWorker(
        svc.db, svc.queue, svc.events, adapter, propose_mask
    )
    assert mask_worker.process_one() is True

    run = client.get(f"/v1/runs/{run_id}", headers=headers).json()
    assert run["status"] == "CHUNK_REVIEW"
    assert len(run["chunks"]) == 2
    first = run["chunks"][0]["proposals"][0]
    second = run["chunks"][1]["proposals"][0]
    assert first["geometry_json"]["type"] == "mask"
    assert second["geometry_json"]["type"] == "mask"
    assert first["track_id"] == second["track_id"]

    with svc.db.Session() as session:
        from cvat_harness.server.db import RunChunk
        persisted = session.query(RunChunk).filter(
            RunChunk.run_id == run_id,
            RunChunk.chunk_index == 0,
        ).one()
        tail = persisted.checkpoint_json["tail_tracks"][0]
        assert tail["track_id"] == first["track_id"]
        assert tail["mask_points"]
        assert tail["mask_shape"] == [100, 120]
        assert tail["frame"] == 0
