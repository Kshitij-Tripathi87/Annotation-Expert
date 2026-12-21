"""Phase 1 — Safety & Governance Hardening verification suite.

Covers all Phase 1 DoD items from engineering_requirements_and_plan.md:
1. Dual-factor confirmation ring (scope + digest + revision + expiry <= 300s) on API & desktop.
2. Persistent QuarantineRecord + loss-aware conversion ledger.
3. Server-side LicensePolicyError enforcement blocking non-commercial & unknown tiers.
4. Runtime deployment_policy.allow_cloud_voice gate (server & desktop).
5. Versioned Admin-only Guideline promotion (draft -> active -> superseded -> rollback) + audit diff.
6. Alembic migration 0003 upgrade/downgrade integrity.
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import io
import os
import secrets
import time
import types
import wave

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from PySide6.QtWidgets import QApplication
from sqlalchemy import inspect as sa_inspect

from cvat_harness.cvat_adapter import MockCVAT
from cvat_harness.agent.glow_hud import GlowHud
from cvat_harness.agent.sarvam_voice import SarvamConversationBrain
from cvat_harness.agent.tts import SilentTts
from cvat_harness.datasets.validators import LicensePolicyError, assert_license_allowed
from cvat_harness.desktop.local_screen_agent import ForegroundWindowInfo, LocalScreenAgent
from cvat_harness.desktop.user_settings import LocalAgentSettings, PrivacySettings, UserSettings, VoiceSettings
from cvat_harness.server.app import create_hosted_app
from cvat_harness.server.auth import Principal, TokenAuthenticator
from cvat_harness.server.contracts import (
    ChunkApprovalRequest,
    Role,
    RunCreateRequest,
    is_strict_affirmative_phrase,
)
from cvat_harness.server.db import (
    ApprovalChallengeRecord,
    AuditRecord,
    CvatJobRecord,
    Organization,
    Project,
    SaaSDatabase,
)
from cvat_harness.server.model_registry import ModelRegistry
from cvat_harness.server.object_store import LocalObjectStore
from cvat_harness.server.queue import InMemoryWorkQueue
from cvat_harness.server.run_service import build_hosted_service
from cvat_harness.server.secrets import EnvSecretProvider
from cvat_harness.server.tool_dispatcher import SpecialistRole, ToolExecutionContext
from cvat_harness.server.voice import (
    is_cloud_voice_allowed,
    sarvam_bulbul_artifact,
    sarvam_saaras_artifact,
)
from cvat_harness.workers.inference_worker import InferenceWorker


def _simple_propose(_image, _frame_idx, _ctx_info):
    return [{"label": "car", "box": [12, 12, 42, 42], "score": 0.9, "decision": "accept", "track_id": "t1"}]


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (120, 80, 40)).save(buf, format="PNG")
    return buf.getvalue()


def _wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(np.zeros(1600, dtype="<i2").tobytes())
    return buf.getvalue()


def _build_env(tmp_path, *, deployment_policy: dict | None = None):
    db = SaaSDatabase(f"sqlite:///{tmp_path / 'p1.db'}")
    db.create_all()
    with db.Session.begin() as s:
        s.add(Organization(id="org-1", name="Defense Pilot", deployment_policy=deployment_policy or {}))
        s.add(Project(id="proj-1", organization_id="org-1", name="Thermal ISR", cvat_project_id=7))
        s.add(
            CvatJobRecord(
                id="job-nc",
                organization_id="org-1",
                project_id="proj-1",
                task_id=100,
                job_id=200,
                display_name="Non-commercial tank sample",
                frame_start=0,
                frame_end=2,
                license_tier="non_commercial_eval",
                writable_canary=True,
                enabled=True,
            )
        )
        s.add(
            CvatJobRecord(
                id="job-cc",
                organization_id="org-1",
                project_id="proj-1",
                task_id=101,
                job_id=201,
                display_name="Commercial HIT-UAV",
                frame_start=0,
                frame_end=2,
                license_tier="permissive_commercial",
                writable_canary=True,
                enabled=True,
            )
        )

    adapter = MockCVAT()
    frames = [np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(3)]
    adapter.add_task(task_id=100, frames=frames)
    adapter.add_task(task_id=101, frames=frames)

    auth = TokenAuthenticator()
    annotator = Principal(user_id="u-ann", organization_id="org-1", role=Role.ANNOTATOR, project_ids=frozenset({"proj-1"}))
    reviewer = Principal(user_id="u-rev", organization_id="org-1", role=Role.REVIEWER, project_ids=frozenset({"proj-1"}))
    admin = Principal(user_id="u-adm", organization_id="org-1", role=Role.ADMIN, project_ids=frozenset({"proj-1"}))
    tok_ann, tok_rev, tok_adm = (
        secrets.token_urlsafe(24),
        secrets.token_urlsafe(24),
        secrets.token_urlsafe(24),
    )
    auth.register(tok_ann, annotator)
    auth.register(tok_rev, reviewer)
    auth.register(tok_adm, admin)

    registry = ModelRegistry()
    registry.register(sarvam_saaras_artifact())
    registry.register(sarvam_bulbul_artifact())
    secret_provider = EnvSecretProvider({"SARVAM_API_KEY": "unused-test-placeholder"})
    queue = InMemoryWorkQueue()
    service = build_hosted_service(
        db=db,
        auth=auth,
        queue=queue,
        object_store=LocalObjectStore(tmp_path / "obj"),
        model_registry=registry,
        secrets=secret_provider,
        adapter=adapter,
    )
    client = TestClient(create_hosted_app(service))
    worker = InferenceWorker(db, queue, service.events, adapter, _simple_propose)
    return {
        "client": client,
        "service": service,
        "db": db,
        "adapter": adapter,
        "worker": worker,
        "h_ann": {"Authorization": f"Bearer {tok_ann}"},
        "h_rev": {"Authorization": f"Bearer {tok_rev}"},
        "h_adm": {"Authorization": f"Bearer {tok_adm}"},
        "annotator": annotator,
    }


def test_dual_factor_confirmation_backend_gates(tmp_path):
    env = _build_env(tmp_path)
    client, h_ann, adapter = env["client"], env["h_ann"], env["adapter"]

    assert is_strict_affirmative_phrase("Confirm") is True
    assert is_strict_affirmative_phrase("Yes, confirm write.") is True
    assert is_strict_affirmative_phrase("Looks good, approve") is True
    assert is_strict_affirmative_phrase("don't confirm") is False
    assert is_strict_affirmative_phrase("maybe later") is False
    assert is_strict_affirmative_phrase("confirm or cancel") is False

    # Create a run and process one chunk into chunk_review.
    cr = client.post(
        "/v1/runs",
        headers=h_ann,
        json=RunCreateRequest(
            project_id="proj-1",
            task_id=101,
            job_id=201,
            frame_start=0,
            frame_end=1,
            command_text="Track this target",
            classes=["car"],
            chunk_frames=5,
            idempotency_key="phase1-confirm-0001",
            selection={"x1": 10, "y1": 10, "x2": 40, "y2": 40, "frame": 0, "image_width": 100, "image_height": 100},
        ).model_dump(),
    )
    assert cr.status_code == 202
    run_id = cr.json()["run_id"]
    assert env["worker"].process_one() is True

    # Issue server challenge (TTL > 300 rejected by Pydantic).
    bad_ttl = client.post(f"/v1/runs/{run_id}/chunks/0/challenge", headers=h_ann, json={"ttl_seconds": 301})
    assert bad_ttl.status_code == 422

    ch = client.post(f"/v1/runs/{run_id}/chunks/0/challenge", headers=h_ann, json={"ttl_seconds": 120})
    assert ch.status_code == 200
    chal = ch.json()
    assert chal["scope"]["task_id"] == 101
    assert chal["ttl_seconds"] == 120

    # 1. Verbal-only rejected.
    r_vo = client.post(
        f"/v1/runs/{run_id}/chunks/0/approve",
        headers=h_ann,
        json=ChunkApprovalRequest(
            payload_digest=chal["payload_digest"],
            base_revision=chal["base_revision"],
            nonce=chal["nonce"],
            confirmation_method="verbal_only",
            on_screen_reviewed=True,
            verbal_phrase="confirm",
        ).model_dump(),
    )
    assert r_vo.status_code == 409
    assert len(adapter.tasks[101]["annotations"]) == 0

    # 2. Missing on-screen review rejected.
    r_ns = client.post(
        f"/v1/runs/{run_id}/chunks/0/approve",
        headers=h_ann,
        json=ChunkApprovalRequest(
            payload_digest=chal["payload_digest"],
            base_revision=chal["base_revision"],
            nonce=chal["nonce"],
            confirmation_method="click",
            on_screen_reviewed=False,
        ).model_dump(),
    )
    assert r_ns.status_code == 409

    # 3. Ambiguous verbal phrase rejected.
    r_amb = client.post(
        f"/v1/runs/{run_id}/chunks/0/approve",
        headers=h_ann,
        json=ChunkApprovalRequest(
            payload_digest=chal["payload_digest"],
            base_revision=chal["base_revision"],
            nonce=chal["nonce"],
            confirmation_method="dual_factor_verbal",
            on_screen_reviewed=True,
            verbal_phrase="maybe wait",
        ).model_dump(),
    )
    assert r_amb.status_code == 409

    # 4. Expired explicit timestamp rejected.
    past = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=5)).isoformat()
    r_exp = client.post(
        f"/v1/runs/{run_id}/chunks/0/approve",
        headers=h_ann,
        json=ChunkApprovalRequest(
            payload_digest=chal["payload_digest"],
            base_revision=chal["base_revision"],
            nonce=chal["nonce"],
            confirmation_method="dual_factor_verbal",
            on_screen_reviewed=True,
            verbal_phrase="confirm",
            expires_at=past,
        ).model_dump(),
    )
    assert r_exp.status_code == 409

    # 5. Backdated server challenge rejected.
    ch_exp = client.post(f"/v1/runs/{run_id}/chunks/0/challenge", headers=h_ann, json={"ttl_seconds": 60}).json()
    with env["db"].Session.begin() as s:
        rec = s.query(ApprovalChallengeRecord).filter_by(nonce=ch_exp["nonce"]).one()
        rec.expires_at = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=10)
    r_ch_exp = client.post(
        f"/v1/runs/{run_id}/chunks/0/approve",
        headers=h_ann,
        json=ChunkApprovalRequest(
            payload_digest=ch_exp["payload_digest"],
            base_revision=ch_exp["base_revision"],
            nonce=ch_exp["nonce"],
            confirmation_method="dual_factor_verbal",
            verbal_phrase="confirm",
        ).model_dump(),
    )
    assert r_ch_exp.status_code == 409
    assert len(adapter.tasks[101]["annotations"]) == 0

    # 6. Revision change after issuing challenge invalidates approval.
    ch_rev = client.post(f"/v1/runs/{run_id}/chunks/0/challenge", headers=h_ann, json={"ttl_seconds": 120}).json()
    adapter.create_draft_shapes(
        101,
        [{"frame": 0, "label": "car", "type": "rectangle", "points": [1, 1, 8, 8], "attributes": {"source": "human"}}],
    )
    r_stale = client.post(
        f"/v1/runs/{run_id}/chunks/0/approve",
        headers=h_ann,
        json=ChunkApprovalRequest(
            payload_digest=ch_rev["payload_digest"],
            base_revision=ch_rev["base_revision"],
            nonce=ch_rev["nonce"],
            confirmation_method="click",
        ).model_dump(),
    )
    assert r_stale.status_code == 409

    # 7. Fresh dual-factor verbal confirmation against active challenge writes, reads back, and consumes nonce.
    ch_ok = client.post(f"/v1/runs/{run_id}/chunks/0/challenge", headers=h_ann, json={"ttl_seconds": 120}).json()
    ok = client.post(
        f"/v1/runs/{run_id}/chunks/0/approve",
        headers=h_ann,
        json=ChunkApprovalRequest(
            payload_digest=ch_ok["payload_digest"],
            base_revision=ch_ok["base_revision"],
            nonce=ch_ok["nonce"],
            confirmation_method="dual_factor_verbal",
            on_screen_reviewed=True,
            verbal_phrase="Yes, confirm write.",
        ).model_dump(),
    )
    assert ok.status_code == 200
    assert ok.json()["write_receipt"]["state"] == "verified"

    replay = client.post(
        f"/v1/runs/{run_id}/chunks/0/approve",
        headers=h_ann,
        json=ChunkApprovalRequest(
            payload_digest=ch_ok["payload_digest"],
            base_revision=ch_ok["base_revision"],
            nonce=ch_ok["nonce"],
            confirmation_method="dual_factor_verbal",
            on_screen_reviewed=True,
            verbal_phrase="Yes, confirm write.",
        ).model_dump(),
    )
    assert replay.status_code == 409


def test_quarantine_ledger_and_loss_aware_conversion(tmp_path):
    env = _build_env(tmp_path)
    client, h_ann, h_rev = env["client"], env["h_ann"], env["h_rev"]

    # 1. Unknown extension quarantined.
    raw_bad = b"mystery-binary-sensor-blob"
    r1 = client.post(
        "/v1/datasets/ingest-check",
        headers=h_ann,
        json={
            "project_id": "proj-1",
            "filename": "radar_dump.xyz",
            "content_base64": base64.b64encode(raw_bad).decode("ascii"),
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "quarantined"
    assert d1["reason_code"] == "unsupported_format"
    assert d1["file_sha256"] == hashlib.sha256(raw_bad).hexdigest()
    assert d1["quarantine_id"]

    # 2. Malformed PCD quarantined.
    r2 = client.post(
        "/v1/datasets/ingest-check",
        headers=h_ann,
        json={
            "project_id": "proj-1",
            "filename": "broken.pcd",
            "content_base64": base64.b64encode(b"not a valid pcd").decode("ascii"),
        },
    )
    assert r2.status_code == 200
    assert r2.json()["status"] == "quarantined"
    assert r2.json()["reason_code"] == "malformed_pcd"

    # 3. ASCII float64 PCD with NaN -> converted_with_loss recorded persistently.
    ascii_pcd = (
        "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z intensity\nSIZE 8 8 8 8\n"
        "TYPE F F F F\nCOUNT 1 1 1 1\nWIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\n"
        "1.0 2.0 3.0 128.0\n"
        "nan 2.0 3.0 50.0\n"
    ).encode("ascii")
    r3 = client.post(
        "/v1/datasets/ingest-check",
        headers=h_ann,
        json={
            "project_id": "proj-1",
            "filename": "scan.pcd",
            "content_base64": base64.b64encode(ascii_pcd).decode("ascii"),
        },
    )
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["status"] == "converted_with_loss"
    assert "converted_ascii_to_binary" in d3["conversion_losses"]
    assert "stripped_non_finite_points:1" in d3["conversion_losses"]

    # 4. Valid PNG -> ok (no quarantine record created).
    r4 = client.post(
        "/v1/datasets/ingest-check",
        headers=h_ann,
        json={
            "project_id": "proj-1",
            "filename": "frame.png",
            "content_base64": base64.b64encode(_png_bytes()).decode("ascii"),
        },
    )
    assert r4.status_code == 200
    assert r4.json()["status"] == "ok"
    assert r4.json()["quarantine_id"] is None

    # Annotator cannot view full quarantine ledger (Reviewer+ required).
    assert client.get("/v1/quarantine", headers=h_ann).status_code == 403
    ledger = client.get("/v1/quarantine", headers=h_rev)
    assert ledger.status_code == 200
    assert len(ledger.json()) == 3


def test_license_policy_enforcement(tmp_path):
    # Unknown tier raises LicensePolicyError (not raw ValueError).
    try:
        assert_license_allowed("unknown", commercial_target=True)
    except LicensePolicyError:
        pass
    else:
        raise AssertionError("Expected LicensePolicyError for 'unknown'")

    env = _build_env(tmp_path)
    client, h_ann = env["client"], env["h_ann"]

    blocked = client.post(
        "/v1/datasets/export-policy-check",
        headers=h_ann,
        json={"project_id": "proj-1", "job_db_id": "job-nc", "commercial_target": True},
    )
    assert blocked.status_code == 403

    blocked_unk = client.post(
        "/v1/datasets/export-policy-check",
        headers=h_ann,
        json={"project_id": "proj-1", "license_tier": "unknown", "commercial_target": True},
    )
    assert blocked_unk.status_code == 403

    allowed = client.post(
        "/v1/datasets/export-policy-check",
        headers=h_ann,
        json={"project_id": "proj-1", "job_db_id": "job-cc", "commercial_target": True},
    )
    assert allowed.status_code == 200
    assert allowed.json()["allowed"] is True

    # Commercial run against non-commercial job is blocked with 403.
    blocked_run = client.post(
        "/v1/runs",
        headers=h_ann,
        json=RunCreateRequest(
            project_id="proj-1",
            task_id=100,
            job_id=200,
            frame_start=0,
            frame_end=1,
            command_text="Annotate tanks",
            classes=["tank"],
            commercial_target=True,
            idempotency_key="phase1-lic-block-01",
        ).model_dump(),
    )
    assert blocked_run.status_code == 403

    with env["db"].Session() as s:
        actions = [r.action for r in s.query(AuditRecord).all()]
        assert "license_policy_blocked" in actions


def test_cloud_voice_deployment_policy_gate(tmp_path):
    assert is_cloud_voice_allowed({}) is True
    assert is_cloud_voice_allowed({"allow_cloud_voice": False}) is False
    assert is_cloud_voice_allowed({"deployment_profile": "on_prem"}) is False
    assert is_cloud_voice_allowed({"deployment_profile": "on_prem", "allow_cloud_voice": True}) is True

    env = _build_env(tmp_path, deployment_policy={"allow_cloud_voice": False})
    client, h_ann = env["client"], env["h_ann"]

    st = client.get("/v1/voice/status", headers=h_ann)
    assert st.status_code == 200
    assert st.json()["available"] is False
    assert st.json()["cloud_voice_blocked"] is True

    tr = client.post(
        "/v1/voice/transcribe",
        headers={**h_ann, "Content-Type": "audio/wav"},
        content=_wav_bytes(),
    )
    assert tr.status_code == 403

    sp = client.post(
        "/v1/voice/speak",
        headers=h_ann,
        json={"text": "Hello", "language_code": "en-IN"},
    )
    assert sp.status_code == 403

    with env["db"].Session() as s:
        assert s.query(AuditRecord).filter_by(action="cloud_voice_blocked").count() == 2


def test_versioned_admin_guideline_promotion_and_rollback(tmp_path):
    env = _build_env(tmp_path)
    client, h_ann, h_rev, h_adm = env["client"], env["h_ann"], env["h_rev"], env["h_adm"]
    disp = env["service"].dispatcher
    ctx = ToolExecutionContext(organization_id="org-1", project_id="proj-1", run_id="r-gl", trace_id="t-gl")

    # 1. Annotator creates draft v1; inference must NOT see draft.
    g1 = client.post(
        "/v1/guidelines",
        headers=h_ann,
        json={"project_id": "proj-1", "class_name": "tank", "text": "Label visible hull only."},
    )
    assert g1.status_code == 201
    v1 = g1.json()
    assert v1["version"] == 1 and v1["status"] == "draft"
    out0 = disp.dispatch(
        tool_name="retrieve_exemplars",
        raw_args={"class_name": "tank", "limit": 5},
        caller_role=SpecialistRole.ANNOTATION,
        ctx=ctx,
        principal=env["annotator"],
    )
    assert out0.output["guidelines"] == []

    # 2. Annotator & Reviewer cannot promote (ADMIN only).
    assert client.post(f"/v1/guidelines/{v1['id']}/promote", headers=h_ann).status_code == 403
    assert client.post(f"/v1/guidelines/{v1['id']}/promote", headers=h_rev).status_code == 403

    # 3. Admin promotes v1 -> active.
    p1 = client.post(f"/v1/guidelines/{v1['id']}/promote", headers=h_adm)
    assert p1.status_code == 200
    assert p1.json()["status"] == "active"

    # 4. Annotator drafts v2 in same lineage; active stays v1.
    g2 = client.post(
        "/v1/guidelines",
        headers=h_ann,
        json={
            "project_id": "proj-1",
            "class_name": "tank",
            "lineage_id": v1["lineage_id"],
            "text": "Label visible hull plus gun barrel when unoccluded.",
        },
    )
    assert g2.status_code == 201
    v2 = g2.json()
    assert v2["version"] == 2 and v2["status"] == "draft"
    out1 = disp.dispatch(
        tool_name="retrieve_exemplars",
        raw_args={"class_name": "tank", "limit": 5},
        caller_role=SpecialistRole.ANNOTATION,
        ctx=ctx,
        principal=env["annotator"],
    )
    assert [g["version"] for g in out1.output["guidelines"]] == [1]

    # 5. Admin promotes v2 -> v1 superseded, diff recorded.
    p2 = client.post(f"/v1/guidelines/{v2['id']}/promote", headers=h_adm)
    assert p2.status_code == 200
    assert p2.json()["status"] == "active"
    assert p2.json()["previous_version_id"] == v1["id"]
    assert "gun barrel" in p2.json()["diff_summary"]

    # 6. Admin rolls back v2 -> v1 restored as active.
    assert client.post(f"/v1/guidelines/{v2['id']}/rollback", headers=h_ann).status_code == 403
    rb = client.post(f"/v1/guidelines/{v2['id']}/rollback", headers=h_adm)
    assert rb.status_code == 200
    assert rb.json()["rolled_back"]["status"] == "rolled_back"
    assert rb.json()["restored_active"]["id"] == v1["id"]
    assert rb.json()["restored_active"]["status"] == "active"

    out2 = disp.dispatch(
        tool_name="retrieve_exemplars",
        raw_args={"class_name": "tank", "limit": 5},
        caller_role=SpecialistRole.ANNOTATION,
        ctx=ctx,
        principal=env["annotator"],
    )
    assert [g["version"] for g in out2.output["guidelines"]] == [1]


def test_desktop_dual_factor_ring_and_cloud_voice_block():
    _ = QApplication.instance() or QApplication([])
    gh = GlowHud(corner="center", exclude_from_capture=False)
    tts = SilentTts()
    calls = []

    fake_client = types.SimpleNamespace(
        chat=types.SimpleNamespace(
            completions=lambda **_kw: calls.append("cloud_chat")
            or types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="Cloud reply"))]
            )
        )
    )
    settings = UserSettings(
        voice=VoiceSettings(provider="sarvam", sarvam_chat_enabled=True, tts_enabled=True),
        privacy=PrivacySettings(allow_cloud_voice=False),
        # Confirmation-ring path requires a non-observe-only mode; observe_only
        # refuses actions before the ring (see test_glow_hud_and_local_agent).
        local_agent=LocalAgentSettings(mode="assist_overlay"),
    )
    agent = LocalScreenAgent(
        settings,
        gh,
        tts=tts,
        chat_brain=SarvamConversationBrain(client_factory=lambda: fake_client),
        screen_grabber=lambda: np.full((64, 80, 3), 100, dtype=np.uint8),
        window_reader=lambda: ForegroundWindowInfo(title="CVAT HIT-UAV", process_name="msedge.exe"),
        persist_settings=False,
    )

    # Cloud voice brain must NOT be invoked when privacy.allow_cloud_voice is False.
    # HUD label is "<mode> · <voice source>"; cloud voice blocked => LOCAL.
    assert gh._source_label == "OVERLAY · LOCAL"
    agent.analyze_screen("What is on screen?")
    assert calls == []

    # Bare verbal "confirm" with NO active ring must be rejected.
    agent.handle_transcript("Confirm")
    assert gh.state == "error"
    assert agent._last_confirmation_method is None

    # Action request shows ring with scope, sha, rev, and countdown.
    agent.handle_transcript("Segment visible targets")
    assert gh.state == "confirm"
    meta = gh._lbl_meta.text()
    assert "sha:" in meta and "rev:" in meta and "s left" in meta
    assert not gh.grab().isNull()

    # Expired challenge rejects verbal "confirm".
    old = agent._pending_challenge
    agent._pending_challenge = type(old)(
        nonce=old.nonce,
        command=old.command,
        scope_label=old.scope_label,
        payload_digest=old.payload_digest,
        base_revision=old.base_revision,
        expires_at_mono=time.monotonic() - 1.0,
        ttl_seconds=old.ttl_seconds,
    )
    agent.handle_transcript("Yes, confirm")
    assert gh.state == "error"
    assert agent._last_confirmation_method is None


def test_alembic_migration_0003_roundtrip(tmp_path):
    alembic_mod = pytest.importorskip("alembic")
    from alembic import command
    from alembic.config import Config

    _ = alembic_mod
    cfg = Config("alembic.ini")
    db_url = f"sqlite:///{tmp_path / 'mig.db'}"
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")
    db = SaaSDatabase(db_url)
    insp = sa_inspect(db.engine)
    tables = set(insp.get_table_names())
    assert "pvh_quarantine" in tables
    assert "pvh_approval_challenge" in tables
    assert "confirmation_method" in {c["name"] for c in insp.get_columns("pvh_approval")}
    assert "lineage_id" in {c["name"] for c in insp.get_columns("pvh_guideline")}
    command.downgrade(cfg, "0002_api_tokens_and_job_meta")
    insp2 = sa_inspect(db.engine)
    assert "pvh_quarantine" not in set(insp2.get_table_names())
    command.upgrade(cfg, "head")
