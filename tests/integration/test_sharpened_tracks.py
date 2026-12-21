"""Verification tests for Track 1 (local screen segmentation + TTS error hook) and Track 2 (real /ready + detector/segmenter)."""
from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import httpx
import numpy as np
from PySide6.QtCore import QRect
from PySide6.QtWidgets import QApplication
from starlette.testclient import TestClient

from cvat_harness.agent.glow_hud import GlowHud
from cvat_harness.agent.sarvam_voice import SarvamVoiceTts
from cvat_harness.agent.screen_proposer import propose_salient_regions
from cvat_harness.agent.tts import SilentTts
from cvat_harness.agent.ui import Overlay
from cvat_harness.backends.vision_tools import VisionBackendTools
from cvat_harness.cvat_adapter import MockCVAT
from cvat_harness.desktop.local_screen_agent import ForegroundWindowInfo, LocalScreenAgent
from cvat_harness.desktop.user_settings import LocalAgentSettings, UserSettings, VoiceSettings
from cvat_harness.server.app import create_hosted_app
from cvat_harness.server.auth import Principal, TokenAuthenticator
from cvat_harness.server.contracts import ModelRole, Role
from cvat_harness.server.db import Organization, Project, SaaSDatabase
from cvat_harness.server.model_gateway import ModelGateway
from cvat_harness.server.model_registry import ModelArtifact, ModelRegistry
from cvat_harness.server.object_store import LocalObjectStore
from cvat_harness.server.queue import InMemoryWorkQueue
from cvat_harness.server.run_service import build_hosted_service
from cvat_harness.server.secrets import EnvSecretProvider
from cvat_harness.server.tool_dispatcher import SpecialistRole, ToolExecutionContext
from cvat_harness.types import RawCandidate


def test_track1_salient_screen_segmentation_overlay_confirm_clear_and_tts_error():
    app = QApplication.instance() or QApplication([])
    ir = np.full((180, 240, 3), 50, dtype=np.uint8)
    ir[30:70, 35:85] = 235
    ir[110:145, 145:195] = 240

    regions, stats = propose_salient_regions(ir, min_area=100)
    assert len(regions) == 2
    assert stats["modality"] == "thermal_ir"
    assert all(r["provenance"] == "deterministic_salience" and r["decision"] == "review" for r in regions)
    assert all(r["mask"]["encoding"] == "row-major-background-first-v1" for r in regions)

    gh = GlowHud(corner="center", exclude_from_capture=False)
    ov = Overlay(QRect(0, 0, 240, 180))
    tts = SilentTts()
    agent = LocalScreenAgent(
        UserSettings(
            voice=VoiceSettings(tts_enabled=True),
            local_agent=LocalAgentSettings(mode="assist_overlay"),
        ),
        gh,
        overlay=ov,
        tts=tts,
        screen_grabber=lambda: ir,
        window_reader=lambda: ForegroundWindowInfo(title="HIT-UAV Thermal — CVAT", process_name="msedge.exe"),
        persist_settings=False,
    )
    # Action command stops at confirm ring; overlay stays empty until confirmed.
    agent.handle_transcript("Segment visible targets on screen")
    assert gh.state == "confirm"
    assert ov.shapes == []

    # Confirm executes deterministic segmentation and paints overlay.
    agent.confirm_pending_action()
    for _ in range(50):
        app.processEvents()
        if ov.shapes:
            break
        time.sleep(0.02)
    assert len(ov.shapes) == 2
    assert any("not a trained detector" in s for s in tts.spoken)

    # Clear overlay removes painted regions immediately.
    agent.handle_transcript("Clear overlay")
    assert ov.shapes == []

    # SarvamVoiceTts surfaces playback/synthesis errors instead of swallowing silently.
    errs: list[str] = []

    def _boom():
        raise RuntimeError("network offline")

    s_tts = SarvamVoiceTts(client_factory=_boom)
    s_tts.speak("Hello", on_error=errs.append)
    for _ in range(50):
        if errs:
            break
        time.sleep(0.02)
    assert errs and "network offline" in errs[0]


def test_track2_real_ready_probe_and_detector_segmenter_wiring(tmp_path: Path):
    db = SaaSDatabase(f"sqlite:///{tmp_path / 't2.db'}")
    db.create_all()
    with db.Session.begin() as s:
        s.add(Organization(id="org-1", name="Org 1"))
        s.add(Project(id="proj-1", organization_id="org-1", name="Proj 1"))

    adapter = MockCVAT()
    adapter.add_task(10, [np.zeros((100, 120, 3), dtype=np.uint8)], gold={0: [{"label": "car", "box": [10, 10, 50, 50]}]})

    def mock_detector(request: httpx.Request) -> httpx.Response:
        reply = {
            "boxes": [
                {"x_min": 0.1, "y_min": 0.2, "x_max": 0.5, "y_max": 0.6, "label": "car", "score": 0.92},
                {"x_min": -0.2, "y_min": 0.2, "x_max": 0.5, "y_max": 0.6, "label": "car", "score": 0.90},  # invalid -> dropped
                {"x_min": 0.1, "y_min": 0.2, "x_max": 0.5, "y_max": 0.6, "label": "dragon", "score": 0.90},  # disallowed -> dropped
            ]
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})

    class _FakeSegBackend:
        def segment_image(self, image, *, prompt, label):
            m = np.zeros(image.shape[:2], dtype=bool)
            m[15:45, 25:65] = True
            return [RawCandidate(mask=m, score=0.88, label=label, source="fake-sam")]

    reg = ModelRegistry()
    reg.register(
        ModelArtifact(
            model_id="det-vlm",
            version="v1",
            role=ModelRole.DETECTOR,
            sha256_digest="a" * 64,
            architecture="openai_compatible_vlm_boxes",
            modality="image_to_boxes",
            license="Apache-2.0",
            provenance="mock",
            endpoint_url="https://det.internal.example/v1",
            api_key_ref="env://DET_KEY",
            status="approved",
        )
    )
    sp = EnvSecretProvider({"DET_KEY": "k"})
    gw = ModelGateway(reg, secrets=sp, transport=httpx.MockTransport(mock_detector))
    tok = secrets.token_urlsafe(32)
    auth = TokenAuthenticator()
    principal = Principal("u-1", "org-1", Role.ANNOTATOR, frozenset({"proj-1"}))
    auth.register(tok, principal)
    seg_tools = VisionBackendTools(_FakeSegBackend(), model_id="sam3-test", model_version="v1")

    svc = build_hosted_service(
        db=db,
        auth=auth,
        queue=InMemoryWorkQueue(),
        object_store=LocalObjectStore(tmp_path / "obj"),
        model_registry=reg,
        secrets=sp,
        adapter=adapter,
        model_gateway=gw,
        segmenter_tools=seg_tools,
    )
    tc = TestClient(create_hosted_app(svc))

    # 1. Real /ready probe reports healthy DB + honest metadata.
    r_ok = tc.get("/ready")
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["ready"] is True and body["database_ok"] is True
    assert body["queue_backend"] == "InMemoryWorkQueue"
    assert body["auth_principals_loaded"] == 1
    assert body["models_registered"] == 1

    # 2. run_detector invokes ModelGateway and drops invalid/disallowed boxes.
    ctx = ToolExecutionContext(organization_id="org-1", project_id="proj-1", run_id="r-1", trace_id="t-1", task_id=10, job_id=20, frame=0)
    det_obs = svc.dispatcher.dispatch(
        tool_name="run_detector",
        raw_args={"task_id": 10, "frame_start": 0, "frame_end": 0, "classes": ["car"]},
        caller_role=SpecialistRole.ANNOTATION,
        ctx=ctx,
        principal=principal,
    )
    assert det_obs.status == "ok"
    assert len(det_obs.output["candidates"]) == 1
    assert det_obs.output["candidates"][0]["box"] == [12, 20, 60, 60]

    # 3. run_segmenter invokes injected VisionBackendTools cleanly.
    seg_obs = svc.dispatcher.dispatch(
        tool_name="run_segmenter",
        raw_args={"task_id": 10, "frame_start": 0, "frame_end": 0, "classes": ["car"]},
        caller_role=SpecialistRole.ANNOTATION,
        ctx=ctx,
        principal=principal,
    )
    assert seg_obs.status == "ok"
    assert seg_obs.output["provenance"] == "local_model"
    assert seg_obs.output["candidates"][0]["box"] == [25, 15, 65, 45]

    # 4. Broken DB engine makes /ready return 503 honestly.
    class _BrokenEngine:
        def connect(self):
            raise RuntimeError("db down")

    orig_engine = svc.db.engine
    svc.db.engine = _BrokenEngine()
    try:
        r_bad = tc.get("/ready")
        assert r_bad.status_code == 503
        assert r_bad.json()["ready"] is False
    finally:
        svc.db.engine = orig_engine
