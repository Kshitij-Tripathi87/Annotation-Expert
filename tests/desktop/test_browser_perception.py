"""Tests for cookie-free browser bridge, ApiTokenRecord hydration, /v1/perception/discover, and mask overlay."""
from __future__ import annotations

import hashlib
import os
import secrets
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QRect
from PySide6.QtWidgets import QApplication
from starlette.testclient import TestClient

from cvat_harness.agent.ui import Hud, Overlay
from cvat_harness.cvat_adapter import MockCVAT
from cvat_harness.desktop.api_client import HostedApiClient
from cvat_harness.desktop.browser_bridge import BrowserWindowInfo, detect_active_cvat_window, parse_cvat_url
from cvat_harness.desktop.controller import HostedHudController
from cvat_harness.desktop.settings import DesktopSettings
from cvat_harness.geometry import encode_mask_rle
from cvat_harness.server.app import create_hosted_app
from cvat_harness.server.asgi import build_app_from_env
from cvat_harness.server.auth import Principal, TokenAuthenticator
from cvat_harness.server.contracts import Role
from cvat_harness.server.db import ApiTokenRecord, CvatJobRecord, Organization, Project, SaaSDatabase
from cvat_harness.server.model_registry import ModelRegistry
from cvat_harness.server.object_store import LocalObjectStore
from cvat_harness.server.queue import InMemoryWorkQueue
from cvat_harness.server.run_service import build_hosted_service
from cvat_harness.server.secrets import EnvSecretProvider
from tests.desktop._transport import TestClientTransport


def test_parse_cvat_url_and_cookie_free_window_detection():
    origin, tid, jid, frame = parse_cvat_url("https://app.cvat.ai/tasks/2845121/jobs/4840523?frame=11&token=ignored")
    assert (origin, tid, jid, frame) == ("https://app.cvat.ai", 2845121, 4840523, 11)

    wins = [
        BrowserWindowInfo(1, "msedge.exe", "CVAT - Tasks", "https://app.cvat.ai/tasks", (0, 0, 1280, 720)),
        BrowserWindowInfo(2, "msedge.exe", "HIT-UAV · CVAT", "https://app.cvat.ai/tasks/101/jobs/201?frame=3", (10, 10, 1440, 900)),
    ]
    ctx = detect_active_cvat_window(lambda: wins)
    assert ctx is not None
    assert (ctx.task_id, ctx.job_id, ctx.frame) == (101, 201, 3)


def test_asgi_hydrates_persistent_api_token_records(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "asgi_auth.db"
    db_url = f"sqlite:///{db_file}"
    db = SaaSDatabase(db_url)
    db.create_all()
    raw_token = secrets.token_urlsafe(32)
    digest = hashlib.sha256(raw_token.encode("ascii")).hexdigest()
    with db.Session.begin() as s:
        s.add(Organization(id="org-d", name="Defense Org"))
        s.add(Project(id="proj-hit", organization_id="org-d", name="HIT-UAV"))
        s.add(
            CvatJobRecord(
                id="j-hit",
                organization_id="org-d",
                project_id="proj-hit",
                task_id=101,
                job_id=201,
                display_name="HIT-UAV Sample",
                task_kind="2d",
                modality="lwir_thermal",
                license_tier="permissive_commercial",
                writable_canary=False,
            )
        )
        s.add(
            ApiTokenRecord(
                token_digest=digest,
                user_id="annotator-d",
                organization_id="org-d",
                role="annotator",
                project_ids_json=["proj-hit"],
                subject="annotator-d",
            )
        )
    monkeypatch.setenv("PVH_DATABASE_URL", db_url)
    monkeypatch.setenv("PVH_OBJECT_DIR", str(tmp_path / "obj"))
    app = build_app_from_env()
    tc = TestClient(app)
    res = tc.get("/v1/jobs", headers={"Authorization": f"Bearer {raw_token}"})
    assert res.status_code == 200
    jobs = res.json()["jobs"]
    assert len(jobs) == 1
    assert jobs[0]["modality"] == "lwir_thermal"
    assert jobs[0]["license_tier"] == "permissive_commercial"


def test_perceive_environment_and_mask_overlay_render(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    db = SaaSDatabase(f"sqlite:///{tmp_path / 'perceive.db'}")
    db.create_all()
    with db.Session.begin() as s:
        s.add(Organization(id="org-1", name="Org"))
        s.add(Project(id="proj-1", organization_id="org-1", name="HIT-UAV"))
        s.add(
            CvatJobRecord(
                id="job-1",
                organization_id="org-1",
                project_id="proj-1",
                task_id=101,
                job_id=201,
                display_name="HIT-UAV Thermal Sample",
                frame_start=0,
                frame_end=1,
                task_kind="2d",
                modality="lwir_thermal",
                license_tier="permissive_commercial",
                writable_canary=False,
            )
        )
    adapter = MockCVAT()
    ir_frame = np.full((64, 80, 3), 85, dtype=np.uint8)
    ir_frame[18:42, 22:50] = 230
    adapter.add_task(101, [ir_frame, ir_frame], gold={0: [{"label": "car", "box": [22, 18, 50, 42]}]})

    tok = secrets.token_urlsafe(32)
    auth = TokenAuthenticator()
    auth.register(tok, Principal("u1", "org-1", Role.ANNOTATOR, frozenset({"proj-1"})))
    svc = build_hosted_service(
        db=db,
        auth=auth,
        queue=InMemoryWorkQueue(),
        object_store=LocalObjectStore(tmp_path / "obj"),
        model_registry=ModelRegistry(),
        secrets=EnvSecretProvider({}),
        adapter=adapter,
    )
    tc = TestClient(create_hosted_app(svc))
    hud = Hud(supervised_only=True)
    overlay = Overlay(QRect(0, 0, 320, 256))
    client = HostedApiClient(DesktopSettings(server_url="http://127.0.0.1:8080"), tok, transport=TestClientTransport(tc))
    ctl = HostedHudController(client, hud, overlay)

    fake_browser = lambda: [
        BrowserWindowInfo(99, "msedge.exe", "HIT-UAV Thermal - CVAT", "https://app.cvat.ai/tasks/101/jobs/201?frame=0", (0, 0, 1280, 720))
    ]
    perceived = ctl.perceive_environment(browser_provider=fake_browser)
    assert perceived["authorized"] is True
    assert perceived["modality"] == "lwir_thermal"
    assert perceived["labels"] == ["car"]
    assert perceived["frame_width"] == 80 and perceived["frame_height"] == 64
    assert "HIT-UAV Thermal Sample" in hud.context.text()

    # Run bounded analysis loop using live default specialists (never fabricates boxes).
    trace = ctl.analyze_current_frame("Inspect and analyze frame 0")
    assert trace["status"] == "completed"
    assert [o["tool_name"] for o in trace["observations"]] == ["get_active_context", "run_detector", "verify_proposal"]

    # Overlay renders lossless RLE mask + polygon without errors.
    mask = np.zeros((64, 80), dtype=bool)
    mask[18:42, 22:50] = True
    overlay.set_image_size(80, 64)
    overlay.show_frame(
        0,
        [
            {
                "label": "car",
                "box": [22, 18, 50, 42],
                "mask": encode_mask_rle(mask),
                "polygon": [[22, 18], [50, 18], [50, 42], [22, 42]],
                "decision": "review",
                "track": "t001",
                "confidence": 0.91,
            }
        ],
        1,
        2,
    )
    pix = overlay.grab()
    assert not pix.isNull()
    app.processEvents()
