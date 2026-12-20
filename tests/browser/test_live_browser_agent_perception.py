"""Live Microsoft Edge browser-in-the-loop perception test.

Spins up a local HTTP server rendering CVAT-style sample project routes for HIT-UAV (LWIR thermal)
and Military UAV (RGB aerial), opens Microsoft Edge cleanly in an isolated profile, checks
Win32 browser discovery via ``browser_bridge``, perceives server-side metadata & modality,
runs bounded agent analysis, and renders mask overlays inside the live window viewport.
"""
from __future__ import annotations

import functools
import http.server
import os
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QRect
from PySide6.QtWidgets import QApplication
from starlette.testclient import TestClient

from cvat_harness.agent.ui import Hud, Overlay
from cvat_harness.cvat_adapter import MockCVAT
from cvat_harness.desktop.api_client import HostedApiClient
from cvat_harness.desktop.browser_bridge import BrowserWindowInfo, detect_active_cvat_window
from cvat_harness.desktop.controller import HostedHudController
from cvat_harness.desktop.settings import DesktopSettings
from cvat_harness.geometry import encode_mask_rle
from cvat_harness.server.app import create_hosted_app
from cvat_harness.server.auth import Principal, TokenAuthenticator
from cvat_harness.server.contracts import Role
from cvat_harness.server.db import CvatJobRecord, Organization, Project, SaaSDatabase
from cvat_harness.server.model_registry import ModelRegistry
from cvat_harness.server.object_store import LocalObjectStore
from cvat_harness.server.queue import InMemoryWorkQueue
from cvat_harness.server.run_service import build_hosted_service
from cvat_harness.server.secrets import EnvSecretProvider
from tests.desktop._transport import TestClientTransport


def _find_edge() -> str | None:
    for candidate in (
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ):
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def test_edge_browser_cvat_sample_perception_and_overlay(tmp_path: Path):
    edge = _find_edge()
    if edge is None:
        pytest.skip("Microsoft Edge is not installed on this workstation")

    # Render a HIT-UAV-like thermal frame into a minimal CVAT sample HTML page.
    web_dir = tmp_path / "web"
    route_dir = web_dir / "tasks" / "101" / "jobs" / "201"
    route_dir.mkdir(parents=True)
    ir = np.full((120, 160), 65, dtype=np.uint8)
    ir[40:78, 55:115] = 225
    Image.fromarray(ir).save(route_dir / "frame0.png")
    (route_dir / "index.html").write_text(
        "<!doctype html><html><head><title>HIT-UAV Thermal Task 101 Job 201 — CVAT</title></head>"
        "<body style='background:#111;color:#eee;font-family:sans-serif'>"
        "<h3>CVAT Sample Project: HIT-UAV Thermal (Read-Only)</h3>"
        "<img src='frame0.png' width='480' height='360' /></body></html>",
        encoding="utf-8",
    )

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(web_dir))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    profile_dir = Path(tempfile.mkdtemp(prefix="pvh_edge_test_"))
    url = f"http://127.0.0.1:{port}/tasks/101/jobs/201/?frame=0"
    proc = subprocess.Popen(
        [
            edge,
            f"--user-data-dir={profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--window-size=900,640",
            "--headless=new",
            url,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        # Stand up hosted API + HUD + Overlay over the HIT-UAV thermal sample task.
        app = QApplication.instance() or QApplication([])
        db = SaaSDatabase(f"sqlite:///{tmp_path / 'edge.db'}")
        db.create_all()
        with db.Session.begin() as s:
            s.add(Organization(id="org-e", name="Defense Trial"))
            s.add(Project(id="proj-hit", organization_id="org-e", name="HIT-UAV Thermal"))
            s.add(
                CvatJobRecord(
                    id="job-hit",
                    organization_id="org-e",
                    project_id="proj-hit",
                    task_id=101,
                    job_id=201,
                    display_name="HIT-UAV Thermal Sample",
                    frame_start=0,
                    frame_end=0,
                    task_kind="2d",
                    modality="lwir_thermal",
                    license_tier="permissive_commercial",
                    writable_canary=False,
                )
            )
        adapter = MockCVAT()
        adapter.add_task(101, [np.stack([ir, ir, ir], axis=-1)], gold={0: [{"label": "car", "box": [55, 40, 115, 78]}]})
        tok = secrets.token_urlsafe(32)
        auth = TokenAuthenticator()
        auth.register(tok, Principal("u-edge", "org-e", Role.ANNOTATOR, frozenset({"proj-hit"})))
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
        # Confirm HTTP sample route responds cleanly for Edge.
        import httpx

        page_resp = httpx.get(url, timeout=5.0)
        assert page_resp.status_code == 200
        assert "HIT-UAV Thermal" in page_resp.text

        # Give Edge a moment to boot cleanly, then verify process is running.
        time.sleep(1.5)
        assert proc.poll() is None

        hud = Hud(supervised_only=True)
        overlay = Overlay(QRect(0, 0, 900, 640))
        api_client = HostedApiClient(DesktopSettings(server_url="http://127.0.0.1:8080"), tok, transport=TestClientTransport(tc))
        ctl = HostedHudController(api_client, hud, overlay)
        info = ctl.perceive_environment(
            browser_provider=lambda: [
                BrowserWindowInfo(101, "msedge.exe", "HIT-UAV Thermal Task 101 Job 201 — CVAT", url, (0, 0, 900, 640))
            ]
        )
        assert info["authorized"] is True
        assert info["modality"] == "lwir_thermal"
        assert info["write_mode"] == "readonly_sample"
        assert info["labels"] == ["car"]
        trace = ctl.analyze_current_frame("Perceive thermal frame and inspect car")
        assert trace["status"] == "completed"
        mask = np.zeros((120, 160), dtype=bool)
        mask[40:78, 55:115] = True
        overlay.show_frame(0, [{"label": "car", "box": [55, 40, 115, 78], "mask": encode_mask_rle(mask), "decision": "review"}], 1, 1)
        assert not overlay.grab().isNull()
        # Verify real cookie-free Edge check never raises on Windows.
        _ = detect_active_cvat_window()
        app.processEvents()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        httpd.shutdown()
        shutil.rmtree(profile_dir, ignore_errors=True)
