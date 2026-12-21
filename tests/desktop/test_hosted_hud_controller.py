"""Complete simulated-CVAT workflow driven directly through HostedHudController + Hud + Overlay."""
from __future__ import annotations

import os
import secrets

import httpx
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication
from starlette.testclient import TestClient

from cvat_harness.agent.ui import Hud, Overlay
from cvat_harness.cvat_adapter import MockCVAT
from cvat_harness.desktop.api_client import HostedApiClient
from cvat_harness.desktop.controller import HostedHudController
from cvat_harness.desktop.selection import CalibratedCanvas
from cvat_harness.desktop.settings import DesktopSettings
from cvat_harness.server.app import create_hosted_app
from cvat_harness.server.auth import Principal, TokenAuthenticator
from cvat_harness.server.contracts import Role
from cvat_harness.server.db import CvatJobRecord, Organization, Project, SaaSDatabase
from cvat_harness.server.model_registry import ModelRegistry
from cvat_harness.server.object_store import LocalObjectStore
from cvat_harness.server.queue import InMemoryWorkQueue
from cvat_harness.server.run_service import build_hosted_service
from cvat_harness.server.secrets import EnvSecretProvider
from cvat_harness.workers.inference_worker import InferenceWorker

class _SyncTestClientTransport(httpx.BaseTransport):
    """Adapt Starlette's synchronous TestClient to the desktop client's sync HTTPX API."""

    def __init__(self, test_client: TestClient):
        self.test_client = test_client

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        response = self.test_client.request(
            request.method,
            str(request.url),
            headers=dict(request.headers),
            content=request.read(),
        )
        return httpx.Response(
            status_code=response.status_code,
            headers=response.headers,
            content=response.content,
            request=request,
        )



def test_full_workflow_from_native_hud_controller(tmp_path: Path):
    _ = QApplication.instance() or QApplication([])
    db = SaaSDatabase(f"sqlite:///{tmp_path / 'hud_e2e.db'}")
    db.create_all()
    with db.Session.begin() as s:
        s.add(Organization(id="org-h", name="HUD Org"))
        s.add(Project(id="proj-h", organization_id="org-h", name="HUD Proj"))
        s.add(
            CvatJobRecord(
                id="job-h1", organization_id="org-h", project_id="proj-h",
                task_id=10, job_id=20, display_name="Cube inspection", frame_start=0, frame_end=5,
            )
        )

    adapter = MockCVAT()
    adapter.add_task(10, [np.zeros((100, 120, 3), dtype=np.uint8) for _ in range(6)])
    tok = secrets.token_urlsafe(32)
    auth = TokenAuthenticator()
    auth.register(tok, Principal("u-h", "org-h", Role.ANNOTATOR, frozenset({"proj-h"})))
    queue = InMemoryWorkQueue()
    svc = build_hosted_service(
        db=db, auth=auth, queue=queue, object_store=LocalObjectStore(tmp_path / "obj"),
        model_registry=ModelRegistry(), secrets=EnvSecretProvider({}), adapter=adapter,
    )
    test_client = TestClient(create_hosted_app(svc))
    worker = InferenceWorker(
        db, queue, svc.events, adapter,
        lambda _img, fi, _c: [{"label": "part", "box": [10 + fi, 10, 50 + fi, 50], "score": 0.9, "decision": "accept"}],
    )

    hud = Hud(corner="top-right", supervised_only=True)
    overlay = Overlay()
    api_client = HostedApiClient(
        DesktopSettings(server_url="http://127.0.0.1:8080", supervised_only=True),
        tok,
        transport=_SyncTestClientTransport(test_client),
    )
    ctl = HostedHudController(api_client, hud, overlay)

    # 1. Connect loads actual authorized job & updates HUD context.
    connected = ctl.connect()
    assert len(connected["jobs"]) == 1
    assert "task 10" in hud.context.text()
    assert "api_confirmed" in hud.context.text()

    # 2. Calibrate & select box.
    ctl.calibrate(CalibratedCanvas(0, 0, 240, 200), image_width=120, image_height=100)
    ctl.set_selection_from_screen((20, 20, 100, 100))
    assert ctl.ctx.selection.as_list() == [10, 10, 50, 50]

    # 3. Voice command pauses for transcript review before running.
    run = ctl.submit_command("track this pa", input_source="voice_confirmed", frame_start=0, frame_end=5, chunk_frames=3)
    assert run["status"] == "TRANSCRIPT_REVIEW"
    assert run["plan"]["model_id"] == "awaiting-transcript-confirmation"
    assert not hud.transcript_box.isHidden()

    # 4. Human corrects & confirms transcript -> queued -> backend worker processes both chunks.
    confirmed = ctl.confirm_transcript("Track this part through frame 5.")
    assert confirmed["status"] == "QUEUED"
    assert confirmed["plan"]["model_id"] == "deterministic-rules"
    assert worker.process_one() is True
    synced = ctl.sync_run()
    assert synced["status"] == "CHUNK_REVIEW"
    assert ctl.pending_chunk_index == 0
    assert len(overlay.shapes) == 1

    # 5. Approve chunk 0 -> write verified via readback!
    approved = ctl.approve_current_chunk()
    assert approved["write_receipt"]["state"] == "verified"
    assert approved["readback"]["matched"] is True
    assert "Write verified" in hud.status.text()
    created_ids = approved["write_receipt"]["server_annotation_ids"]
    assert len(created_ids) == 3

    # 6. Move to chunk 1 and REJECT -> zero additional writes!
    ctl.sync_run()
    assert ctl.pending_chunk_index == 1
    ctl.reject_current_chunk()
    assert len(adapter.tasks[10]["annotations"]) == 3
    assert "zero annotations written" in hud.status.text()

    # 7. Human edits one agent annotation; undo preserves human edit!
    edited_id = created_ids[0]
    adapter.simulate_human_edit(10, edited_id, box=[15, 15, 55, 55])
    undo_receipt = ctl.undo_run()
    assert undo_receipt["preserved_human_edited_ids"] == [edited_id]
    assert "1 human-modified annotations were preserved" in hud.status.text()

    # 8. Switching context invalidates selection and pending run cleanly.
    assert ctl.switch_context(frame=2) is True
    assert ctl.ctx.selection is None
    assert ctl.active_run_id is None
