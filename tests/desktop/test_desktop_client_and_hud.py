"""Desktop thin-client, coordinate calibration, context invalidation, and offscreen HUD tests."""
from __future__ import annotations

import os
import secrets

import httpx
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication
from starlette.testclient import TestClient

from cvat_harness.agent.ui import Hud
from cvat_harness.cvat_adapter import MockCVAT
from cvat_harness.desktop.api_client import HostedApiClient
from cvat_harness.desktop.auth import redact_headers
from cvat_harness.desktop.context import DesktopContext
from cvat_harness.desktop.selection import CalibratedCanvas, screen_rect_to_image_box
from cvat_harness.desktop.settings import DesktopSettings
from cvat_harness.server.app import create_hosted_app
from cvat_harness.server.auth import Principal, TokenAuthenticator
from cvat_harness.server.contracts import ContextSource, Role, RunCreateRequest
from cvat_harness.server.db import Organization, Project, SaaSDatabase
from cvat_harness.server.model_registry import ModelRegistry
from cvat_harness.server.object_store import LocalObjectStore
from cvat_harness.server.queue import InMemoryWorkQueue
from cvat_harness.server.run_service import build_hosted_service
from cvat_harness.server.secrets import EnvSecretProvider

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



def test_calibrated_screen_to_image_mapping_handles_letterboxing():
    # 640x480 image inside a 1000x480 canvas -> scale=1.0, horizontal pillarbox offset=180px.
    canvas = CalibratedCanvas(x=100, y=50, width=1000, height=480)
    box = screen_rect_to_image_box((380, 150, 580, 350), canvas, image_width=640, image_height=480, frame=7)
    assert box.as_list() == [100, 100, 300, 300]
    assert box.frame == 7


def test_desktop_context_invalidates_selection_on_job_or_frame_change():
    ctx = DesktopContext()
    ctx.update(project_id="p1", task_id=1, job_id=10, frame=0, source=ContextSource.API_CONFIRMED)
    canvas = CalibratedCanvas(0, 0, 640, 480)
    ctx.selection = screen_rect_to_image_box((10, 10, 60, 60), canvas, 640, 480, 0)
    assert "api_confirmed" in ctx.format_line()
    assert ctx.update(frame=1) is True
    assert ctx.selection is None


def test_header_redaction_never_leaks_tokens_or_cookies():
    redacted = redact_headers({"Authorization": "Bearer secret", "Cookie": "sid=abc", "Accept": "application/json"})
    assert redacted["Authorization"] == "<redacted>"
    assert redacted["Cookie"] == "<redacted>"
    assert redacted["Accept"] == "application/json"


def test_hosted_api_client_connects_to_fastapi_service(tmp_path: Path):
    db = SaaSDatabase(f"sqlite:///{tmp_path / 'desk.db'}")
    db.create_all()
    with db.Session.begin() as s:
        s.add(Organization(id="org-d", name="Desktop Org"))
        s.add(Project(id="proj-d", organization_id="org-d", name="Desktop Proj"))
    tok = secrets.token_urlsafe(32)
    auth = TokenAuthenticator()
    auth.register(tok, Principal("u-d", "org-d", Role.ANNOTATOR, frozenset({"proj-d"})))
    svc = build_hosted_service(
        db=db, auth=auth, queue=InMemoryWorkQueue(), object_store=LocalObjectStore(tmp_path / "obj"),
        model_registry=ModelRegistry(), secrets=EnvSecretProvider({}), adapter=MockCVAT(),
    )
    asgi_app = create_hosted_app(svc)
    test_client = TestClient(asgi_app)

    settings = DesktopSettings(server_url="http://127.0.0.1:8080", supervised_only=True)
    # Bridge through TestClient while retaining real FastAPI serialization.
    client = HostedApiClient(settings, tok, transport=_SyncTestClientTransport(test_client))
    me = client.me()
    assert me["organization_id"] == "org-d"
    created = client.create_run(
        RunCreateRequest(
            project_id="proj-d", task_id=1, job_id=2, frame_start=0, frame_end=4,
            command_text="Track this part.", idempotency_key="desk-client-001",
        )
    )
    assert created["status"] == "QUEUED"
    events = client.list_events(created["run_id"])
    assert len(events) >= 1 and events[0].event_type == "run_created"


def test_hud_supervised_only_hides_autonomous_and_confirms_transcript():
    app = QApplication.instance() or QApplication([])
    hud = Hud(corner="top-right", supervised_only=True)
    assert hud.btn_auto.isEnabled() is False
    assert hud.btn_auto.isHidden() is True

    confirmed: list[str] = []
    hud.transcript_confirmed.connect(confirmed.append)
    hud.show_transcript_review("Track this part.")
    hud.transcript_edit.setText("Track this part through frame 15.")
    hud.btn_confirm_transcript.click()
    assert confirmed == ["Track this part through frame 15."]

    hud.show_undo_button(True)
    assert not hud.btn_undo.isHidden()
    assert app is not None
