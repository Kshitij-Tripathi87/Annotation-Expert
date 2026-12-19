"""Tests for press-and-hold PTT voice, TOML settings, SettingsDialog, HUD compact/preview, and error paths."""
from __future__ import annotations

import os
import secrets
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication
from starlette.testclient import TestClient

from cvat_harness.agent.app import main as agent_main
from cvat_harness.agent.ui import Hud, Overlay
from cvat_harness.agent.voice import (
    EmptyAudioError,
    PushToTalkVoice,
    VoiceDeviceError,
)
from cvat_harness.cvat_adapter import MockCVAT
from tests.desktop._transport import TestClientTransport
from cvat_harness.desktop.api_client import HostedApiClient
from cvat_harness.desktop.controller import HostedHudController
from cvat_harness.desktop.settings import DesktopSettings
from cvat_harness.desktop.settings_dialog import SettingsDialog
from cvat_harness.desktop.user_settings import (
    UserSettings,
    load_user_settings,
    save_user_settings,
)
from cvat_harness.server.app import create_hosted_app
from cvat_harness.server.auth import Principal, TokenAuthenticator
from cvat_harness.server.contracts import Role
from cvat_harness.server.db import CvatJobRecord, Organization, Project, SaaSDatabase
from cvat_harness.server.model_registry import ModelRegistry
from cvat_harness.server.object_store import LocalObjectStore
from cvat_harness.server.queue import InMemoryWorkQueue
from cvat_harness.server.run_service import build_hosted_service
from cvat_harness.server.secrets import EnvSecretProvider


class _FakeStream:
    def __init__(self, callback, fail: bool = False):
        self.callback = callback
        self.fail = fail
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self):
        if self.fail:
            raise RuntimeError("No audio device")
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


class _FakeSD:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.last_stream: _FakeStream | None = None

    def InputStream(self, *, samplerate, channels, dtype, device, callback):
        self.last_stream = _FakeStream(callback, fail=self.fail)
        return self.last_stream


class _FakeSegment:
    def __init__(self, text: str):
        self.text = text


class _FakeWhisper:
    def __init__(self, text: str = "Track this part."):
        self.text = text

    def transcribe(self, audio, language="en", vad_filter=True):
        return [_FakeSegment(self.text)], {}


def test_ptt_start_level_release_transcribe_and_cancel():
    levels: list[float] = []
    sd = _FakeSD()
    voice = PushToTalkVoice(
        model_size="base.en",
        device="cpu",
        compute_type="int8",
        local_files_only=True,
        on_level=levels.append,
        model_factory=lambda: _FakeWhisper("Track this part through frame 15."),
        sd_module=sd,
    )
    voice.start()
    assert voice.is_recording is True
    # Feed simulated speech chunk.
    t = np.linspace(0, 0.2, 3200, dtype=np.float32)
    sd.last_stream.callback(0.2 * np.sin(2 * np.pi * 300 * t).reshape(-1, 1), 3200, None, None)
    assert any(lv > 0.1 for lv in levels)

    text = voice.stop_and_transcribe()
    assert voice.is_recording is False
    assert sd.last_stream.stopped and sd.last_stream.closed
    assert text == "Track this part through frame 15."

    # Cancel discards buffered audio and releases stream.
    voice.start()
    sd.last_stream.callback(0.2 * np.ones((800, 1), dtype=np.float32), 800, None, None)
    voice.cancel()
    assert voice.is_recording is False
    assert sd.last_stream.closed


def test_ptt_empty_audio_quiet_audio_and_device_errors():
    voice = PushToTalkVoice(sd_module=_FakeSD(fail=True), model_factory=_FakeWhisper)
    with pytest.raises(VoiceDeviceError):
        voice.start()

    ok_voice = PushToTalkVoice(sd_module=_FakeSD(), model_factory=_FakeWhisper)
    with pytest.raises(EmptyAudioError, match="No audio"):
        ok_voice.transcribe(np.zeros(0, dtype=np.float32))
    with pytest.raises(EmptyAudioError, match="quiet"):
        ok_voice.transcribe(np.full(1600, 0.0001, dtype=np.float32))


def test_user_settings_toml_roundtrip_contains_no_secrets(tmp_path: Path):
    target = tmp_path / "settings.toml"
    cfg = UserSettings()
    cfg.window.corner = "bottom-left"
    cfg.window.width = 390
    cfg.voice.model = "base.en"
    cfg.voice.input_device = "USB Mic"
    cfg.general.server_url = "https://hosted.example"
    save_user_settings(cfg, target)
    raw_text = target.read_text(encoding="utf-8")
    assert "token" not in raw_text.lower()
    assert "password" not in raw_text.lower()
    loaded = load_user_settings(target)
    assert loaded.window.corner == "bottom-left"
    assert loaded.window.width == 390
    assert loaded.voice.model == "base.en"
    assert loaded.voice.input_device == "USB Mic"


def test_settings_dialog_and_hud_compact_mode():
    _ = QApplication.instance() or QApplication([])
    settings = UserSettings()
    dlg = SettingsDialog(settings, input_devices=["Default Mic", "Headset Mic"])
    dlg.cmb_corner.setCurrentText("top-left")
    dlg.spn_w.setValue(400)
    dlg.cmb_mic.setCurrentText("Headset Mic")
    updated = dlg.apply_to_settings()
    assert updated.window.corner == "top-left"
    assert updated.window.width == 400
    assert updated.voice.input_device == "Headset Mic"

    hud = Hud(corner="top-right", width=380, supervised_only=True)
    assert hud.supervised_badge.isHidden() is False
    assert hud.btn_auto.isHidden() is True
    hud.set_compact(True)
    assert hud.body.isHidden() is True
    hud.set_compact(False)
    assert hud.body.isHidden() is False
    hud.set_recording(True, 0.75)
    assert hud.level_bar.value() == 75
    hud.set_recording(False, 0.0)
    assert hud.level_bar.isHidden() is True


def test_controller_ptt_flow_and_api_failure_and_stop(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    db = SaaSDatabase(f"sqlite:///{tmp_path / 'ptt_ctl.db'}")
    db.create_all()
    with db.Session.begin() as s:
        s.add(Organization(id="o1", name="Org 1"))
        s.add(Project(id="p1", organization_id="o1", name="Proj 1"))
        s.add(CvatJobRecord(id="j1", organization_id="o1", project_id="p1", task_id=1, job_id=2, display_name="Cube", frame_start=0, frame_end=15))
    tok = secrets.token_urlsafe(32)
    auth = TokenAuthenticator()
    auth.register(tok, Principal("u1", "o1", Role.ANNOTATOR, frozenset({"p1"})))
    svc = build_hosted_service(
        db=db, auth=auth, queue=InMemoryWorkQueue(), object_store=LocalObjectStore(tmp_path / "obj"),
        model_registry=ModelRegistry(), secrets=EnvSecretProvider({}), adapter=MockCVAT(),
    )
    tc = TestClient(create_hosted_app(svc))
    hud = Hud(supervised_only=True)
    overlay = Overlay()
    sd = _FakeSD()
    voice = PushToTalkVoice(sd_module=sd, model_factory=lambda: _FakeWhisper("Track this part."))
    client = HostedApiClient(DesktopSettings(server_url="http://127.0.0.1:8080"), tok, transport=TestClientTransport(tc))
    ctl = HostedHudController(client, hud, overlay, voice=voice)
    ctl.connect()

    ctl.on_ptt_press()
    assert voice.is_recording is True
    t = np.linspace(0, 0.2, 3200, dtype=np.float32)
    sd.last_stream.callback(0.2 * np.sin(2 * np.pi * 300 * t).reshape(-1, 1), 3200, None, None)
    ctl.on_ptt_release()

    # Wait briefly for background transcription thread to emit Qt signal.
    for _ in range(50):
        app.processEvents()
        if ctl.active_run_id is not None:
            break
        time.sleep(0.02)
    assert ctl.active_run_id is not None
    assert ctl.active_run["status"] == "TRANSCRIPT_REVIEW"

    # Stop cancels active run safely.
    stopped = ctl.stop_run()
    assert stopped["status"] == "CANCELLED"

    # Failed API request surfaces cleanly with wrong token.
    bad_client = HostedApiClient(DesktopSettings(server_url="http://127.0.0.1:8080"), "bad-token-" + "x" * 24, transport=TestClientTransport(tc))
    bad_ctl = HostedHudController(bad_client, Hud(supervised_only=True), Overlay())
    with pytest.raises(Exception):
        bad_ctl.connect()
    assert "denied" in bad_ctl.hud.status.text().lower()


def test_ui_preview_renders_actual_qt_screenshot(tmp_path: Path):
    shot = tmp_path / "hud_preview.png"
    agent_main(["--ui-preview", "--screenshot", str(shot)])
    assert shot.exists() and shot.stat().st_size > 2000
