"""Tests for center-default draggable GlowHud, Hud drag persistence, and LocalScreenAgent."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QPoint, QRect
from PySide6.QtWidgets import QApplication

from cvat_harness.agent.glow_hud import GlowHud
from cvat_harness.agent.tts import SilentTts
from cvat_harness.agent.ui import Hud
from cvat_harness.agent.wake_word import WakeWordListener
from cvat_harness.desktop.local_screen_agent import (
    ForegroundWindowInfo,
    LocalScreenAgent,
    classify_voice_intent,
    is_loopback_url,
)
from cvat_harness.desktop.user_settings import (
    LocalAgentSettings,
    PrivacySettings,
    UserSettings,
    VoiceSettings,
    load_user_settings,
    save_user_settings,
)


def test_user_settings_center_defaults_and_toml_roundtrip_with_none(tmp_path: Path):
    cfg = UserSettings()
    assert cfg.window.corner == "center"
    assert cfg.window.anchor == "free"
    assert cfg.window.pos_x is None and cfg.window.pos_y is None
    assert cfg.voice.wake_word_enabled is False
    assert cfg.voice.tts_enabled is True
    assert cfg.privacy.allow_remote_vlm is False

    path = tmp_path / "settings.toml"
    save_user_settings(cfg, path)
    loaded = load_user_settings(path)
    assert loaded.window.corner == "center"
    assert loaded.window.pos_x is None and loaded.window.pos_y is None

    loaded.window.pos_x = 412
    loaded.window.pos_y = 220
    save_user_settings(loaded, path)
    loaded2 = load_user_settings(path)
    assert (loaded2.window.pos_x, loaded2.window.pos_y) == (412, 220)


def test_hud_and_glow_hud_center_default_and_no_snap_back():
    _ = QApplication.instance() or QApplication([])
    screen = QApplication.primaryScreen().availableGeometry()

    hud = Hud(supervised_only=True)
    hud.place(screen)
    cx_delta = abs(hud.frameGeometry().center().x() - screen.center().x())
    assert cx_delta <= 4

    # Simulate user moving HUD to an arbitrary spot; place() must NOT snap back.
    hud.set_saved_position(120, 180)
    hud.place(screen)
    assert hud.pos() == QPoint(120, 180)
    hud.set_status("Updated text that previously snapped back to top-right.")
    hud.place(screen)
    assert hud.pos() == QPoint(120, 180)
    hud.reset_to_center(screen)
    assert abs(hud.frameGeometry().center().x() - screen.center().x()) <= 4

    # GlowHud morphs across all states while preserving user-dragged center.
    gh = GlowHud(corner="center", exclude_from_capture=False)
    gh.place(screen)
    gh.set_saved_position(250, 220)
    old_center = gh.frameGeometry().center()
    for state in ("listening", "running", "confirm", "speaking", "error", "idle"):
        gh.set_state(state, title="Test", subtitle="Sub", quote="Segment vehicles?")
        assert abs(gh.frameGeometry().center().x() - old_center.x()) <= 2
        assert not gh.grab().isNull()


def test_local_screen_agent_privacy_readonly_confirm_and_barge_in():
    app = QApplication.instance() or QApplication([])
    assert is_loopback_url("http://127.0.0.1:1234/v1") is True
    assert is_loopback_url("http://localhost:11434/v1") is True
    assert is_loopback_url("https://cloud.example.com/v1") is False
    assert classify_voice_intent("What is on my screen?") == "readonly_screen"
    assert classify_voice_intent("Segment the vehicles on screen") == "confirm_action"

    ir_frame = np.full((120, 160, 3), 70, dtype=np.uint8)
    ir_frame[30:80, 40:100] = 230
    tts = SilentTts()
    wake = WakeWordListener(phrase="hey vision", transcribe_fn=lambda _: "", on_wake=lambda _: None)
    gh = GlowHud(corner="center", exclude_from_capture=False)

    # 1. Mocked loopback VLM returns concise scene summary and speaks it back.
    class _FakeVLM:
        def ask_json(self, _png, _prompt):
            return {"summary": "I see a thermal UAV image showing one bright vehicle silhouette."}

    settings = UserSettings(
        voice=VoiceSettings(tts_enabled=True, wake_word_enabled=False),
        privacy=PrivacySettings(allow_remote_vlm=False),
        local_agent=LocalAgentSettings(vlm_url="http://127.0.0.1:1234/v1", vlm_model="local-vl"),
    )
    agent = LocalScreenAgent(
        settings,
        gh,
        tts=tts,
        wake_listener=wake,
        screen_grabber=lambda: ir_frame,
        window_reader=lambda: ForegroundWindowInfo(title="HIT-UAV Thermal — CVAT", process_name="msedge.exe"),
        vlm_factory=lambda _u, _m: _FakeVLM(),
        persist_settings=False,
    )
    title, reply = agent.analyze_screen("What is on my screen?")
    assert title == "CVAT on screen"
    assert "thermal UAV" in reply

    # 2. Remote non-loopback VLM URL is strictly blocked by local privacy policy.
    settings.local_agent.vlm_url = "https://remote.example.com/v1"
    title_b, reply_b = agent.analyze_screen("Describe this")
    assert title_b == "Privacy gate"
    assert "Blocked remote VLM URL" in reply_b

    # 3. Default observe_only mode refuses action/overlay commands without opening confirm ring.
    agent.handle_transcript("Segment visible vehicles on screen")
    assert gh.state != "confirm"
    assert any("watch-and-talk" in s.lower() for s in tts.spoken)

    # 4. In assist_overlay mode, action command pauses at Emerald Confirmation Ring; cancel clears.
    tts.spoken.clear()
    agent.mode = "assist_overlay"
    agent.handle_transcript("Segment visible vehicles on screen")
    assert gh.state == "confirm"
    assert any("Please confirm" in s for s in tts.spoken)
    agent.cancel_active()
    assert gh.state == "idle"
    app.processEvents()
