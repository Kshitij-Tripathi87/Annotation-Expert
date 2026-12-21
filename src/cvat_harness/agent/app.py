"""Entry point. `harness-agent --demo` runs against a built-in synthetic task so you can try the
overlay on Windows without a CVAT server."""
from __future__ import annotations

import argparse
import os
import sys

import yaml

from ..backends.base import build_proposers  # noqa: F401
from ..config import load_config
from ..cvat_adapter import MockCVAT, build_adapter
from ..demo import default_agent_config_path, default_config_path
from ..demo_data import make_tracking_scene
from ..pipeline import Harness
from ..storage import Store
from .events import EventBus
from .perception import OpenAICompatVLM, ScreenReader
from .permissions import Limits
from .planner import LLMPlanner, Planner
from .session import AgentSession
from .tools import build_tools


def build_session(cfg, agent_cfg: dict, demo: bool, ask=lambda d: True):
    harness = Harness(cfg, Store(cfg.database_url))
    if demo:
        adapter = MockCVAT()
        frames, gold = make_tracking_scene(seed=3, n_frames=int(agent_cfg.get("demo_frames", 1000)), size=150)
        adapter.add_task(1, frames, gold=gold)
    else:
        adapter = build_adapter(cfg.cvat)
    tools = build_tools()
    pl = agent_cfg.get("planner")
    llm = LLMPlanner(pl["base_url"], pl["model"], tools, api_key=os.environ.get(pl.get("api_key_env", ""))) if pl else None
    vl = agent_cfg.get("vlm")
    vlm = OpenAICompatVLM(vl["base_url"], vl["model"], api_key=os.environ.get(vl.get("api_key_env", ""))) if vl else None
    reader = ScreenReader(vlm=vlm)
    if demo:
        reader.set_manual(task_id=1, frame=0)
    lim = agent_cfg.get("limits", {})
    limits = Limits(max_frames_per_run=lim.get("max_frames_per_run", 300), max_steps=lim.get("max_steps", 6))
    planner = Planner(tools, cfg.class_names(), llm=llm, max_steps=limits.max_steps)
    bus = EventBus()
    sess = AgentSession(harness, adapter, reader, bus, ask, planner=planner, limits=limits,
                        audit_path=agent_cfg.get("audit_log", "agent_audit.jsonl"))
    return sess, adapter


def main(argv=None):
    ap = argparse.ArgumentParser(prog="harness-agent")
    ap.add_argument("--config", default=None, help="organization config (classes, models, database)")
    ap.add_argument("--agent-config", default=None,
                    help="agent YAML (defaults to the bundled config)")
    ap.add_argument("--demo", action="store_true", help="use a built-in synthetic task, no CVAT needed")
    ap.add_argument("--local-screen", action="store_true",
                    help="launch zero-credential local-first glowing center HUD (default when no --server-url is set)")
    ap.add_argument("--ui-preview", action="store_true",
                    help="render the actual Qt HUD with clearly labeled SIMULATED PREVIEW context")
    ap.add_argument("--ui-preview-states", default=None,
                    help="render PNG previews of all GlowHud states (idle, listening, running, confirm, speaking) into directory")
    ap.add_argument("--screenshot", default=None,
                    help="save a PNG screenshot of the HUD in --ui-preview mode and exit")
    ap.add_argument("--server-url", default=None,
                    help="connect the thin Windows HUD to the hosted SaaS backend URL (HTTPS or loopback)")
    ap.add_argument("--token-env", default="PVH_USER_TOKEN",
                    help="environment variable holding the user's hosted API bearer token")
    ap.add_argument("--voice-model-path", default=None,
                    help="optional local Faster-Whisper model directory for offline transcription")
    ap.add_argument("--voice-provider", choices=["local", "sarvam"], default=None,
                    help="override voice provider ('local' offline Whisper/SAPI5 or 'sarvam' Saaras v4/Bulbul v4-flash/105B)")
    ap.add_argument("--allow-cloud-voice", action="store_true",
                    help="explicitly allow cloud voice (e.g. Sarvam) for this session; blocked by default")
    ap.add_argument("--auto-start-vlm", action="store_true",
                    help="automatically start local llama-server.exe with Qwen3-VL-4B when present")
    ap.add_argument("--vlm-port", type=int, default=8080,
                    help="loopback port for local llama-server VLM (default: 8080)")
    ap.add_argument("--mode", choices=["observe_only", "assist_overlay", "supervised_act"], default=None,
                    help="runtime boundary mode (default: observe_only watch-and-talk)")
    ap.add_argument("--demo-frames", type=int, default=None,
                    help="override demo length (default: agent.yaml demo_frames or 1000)")
    a = ap.parse_args(argv)
    if a.ui_preview_states:
        from pathlib import Path
        if sys.platform == "win32" and not os.environ.get("QT_QPA_FONTDIR"):
            win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
            if win_fonts.is_dir():
                os.environ["QT_QPA_FONTDIR"] = str(win_fonts)
        from PySide6.QtWidgets import QApplication
        from .glow_hud import GlowHud

        out_dir = Path(a.ui_preview_states)
        out_dir.mkdir(parents=True, exist_ok=True)
        app = QApplication.instance() or QApplication(sys.argv)
        gh = GlowHud(corner="center", exclude_from_capture=False)
        samples = [
            ("idle", dict(title="Project Vision", subtitle="Say “Hey Vision” or tap Speak", meta="Local · Zero credentials", step_index=0)),
            ("listening", dict(subtitle="What is on my screen right now?")),
            ("running", dict(title="Looking at screen", subtitle="HIT-UAV Thermal detected", meta="3s · LOCAL", step_index=1)),
            ("confirm", dict(quote="Segment visible vehicles on screen?", subtitle="Supervised local gate", meta="Zero external creds", step_index=2)),
            ("speaking", dict(title="CVAT detected", subtitle="I see a thermal IR frame, 640×512. No local VLM is running yet.", meta="Offline Windows TTS", step_index=3)),
        ]
        for state_name, kwargs in samples:
            gh.set_state(state_name, **kwargs)
            gh.show()
            app.processEvents()
            gh.grab().save(str(out_dir / f"glow_{state_name}.png"), "PNG")
        print(f"Saved GlowHud state previews to {out_dir}")
        return
    if a.ui_preview:
        from pathlib import Path
        if sys.platform == "win32" and not os.environ.get("QT_QPA_FONTDIR"):
            win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
            if win_fonts.is_dir():
                os.environ["QT_QPA_FONTDIR"] = str(win_fonts)
        from PySide6.QtWidgets import QApplication
        from ..desktop.user_settings import load_user_settings
        from .ui import Hud
        user_cfg = load_user_settings()
        app = QApplication.instance() or QApplication(sys.argv)
        hud = Hud(user_cfg.window.corner, width=user_cfg.window.width, supervised_only=True)
        hud.set_preview_mode(True)
        hud.context.setText("SIMULATED · Industrial inspection · Task 2845121 · Job 4840523 · Frame 11/2,048")
        hud.set_status("Ready to track · Selected object · Starting frame 11")
        hud.set_plan([
            {"describe": "Perception"}, {"describe": "Detection"},
            {"describe": "Verification"}, {"describe": "Tracking"}, {"describe": "Chunk review"},
        ])
        hud.show_transcript_review("Track this part through the remaining frames.")
        hud.set_progress(320, 2048, proposals=41, review=6, unresolved=2)
        hud.show_chunk_ask({
            "range": [0, 299], "frames": 300,
            "decisions": {"accept": 35, "review": 6},
            "tracks": [{"track_id": "t0001", "label": "part", "frames": 300, "mean_confidence": 0.91, "review": 6}],
        })
        hud.summon()
        app.processEvents()
        if a.screenshot:
            out_path = a.screenshot
            hud.grab().save(out_path, "PNG")
            print(f"Saved Qt HUD preview screenshot to {out_path}")
            return
        sys.exit(app.exec())
    if a.server_url:
        from PySide6.QtWidgets import QApplication, QMenu, QStyle, QSystemTrayIcon
        from ..desktop.api_client import HostedApiClient
        from ..desktop.auth import load_bearer_token
        from ..desktop.controller import HostedHudController
        from ..desktop.selection import CalibratedCanvas
        from ..desktop.settings import DesktopSettings
        from ..desktop.settings_dialog import SettingsDialog
        from ..desktop.user_settings import load_user_settings
        from .ui import CanvasPicker, Hud, Overlay
        from .voice import PushToTalkVoice, list_input_devices

        user_cfg = load_user_settings()
        settings = DesktopSettings(server_url=a.server_url, token_env=a.token_env,
                                   corner=user_cfg.window.corner, supervised_only=True)
        client = HostedApiClient(settings, load_bearer_token(settings.token_env))
        app = QApplication.instance() or QApplication(sys.argv)
        app.setQuitOnLastWindowClosed(False)
        overlay = Overlay()
        hud = Hud(user_cfg.window.corner, width=user_cfg.window.width, supervised_only=True)
        voice = None
        if a.voice_model_path:
            from pathlib import Path
            from .voice import VoiceInput
            mpath = Path(a.voice_model_path).expanduser()
            if mpath.is_dir():
                try:
                    voice = VoiceInput(str(mpath), device="cpu", language=user_cfg.voice.language, compute_type="int8")
                except Exception as exc:
                    hud.set_status(f"Local voice model could not be loaded: {exc}")
        if voice is None and user_cfg.voice.enabled:
            voice = PushToTalkVoice(
                model_size=user_cfg.voice.model,
                device=user_cfg.voice.device,
                compute_type=user_cfg.voice.compute_type,
                language=user_cfg.voice.language,
                sample_rate=user_cfg.voice.sample_rate,
                max_seconds=user_cfg.voice.max_seconds,
                input_device=user_cfg.voice.input_device or None,
                local_files_only=user_cfg.voice.local_files_only,
            )
        ctl = HostedHudController(client, hud, overlay, voice=voice)
        try:
            ctl.connect()
        except Exception:
            pass
        # System tray icon: closing HUD hides to tray without stopping active runs.
        tray = QSystemTrayIcon(app.style().standardIcon(QStyle.StandardPixmap.SP_ComputerIcon), app)
        tray.setToolTip("Project Vision Harness — Annotation agent")
        menu = QMenu()
        menu.addAction("Show HUD", hud.summon)
        menu.addAction("Quit", app.quit)
        tray.setContextMenu(menu)
        tray.activated.connect(lambda _reason: hud.summon())
        tray.show()

        def open_settings():
            try:
                mics = [d["name"] for d in list_input_devices()]
            except Exception:
                mics = []
            dlg = SettingsDialog(user_cfg, hud, input_devices=mics)
            dlg.settings_saved.connect(ctl.apply_user_settings)
            dlg.exec()

        hud.settings_clicked.connect(open_settings)
        picker = []
        def start_calibration():
            if picker:
                return
            p = CanvasPicker()
            picker.append(p)
            def _on_selected(rect):
                overlay.set_canvas(rect)
                w = ctl.ctx.frame_width or rect.width()
                h = ctl.ctx.frame_height or rect.height()
                ctl.calibrate(CalibratedCanvas(rect.x(), rect.y(), rect.width(), rect.height()), w, h)
                picker.clear()
            p.selected.connect(_on_selected)
            p.canceled.connect(lambda: (hud.set_status("Canvas calibration canceled."), picker.clear()))
            p.show_picker()
        hud.calibrate_clicked.connect(start_calibration)
        hud.select_object_clicked.connect(start_calibration)
        try:
            from PySide6.QtCore import QObject, Signal
            from .triggers import start_triggers

            class _SummonBridge(QObject):
                summon_sig = Signal()

            bridge = _SummonBridge()
            bridge.summon_sig.connect(hud.summon)
            hotkey = user_cfg.hotkeys.summon.lower().replace("ctrl", "<ctrl>").replace("alt", "<alt>")
            ptt_hk = user_cfg.hotkeys.push_to_talk.lower().replace("ctrl", "<ctrl>").replace("alt", "<alt>")
            start_triggers(bridge.summon_sig.emit, hotkey, ctl.ptt_press_signal.emit if voice else None, ptt_hk)
        except Exception as exc:
            print("Global triggers unavailable:", exc, file=sys.stderr)
        hud.summon()
        sys.exit(app.exec())
    if a.local_screen or (not a.server_url and not a.demo and not a.config):
        from PySide6.QtWidgets import QApplication, QMenu, QStyle, QSystemTrayIcon
        from ..desktop.local_screen_agent import LocalScreenAgent
        from ..desktop.settings_dialog import SettingsDialog
        from ..desktop.user_settings import load_user_settings, save_user_settings
        from .glow_hud import GlowHud
        from .ui import Hud, Overlay
        from .voice import PushToTalkVoice, list_input_devices

        user_cfg = load_user_settings()
        if a.voice_provider:
            user_cfg.voice.provider = a.voice_provider
        if a.allow_cloud_voice:
            user_cfg.privacy.allow_cloud_voice = True
        if user_cfg.voice.provider == "sarvam" and not user_cfg.privacy.allow_cloud_voice:
            print(
                "Cloud voice blocked by privacy.allow_cloud_voice=false; falling back to local offline voice.",
                file=sys.stderr,
            )
            user_cfg.voice.provider = "local"
        app = QApplication.instance() or QApplication(sys.argv)
        app.setQuitOnLastWindowClosed(False)
        overlay = Overlay()
        glow = GlowHud(
            corner=user_cfg.window.corner,
            exclude_from_capture=user_cfg.local_agent.exclude_hud_from_capture,
        )
        drawer = Hud(corner=user_cfg.window.corner, width=user_cfg.window.width, supervised_only=True)
        voice = None
        tts = None
        chat_brain = None
        wake_listener = None
        if user_cfg.voice.enabled:
            from .wake_word import WakeWordListener

            if user_cfg.voice.provider == "sarvam":
                from .sarvam_voice import SarvamConversationBrain, SarvamVoiceStt, SarvamVoiceTts

                voice = SarvamVoiceStt(
                    mode=user_cfg.voice.sarvam_stt_mode,
                    sample_rate=user_cfg.voice.sample_rate,
                    max_seconds=min(user_cfg.voice.max_seconds, 12),
                )
                tts = SarvamVoiceTts(
                    language_code=user_cfg.voice.sarvam_tts_language,
                    speaker=user_cfg.voice.sarvam_tts_speaker,
                    pace=user_cfg.voice.sarvam_tts_pace,
                    temperature=user_cfg.voice.sarvam_tts_temperature,
                    pitch=user_cfg.voice.sarvam_tts_pitch,
                    sample_rate=user_cfg.voice.sarvam_tts_sample_rate,
                )
                if user_cfg.voice.sarvam_chat_enabled:
                    chat_brain = SarvamConversationBrain()
            else:
                mpath = a.voice_model_path or None
                voice = PushToTalkVoice(
                    model_size=user_cfg.voice.model,
                    device=user_cfg.voice.device,
                    compute_type=user_cfg.voice.compute_type,
                    language=user_cfg.voice.language,
                    sample_rate=user_cfg.voice.sample_rate,
                    max_seconds=user_cfg.voice.max_seconds,
                    local_model_path=mpath,
                    local_files_only=user_cfg.voice.local_files_only,
                )
            wake_listener = WakeWordListener(
                phrase=user_cfg.voice.wake_phrase,
                transcribe_fn=voice.transcribe,
                on_wake=lambda tail: agent.wake_triggered.emit(tail),
                sample_rate=user_cfg.voice.sample_rate,
            )
        from ..local_core import (
            ComputerUseEngine,
            LlamaServerManager,
            LocalCapableSupervisor,
            LocalMemoryStore,
            LocalVisionBrain,
        )

        vlm_mgr = LlamaServerManager(port=a.vlm_port)
        if a.auto_start_vlm and not vlm_mgr.is_healthy()[0]:
            try:
                print("Starting local llama-server (Qwen3-VL-4B-Instruct)...", flush=True)
                vlm_mgr.start(wait_seconds=90.0)
                app.aboutToQuit.connect(vlm_mgr.stop)
            except Exception as exc:
                print(f"Could not start local llama-server: {exc}", file=sys.stderr)

        def _paint_overlay(w: int, h: int, regions: list) -> None:
            overlay.set_image_size(w, h)
            overlay.show_frame(0, regions, len(regions), len(regions))
            overlay.show()

        eff_mode = a.mode or getattr(user_cfg.local_agent, "mode", "observe_only") or "observe_only"
        user_cfg.local_agent.mode = eff_mode
        local_sup = LocalCapableSupervisor(
            brain=LocalVisionBrain(
                vlm_mgr.openai_url,
                model="qwen3-vl-4b",
                mode=eff_mode,
                allow_remote=user_cfg.privacy.allow_remote_vlm,
            ),
            computer=ComputerUseEngine(),
            memory=LocalMemoryStore(),
            mode=eff_mode,
            on_overlay=_paint_overlay if eff_mode != "observe_only" else None,
        )
        agent = LocalScreenAgent(
            user_cfg,
            glow,
            drawer,
            overlay=overlay,
            voice=voice,
            tts=tts,
            chat_brain=chat_brain,
            wake_listener=wake_listener,
            local_supervisor=local_sup,
        )
        if wake_listener is not None and user_cfg.voice.wake_word_enabled:
            try:
                wake_listener.start()
            except Exception as exc:
                print("Wake-word listener unavailable:", exc, file=sys.stderr)
        if QSystemTrayIcon.isSystemTrayAvailable():
            tray = QSystemTrayIcon(app.style().standardIcon(QStyle.StandardPixmap.SP_ComputerIcon), app)
            tmenu = QMenu()
            tmenu.addAction("Show HUD").triggered.connect(glow.summon)
            tmenu.addAction("Reset to Center").triggered.connect(glow.reset_to_center)
            tmenu.addAction("Open Inspector Drawer").triggered.connect(drawer.summon)
            tmenu.addAction("Quit").triggered.connect(app.quit)
            tray.setContextMenu(tmenu)
            tray.show()

        def open_local_settings():
            try:
                mics = [d["name"] for d in list_input_devices()]
            except Exception:
                mics = []
            dlg = SettingsDialog(user_cfg, glow, input_devices=mics)
            dlg.settings_saved.connect(lambda cfg: (save_user_settings(cfg), glow.set_wake_enabled(cfg.voice.wake_word_enabled)))
            dlg.exec()

        glow.settings_clicked.connect(open_local_settings)
        drawer.settings_clicked.connect(open_local_settings)
        try:
            from PySide6.QtCore import QObject, Signal
            from .triggers import start_triggers

            class _LocalHotkeyBridge(QObject):
                summon_sig = Signal()

            bridge = _LocalHotkeyBridge()
            bridge.summon_sig.connect(glow.summon)
            hotkey = user_cfg.hotkeys.summon.lower().replace("ctrl", "<ctrl>").replace("alt", "<alt>")
            ptt_hk = user_cfg.hotkeys.push_to_talk.lower().replace("ctrl", "<ctrl>").replace("alt", "<alt>")
            start_triggers(bridge.summon_sig.emit, hotkey, agent.ptt_press_signal.emit if voice else None, ptt_hk)
        except Exception as exc:
            print("Global triggers unavailable:", exc, file=sys.stderr)
        glow.summon()
        sys.exit(app.exec())
    cfg = load_config(a.config or default_config_path())
    agent_path = a.agent_config or default_agent_config_path()
    with open(agent_path, encoding="utf-8") as f:
        agent_cfg = yaml.safe_load(f) or {}
    if a.demo_frames is not None:
        agent_cfg["demo_frames"] = a.demo_frames

    from PySide6.QtWidgets import QApplication
    from .ui import CanvasPicker, Controller, Hud, Overlay
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    sess, adapter = build_session(cfg, agent_cfg, a.demo)
    overlay, hud = Overlay(), Hud(agent_cfg.get("corner", "top-right"))
    voice = None
    vc = agent_cfg.get("voice", {})
    if vc.get("enabled"):
        from .voice import VoiceInput
        voice = VoiceInput(vc.get("model_size", "small"), vc.get("device", "auto"), vc.get("language", "en"))
    size_for = lambda task: (lambda f: (f.shape[1], f.shape[0]))(adapter.get_frames(task)[0])
    ctl = Controller(sess, hud, overlay, voice, size_for)
    picker = []
    def start_calibration():
        if picker:
            return
        hud.set_status("Drag around the CVAT image canvas; press Esc to cancel.")
        p = CanvasPicker()
        picker.append(p)
        p.selected.connect(lambda rect: (overlay.set_canvas(rect), hud.set_status(
            f"Canvas calibrated: {rect.x()},{rect.y()} {rect.width()}×{rect.height()}")))
        p.canceled.connect(lambda: hud.set_status("Canvas calibration canceled."))
        def clear():
            if picker and picker[0] is p:
                picker.clear()
        p.selected.connect(lambda _rect: clear())
        p.canceled.connect(clear)
        p.show_picker()
    hud.calibrate_clicked.connect(start_calibration)
    if "canvas" in agent_cfg:
        from PySide6.QtCore import QRect
        overlay.set_canvas(QRect(*agent_cfg["canvas"]))
    try:
        from .triggers import start_triggers
        start_triggers(ctl.summon_signal.emit, agent_cfg.get("hotkey", "<ctrl>+<alt>+j"),
                       ctl.listen if voice else None, agent_cfg.get("ptt_hotkey", "<ctrl>+<alt>+k"))
    except Exception as e:                                     # pynput missing or no desktop session
        print("Global triggers unavailable:", e, file=sys.stderr)
    hud.summon()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
