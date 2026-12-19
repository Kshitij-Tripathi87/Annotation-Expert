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
    ap.add_argument("--server-url", default=None,
                    help="connect the thin Windows HUD to the hosted SaaS backend URL (HTTPS or loopback)")
    ap.add_argument("--token-env", default="PVH_USER_TOKEN",
                    help="environment variable holding the user's hosted API bearer token")
    ap.add_argument("--voice-model-path", default=os.environ.get("PVH_WHISPER_MODEL_PATH"),
                    help="path to a locally provisioned Faster-Whisper model directory; no automatic download")
    ap.add_argument("--demo-frames", type=int, default=None,
                    help="override demo length (default: agent.yaml demo_frames or 1000)")
    a = ap.parse_args(argv)
    if a.server_url:
        from PySide6.QtWidgets import QApplication
        from ..desktop.api_client import HostedApiClient
        from ..desktop.auth import load_bearer_token
        from ..desktop.controller import HostedHudController
        from ..desktop.selection import CalibratedCanvas
        from ..desktop.settings import DesktopSettings
        from .ui import CanvasPicker, Hud, Overlay
        settings = DesktopSettings(server_url=a.server_url, token_env=a.token_env, supervised_only=True)
        client = HostedApiClient(settings, load_bearer_token(settings.token_env))
        app = QApplication(sys.argv)
        app.setQuitOnLastWindowClosed(False)
        overlay, hud = Overlay(), Hud(settings.corner, supervised_only=True)
        from .voice import VoiceInput
        voice = None
        if a.voice_model_path:
            from pathlib import Path
            model_path = Path(a.voice_model_path).expanduser()
            if model_path.is_dir():
                try:
                    voice = VoiceInput(str(model_path), device="cpu", language="en", compute_type="int8")
                except Exception as exc:
                    hud.set_status(f"Local voice model could not be loaded: {exc}")
            else:
                hud.set_status("Voice model path does not exist; trying hosted multilingual speech.")
        if voice is None:
            # Capture-only mode: no workstation ASR weights and no provider key on the client.
            voice = VoiceInput(model_size=None, device="cpu", language=None)
        ctl = HostedHudController(client, hud, overlay, voice=voice)
        try:
            ctl.connect()
        except Exception:
            pass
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
        hud.summon()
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
