"""Zero-credential, on-machine screen perception and voice-response agent.

Runs entirely on the workstation where it is installed:
- No CVAT host URL, no CVAT PAT, no browser cookies, no cloud telemetry.
- Screen capture stays strictly in memory (``mss``) with the HUD excluded from capture.
- Optional VLM calls are restricted to loopback (``127.0.0.1`` / ``localhost`` / ``::1``)
  unless the user explicitly enables ``privacy.allow_remote_vlm``.
- Read-only screen inspection answers immediately via HUD + offline Windows SAPI5 TTS.
- Any action, segmentation, tracking, or write request ALWAYS pauses at the Emerald
  Confirmation Ring (``confirm`` state) until the human clicks ``✓ Confirm``.
"""
from __future__ import annotations

import hashlib
import io
import secrets
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urlparse

import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, Signal

from ..agent.perception import OpenAICompatVLM
from ..agent.screen_proposer import propose_salient_regions
from ..agent.tts import TtsEngine, build_local_tts
from ..agent.wake_word import WakeWordListener
from ..datasets.validators import inspect_and_normalize_thermal
from ..server.contracts import is_strict_affirmative_phrase
from .user_settings import UserSettings, save_user_settings


@dataclass(frozen=True)
class ConfirmationChallenge:
    """Active on-screen Emerald Confirmation Ring binding scope, digest, revision, nonce, and expiry."""

    nonce: str
    command: str
    scope_label: str
    payload_digest: str
    base_revision: str
    expires_at_mono: float
    ttl_seconds: int = 300

    def is_expired(self, now_mono: float | None = None) -> bool:
        now = time.monotonic() if now_mono is None else now_mono
        return now >= self.expires_at_mono

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_READ_ONLY_KEYWORDS = (
    "what is on",
    "what's on",
    "what am i looking at",
    "look at the screen",
    "look at my screen",
    "describe",
    "perceive",
    "modality",
    "check screen",
    "read screen",
    "summarize",
    "what do you see",
    "hello",
    "hi ",
    "status",
)

_ACTION_KEYWORDS = (
    "segment",
    "annotate",
    "track",
    "label",
    "box",
    "draw",
    "write",
    "delete",
    "undo",
    "approve",
    "export",
    "run ",
    "click",
    "save",
    "edit",
)


_CLEAR_OVERLAY_KEYWORDS = (
    "clear overlay",
    "hide overlay",
    "hide boxes",
    "clear boxes",
    "clear masks",
    "clear screen",
)


def is_loopback_url(url: str) -> bool:
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in {"http", "https"}:
        return False
    return (parsed.hostname or "").lower() in _LOOPBACK_HOSTS


def classify_voice_intent(transcript: str) -> str:
    """Classify local command into ``clear_overlay``, ``readonly_screen``, or ``confirm_action``."""
    low = " " + (transcript or "").strip().lower() + " "
    if any(k in low for k in _CLEAR_OVERLAY_KEYWORDS):
        return "clear_overlay"
    if any(k in low for k in _ACTION_KEYWORDS):
        return "confirm_action"
    if any(k in low for k in _READ_ONLY_KEYWORDS):
        return "readonly_screen"
    # Conservative enterprise rule: unknown or ambiguous commands require confirmation.
    return "confirm_action"


@dataclass(frozen=True)
class ForegroundWindowInfo:
    title: str
    process_name: str
    rect: tuple[int, int, int, int] = (0, 0, 0, 0)


def get_foreground_window_info() -> ForegroundWindowInfo:
    """Read active Win32 foreground window title, process name, and rect (cookie-free)."""
    if sys.platform != "win32":
        return ForegroundWindowInfo(title="", process_name="")
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ForegroundWindowInfo(title="", process_name="")
        length = user32.GetWindowTextLengthW(hwnd)
        title = ""
        if length > 0:
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
        proc_name = ""
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value:
            hproc = kernel32.OpenProcess(0x1000, False, pid.value)
            if hproc:
                try:
                    pbuf = ctypes.create_unicode_buffer(512)
                    psize = wintypes.DWORD(512)
                    if kernel32.QueryFullProcessImageNameW(hproc, 0, pbuf, ctypes.byref(psize)):
                        proc_name = pbuf.value.replace("\\", "/").rsplit("/", 1)[-1].lower()
                finally:
                    kernel32.CloseHandle(hproc)
        rect = wintypes.RECT()
        bounds = (0, 0, 0, 0)
        if user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            bounds = (int(rect.left), int(rect.top), int(rect.right - rect.left), int(rect.bottom - rect.top))
        return ForegroundWindowInfo(title=title, process_name=proc_name, rect=bounds)
    except Exception:
        return ForegroundWindowInfo(title="", process_name="")


def default_screen_grab_rgb() -> np.ndarray:
    """Capture primary monitor directly into memory as an RGB ndarray (never written to disk)."""
    import mss

    with mss.mss() as sct:
        mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        shot = sct.grab(mon)
        return np.array(Image.frombytes("RGB", shot.size, shot.rgb))


def _encode_png(rgb: np.ndarray, *, max_dim: int = 1280) -> bytes:
    img = Image.fromarray(rgb)
    img.thumbnail((max_dim, max_dim))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class LocalScreenAgent(QObject):
    """Coordinates GlowHud, optional classic drawer, PTT, Wake Call, screen capture, and local TTS."""

    result_ready = Signal(str, str)       # title, spoken_reply
    transcript_arrived = Signal(str)
    error_arrived = Signal(str)
    tts_finished = Signal()
    wake_triggered = Signal(str)          # optional trailing command
    level_changed = Signal(float)
    ptt_press_signal = Signal()
    ptt_release_signal = Signal()

    def __init__(
        self,
        settings: UserSettings,
        glow_hud: Any,
        drawer_hud: Any | None = None,
        *,
        overlay: Any | None = None,
        voice: Any | None = None,
        tts: TtsEngine | None = None,
        chat_brain: Any | None = None,
        wake_listener: WakeWordListener | None = None,
        screen_grabber: Callable[[], np.ndarray] = default_screen_grab_rgb,
        window_reader: Callable[[], ForegroundWindowInfo] = get_foreground_window_info,
        vlm_factory: Callable[[str, str], Any] | None = None,
        local_supervisor: Any | None = None,
        persist_settings: bool = True,
    ) -> None:
        super().__init__()
        self.settings = settings
        self.glow_hud = glow_hud
        self.drawer_hud = drawer_hud
        self.overlay = overlay
        self.voice = voice
        self.tts: TtsEngine = tts or build_local_tts(
            voice_name=settings.voice.tts_voice,
            rate=settings.voice.tts_rate,
            enabled=settings.voice.tts_enabled,
        )
        self.chat_brain = chat_brain
        self.wake_listener = wake_listener
        self.screen_grabber = screen_grabber
        self.window_reader = window_reader
        self._vlm_factory = vlm_factory or (lambda url, model: OpenAICompatVLM(url, model, timeout=25.0))
        self.local_supervisor = local_supervisor
        self._pending_supervisor_action: dict[str, Any] | None = None
        self._pending_supervisor_goal: str | None = None
        self._persist_settings = persist_settings
        self._pending_action_command: str | None = None
        self._pending_challenge: ConfirmationChallenge | None = None
        self._last_confirmation_method: str | None = None
        self._last_screen_summary = ""
        self._ptt_active = False

        # Restore persisted position without snap-back.
        self.mode = str(getattr(settings.local_agent, "mode", "observe_only") or "observe_only").strip().lower()
        if self.mode not in {"observe_only", "assist_overlay", "supervised_act"}:
            self.mode = "observe_only"
        self.glow_hud.set_saved_position(settings.window.pos_x, settings.window.pos_y)
        self.glow_hud.corner = settings.window.corner
        cloud_voice_ok = bool(getattr(settings.privacy, "allow_cloud_voice", False))
        voice_tag = "SARVAM" if (settings.voice.provider == "sarvam" and cloud_voice_ok) else "LOCAL"
        mode_tag = {"observe_only": "WATCH", "assist_overlay": "OVERLAY", "supervised_act": "SUPERVISED"}[self.mode]
        self.glow_hud._source_label = f"{mode_tag} · {voice_tag}"
        self.glow_hud.set_wake_enabled(settings.voice.wake_word_enabled)

        # Wire thread-safe Qt signals.
        self.result_ready.connect(self._on_result_ready)
        self.transcript_arrived.connect(self.handle_transcript)
        self.error_arrived.connect(self._on_error)
        self.tts_finished.connect(self._on_tts_finished)
        self.wake_triggered.connect(self._on_wake)
        self.level_changed.connect(self.glow_hud.set_audio_level)
        self.ptt_press_signal.connect(self.on_ptt_press)
        self.ptt_release_signal.connect(self.on_ptt_release)

        # Wire GlowHud controls.
        self.glow_hud.speak_pressed.connect(self.on_ptt_press)
        self.glow_hud.speak_released.connect(self.on_ptt_release)
        self.glow_hud.confirm_clicked.connect(lambda: self.confirm_pending_action(method="click"))
        if hasattr(self.glow_hud, "confirmation_expired"):
            self.glow_hud.confirmation_expired.connect(self._on_confirmation_expired)
        self.glow_hud.cancel_clicked.connect(self.cancel_active)
        self.glow_hud.stop_clicked.connect(self.cancel_active)
        self.glow_hud.wake_toggle_clicked.connect(self.toggle_wake_word)
        self.glow_hud.position_changed.connect(self._on_position_changed)
        if self.drawer_hud is not None:
            self.glow_hud.expand_drawer_clicked.connect(self.drawer_hud.summon)
            self.drawer_hud.position_changed.connect(self._on_position_changed)
            self.drawer_hud.submitted.connect(self.handle_transcript)
            if hasattr(self.drawer_hud, "perceive_clicked"):
                self.drawer_hud.perceive_clicked.connect(lambda: self.handle_transcript("What is on my screen?"))

        if self.voice is not None and hasattr(self.voice, "on_level"):
            self.voice.on_level = self.level_changed.emit

    def _on_position_changed(self, x: int, y: int, screen_name: str) -> None:
        self.settings.window.anchor = "free"
        self.settings.window.pos_x = int(x)
        self.settings.window.pos_y = int(y)
        self.settings.window.positions[screen_name] = [int(x), int(y)]
        if self._persist_settings:
            try:
                save_user_settings(self.settings)
            except Exception:
                pass

    def toggle_wake_word(self) -> None:
        enabled = not self.settings.voice.wake_word_enabled
        self.settings.voice.wake_word_enabled = enabled
        self.glow_hud.set_wake_enabled(enabled)
        if self.wake_listener is not None:
            if enabled:
                try:
                    self.wake_listener.start()
                except Exception as exc:
                    self.settings.voice.wake_word_enabled = False
                    self.glow_hud.set_wake_enabled(False)
                    self.error_arrived.emit(f"Wake mic unavailable: {exc}")
                    return
            else:
                self.wake_listener.stop()
        if self._persist_settings:
            try:
                save_user_settings(self.settings)
            except Exception:
                pass

    def _barge_in_stop(self) -> None:
        self.tts.stop()
        if self.wake_listener is not None:
            self.wake_listener.pause()

    def on_ptt_press(self) -> None:
        if self._ptt_active:
            return
        self._barge_in_stop()
        self._pending_action_command = None
        if self.voice is None:
            self.glow_hud.summon()
            self.glow_hud.set_state(
                "error",
                title="Microphone off",
                subtitle="Install local Whisper model or use drawer text input.",
                meta="Local only",
            )
            return
        try:
            self.glow_hud.summon()
            self.glow_hud.set_state("listening", subtitle="Listening… release when done.")
            self.voice.start()
            self._ptt_active = True
        except Exception as exc:
            self._ptt_active = False
            self.error_arrived.emit(str(exc))

    def on_ptt_release(self) -> None:
        if not self._ptt_active:
            return
        self._ptt_active = False
        self.glow_hud.set_state("running", title="Transcribing", subtitle="Local CPU speech…", step_index=1)
        self.voice.stop_and_transcribe_async(
            on_text=lambda text: self.transcript_arrived.emit(text),
            on_error=lambda exc: self.error_arrived.emit(str(exc)),
        )

    def _on_wake(self, trailing_command: str) -> None:
        self._barge_in_stop()
        self.glow_hud.summon()
        if trailing_command.strip():
            self.handle_transcript(trailing_command.strip())
        else:
            self.glow_hud.set_state("listening", subtitle="Yes? I'm looking at your screen.")
            self._speak("I'm listening.")

    def _resolve_local_vlm(self) -> tuple[Any | None, str]:
        url = (self.settings.local_agent.vlm_url or "").strip()
        model = (self.settings.local_agent.vlm_model or "").strip()
        if not url or not model:
            return None, "unconfigured"
        if not self.settings.privacy.allow_remote_vlm and not is_loopback_url(url):
            return None, "blocked_non_loopback"
        return self._vlm_factory(url, model), "configured"

    def analyze_screen(self, prompt: str) -> tuple[str, str]:
        """Capture current screen in memory, inspect window + modality + optional local VLM."""
        win = self.window_reader()
        rgb = self.screen_grabber()
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        info = inspect_and_normalize_thermal(rgb)
        modality = "thermal or grayscale" if info.is_thermal_like else "color RGB"
        contrast = round(info.p98 - info.p2, 1)
        win_label = win.title or win.process_name or "active desktop"
        is_cvat = "cvat" in win_label.lower()

        vlm, vlm_status = self._resolve_local_vlm()
        if vlm_status == "blocked_non_loopback":
            reply = (
                f"Blocked remote VLM URL by local privacy policy. On screen I see {win_label} "
                f"at {w} by {h} pixels, {modality}."
            )
            return "Privacy gate", reply

        if vlm is not None:
            try:
                png = _encode_png(info.normalized_u8 if info.needs_agc else rgb)
                res = vlm.ask_json(
                    png,
                    f"User asks: {prompt}. Return ONLY JSON: "
                    '{"summary": "<1-2 concise sentences describing what is on screen>", "task_hint": "<optional>"}.',
                )
                summary = str(res.get("summary") or "").strip()
                if summary:
                    self._last_screen_summary = summary
                    return ("CVAT on screen" if is_cvat else "Screen analysis"), summary
            except Exception:
                pass

        # Honest, natural spoken context (no raw log-dump phrasing).
        if is_cvat:
            base_context = f"You have CVAT open on {win_label}, showing {modality} imagery ({w} by {h}, {info.bit_depth}-bit)."
        else:
            base_context = f"Looking at {win_label}, {modality} view ({w} by {h}, {info.bit_depth}-bit)."
        cloud_voice_allowed = bool(getattr(self.settings.privacy, "allow_cloud_voice", False))
        if (
            self.chat_brain is not None
            and self.settings.voice.provider == "sarvam"
            and self.settings.voice.sarvam_chat_enabled
            and cloud_voice_allowed
        ):
            try:
                spoken = self.chat_brain.reply(prompt, screen_context=base_context)
                if spoken:
                    self._last_screen_summary = spoken
                    return ("CVAT · Sarvam" if is_cvat else "Sarvam reply"), spoken
            except Exception:
                pass
        if is_cvat:
            reply = f"Looks like you've got {win_label} open — {modality} view. Whenever you're ready, just tell me what you'd like to check."
        else:
            reply = f"I see {win_label} up on your screen right now, looking like {modality} imagery. If you want detailed scene descriptions offline, connect a local vision model when you're ready."
        self._last_screen_summary = reply
        return ("CVAT detected" if is_cvat else "Screen perceived"), reply

    def _on_confirmation_expired(self) -> None:
        self._pending_action_command = None
        self._pending_challenge = None
        self.glow_hud.set_state(
            "error",
            title="Confirmation expired",
            subtitle="Review expired. Request the action again.",
            meta="No action executed",
        )

    def _issue_local_challenge(self, command: str, *, ttl_seconds: int = 300) -> ConfirmationChallenge:
        ttl = max(1, min(int(ttl_seconds), 300))
        win = self.window_reader()
        scope = (win.title or win.process_name or "active screen").strip()[:22]
        digest = hashlib.sha256(f"{scope}|{command}".encode("utf-8")).hexdigest()
        rev = hashlib.sha256(f"{scope}|{time.time_ns()}".encode("utf-8")).hexdigest()
        return ConfirmationChallenge(
            nonce=secrets.token_hex(8),
            command=command,
            scope_label=scope,
            payload_digest=digest,
            base_revision=rev,
            expires_at_mono=time.monotonic() + ttl,
            ttl_seconds=ttl,
        )

    def handle_transcript(self, text: str) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            self.glow_hud.set_state("idle", subtitle="No speech detected. Try again.")
            if self.wake_listener is not None and self.settings.voice.wake_word_enabled:
                self.wake_listener.resume()
            return
        # Dual-factor verbal confirmation check (C3):
        # verbal confirmation NEVER authorizes anything without an active, unexpired on-screen ring.
        if is_strict_affirmative_phrase(cleaned):
            challenge = self._pending_challenge
            if challenge is None or self.glow_hud.state != "confirm":
                self.glow_hud.set_state(
                    "error",
                    title="Review required first",
                    subtitle="Verbal confirmation alone cannot authorize actions.",
                    meta="Nothing executed",
                )
                self._speak("Nothing's waiting on your okay right now — just tell me what you'd like to do first, and I'll put it up on screen to check.")
                return
            if challenge.is_expired():
                self._on_confirmation_expired()
                self._speak("That confirmation timed out. Go ahead and ask again whenever you're ready.")
                return
            self.confirm_pending_action(method="dual_factor_verbal", verbal_phrase=cleaned)
            return
        intent = classify_voice_intent(cleaned)
        if self.local_supervisor is not None and intent != "clear_overlay":
            self._run_supervisor_async(cleaned)
            return
        if intent == "clear_overlay":
            if self.overlay is not None:
                self.overlay.clear()
            self._on_result_ready("Overlay cleared", "Done — cleared those off your screen.")
            return
        if self.mode == "observe_only" and intent == "confirm_action":
            msg = (
                "I'm in watch-and-talk mode right now, so I can look at the screen and answer questions, "
                "not click, type, overlay, or change anything."
            )
            self.glow_hud.summon()
            self._on_result_ready("Watch & Talk only", msg)
            return
        if intent == "confirm_action":
            challenge = self._issue_local_challenge(cleaned)
            self._pending_action_command = cleaned
            self._pending_challenge = challenge
            self.glow_hud.summon()
            self.glow_hud.set_state(
                "confirm",
                quote=cleaned,
                subtitle="Review scope, then click Confirm or say Confirm.",
                scope=challenge.scope_label,
                digest=challenge.payload_digest,
                revision=challenge.base_revision,
                expires_in_seconds=challenge.ttl_seconds,
                step_index=2,
            )
            self._speak(f"Please confirm on screen when you're ready — {cleaned}")
            return
        self._run_screen_analysis_async(cleaned)

    def segment_screen(self, prompt: str) -> tuple[str, str]:
        """Run deterministic salient/thermal mask proposals and paint onto click-through Overlay."""
        rgb = self.screen_grabber()
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        proposals, stats = propose_salient_regions(rgb)
        if self.overlay is not None:
            self.overlay.set_image_size(w, h)
            self.overlay.show_frame(0, proposals, len(proposals), len(proposals))
            self.overlay.show()
        count = stats["count"]
        modality = "thermal" if stats["modality"] == "thermal_ir" else "RGB"
        if count == 0:
            return "No regions found", f"Nothing high-contrast really jumped out in that {modality} frame."
        reply = (
            f"I put up {count} rough {modality} highlight{'s' if count != 1 else ''} for you to check — "
            "just quick local previews, not a trained detector. Say clear overlay whenever you want them gone."
        )
        return f"{count} region{'s' if count != 1 else ''} overlaid", reply

    def _run_supervisor_async(self, goal: str, *, confirmed_pending: dict[str, Any] | None = None) -> None:
        self.glow_hud.summon()
        self.glow_hud.set_state("running", title="Thinking & looking", subtitle=goal, step_index=1)

        def _worker() -> None:
            try:
                def _on_step(st) -> None:
                    tname = st.decision.get("tool_name")
                    if tname:
                        self.glow_hud.set_state("running", title=f"Running {tname}", subtitle=goal, step_index=2)

                trace = self.local_supervisor.run_goal(
                    goal,
                    max_steps=6,
                    mode=self.mode,
                    auto_execute_reversible=(self.mode == "supervised_act"),
                    confirmed_pending=confirmed_pending,
                    on_step=_on_step,
                )
                if trace.status == "unavailable":
                    # Honest fallback to lightweight telemetry if llama-server isn't started yet.
                    title, reply = self.analyze_screen(goal)
                    self.result_ready.emit(title, reply)
                    return
                if trace.status == "awaiting_confirmation" and trace.pending_confirmation is not None:
                    self._pending_supervisor_action = trace.pending_confirmation
                    self._pending_supervisor_goal = goal
                    challenge = self._issue_local_challenge(
                        f"{trace.pending_confirmation['tool_name']}: {trace.pending_confirmation.get('arguments', {})}"
                    )
                    self._pending_action_command = challenge.command
                    self._pending_challenge = challenge
                    self.glow_hud.set_state(
                        "confirm",
                        quote=trace.pending_confirmation["tool_name"],
                        subtitle=trace.spoken_reply,
                        scope=challenge.scope_label,
                        digest=challenge.payload_digest,
                        revision=challenge.base_revision,
                        expires_in_seconds=challenge.ttl_seconds,
                        step_index=2,
                    )
                    self._speak(f"Please confirm on screen: {trace.spoken_reply}")
                    return
                title = "Done" if trace.status == "completed" else trace.status.replace("_", " ").title()
                self.result_ready.emit(title, trace.spoken_reply)
            except Exception as exc:
                self.error_arrived.emit(f"Local agent error: {exc}")

        threading.Thread(target=_worker, name="pvh-local-sup", daemon=True).start()

    def confirm_pending_action(
        self,
        *,
        method: str = "click",
        verbal_phrase: str = "",
    ) -> None:
        challenge = self._pending_challenge
        cmd = self._pending_action_command
        if self.mode == "observe_only":
            self._pending_action_command = None
            self._pending_challenge = None
            self._pending_supervisor_action = None
            self._pending_supervisor_goal = None
            self._on_result_ready(
                "Watch & Talk only",
                "I'm in watch-and-talk mode right now — no actions or overlays can run.",
            )
            return
        if challenge is None or not cmd or self.glow_hud.state != "confirm":
            self._pending_action_command = None
            self._pending_challenge = None
            self._pending_supervisor_action = None
            self._pending_supervisor_goal = None
            self.glow_hud.set_state("error", title="No active review", subtitle="On-screen review is required first.", meta="Nothing executed")
            return
        if challenge.is_expired():
            self._on_confirmation_expired()
            return
        if method == "verbal_only":
            self._pending_action_command = None
            self._pending_challenge = None
            self._pending_supervisor_action = None
            self._pending_supervisor_goal = None
            self.glow_hud.set_state("error", title="Review required", subtitle="Verbal-only confirmation is blocked.", meta="Nothing executed")
            return
        if method == "dual_factor_verbal" and not is_strict_affirmative_phrase(verbal_phrase):
            return
        sup_pending = self._pending_supervisor_action
        sup_goal = self._pending_supervisor_goal
        self._pending_action_command = None
        self._pending_challenge = None
        self._pending_supervisor_action = None
        self._pending_supervisor_goal = None
        self._last_confirmation_method = method
        if sup_pending is not None and sup_goal and self.local_supervisor is not None:
            self._run_supervisor_async(sup_goal, confirmed_pending=sup_pending)
            return
        low = cmd.lower()
        if any(tok in low for tok in ("segment", "mask", "box", "region", "target")):
            self.glow_hud.summon()
            self.glow_hud.set_state("running", title="Segmenting screen", subtitle=cmd, step_index=2)

            def _seg_worker() -> None:
                try:
                    title, reply = self.segment_screen(cmd)
                    self.result_ready.emit(title, reply)
                except Exception as exc:
                    self.error_arrived.emit(f"Local segmentation failed: {exc}")

            threading.Thread(target=_seg_worker, name="pvh-local-seg", daemon=True).start()
            return
        self._run_screen_analysis_async(cmd)

    def _run_screen_analysis_async(self, prompt: str) -> None:
        self.glow_hud.summon()
        self.glow_hud.set_state("running", title="Looking at screen", subtitle=prompt, step_index=1)

        def _worker() -> None:
            try:
                title, reply = self.analyze_screen(prompt)
                self.result_ready.emit(title, reply)
            except Exception as exc:
                self.error_arrived.emit(f"Screen inspection failed: {exc}")

        threading.Thread(target=_worker, name="pvh-local-screen", daemon=True).start()

    def _on_result_ready(self, title: str, reply: str) -> None:
        if self.drawer_hud is not None:
            self.drawer_hud.set_status(reply)
        self.glow_hud.set_state("speaking", title=title, subtitle=reply, step_index=3)
        self._speak(reply)

    def _speak(self, text: str) -> None:
        if not self.settings.voice.tts_enabled:
            self.tts_finished.emit()
            return
        if self.wake_listener is not None:
            self.wake_listener.pause()
        try:
            self.tts.speak(text, on_done=self.tts_finished.emit, on_error=self.error_arrived.emit)
        except TypeError:
            self.tts.speak(text, on_done=self.tts_finished.emit)

    def _on_tts_finished(self) -> None:
        if self.glow_hud.state == "speaking":
            self.glow_hud.set_state("idle", title="Project Vision", subtitle="Ready · voice or drawer", step_index=0)
        if self.wake_listener is not None and self.settings.voice.wake_word_enabled:
            self.wake_listener.resume()

    def _on_error(self, message: str) -> None:
        self.glow_hud.set_state("error", title="Needs attention", subtitle=message, meta="Local only")
        if self.wake_listener is not None and self.settings.voice.wake_word_enabled:
            self.wake_listener.resume()

    def cancel_active(self) -> None:
        self._pending_action_command = None
        self._pending_challenge = None
        self._pending_supervisor_action = None
        self._pending_supervisor_goal = None
        self._ptt_active = False
        if self.local_supervisor is not None:
            try:
                self.local_supervisor.abort()
            except Exception:
                pass
        self.tts.stop()
        if self.voice is not None and hasattr(self.voice, "cancel"):
            self.voice.cancel()
        self.glow_hud.set_state("idle", title="Project Vision", subtitle="Canceled · ready", step_index=0)
        if self.wake_listener is not None and self.settings.voice.wake_word_enabled:
            self.wake_listener.resume()
