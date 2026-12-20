"""Offline local voice synthesis (TTS) with instant barge-in cancellation.

Uses built-in Windows SAPI5 (``System.Speech.Synthesis``) with text streamed strictly over
UTF-8 stdin — never interpolated into a shell command line — so zero credentials, zero
external downloads, and zero shell-injection exposure exist.
"""
from __future__ import annotations

import re
import subprocess
import sys
import threading
from collections.abc import Callable
from typing import Protocol

MAX_TTS_CHARS = 600
_MARKDOWN_NOISE_RE = re.compile(r"[*_`#]+")
_BULLET_PREFIX_RE = re.compile(r"(?m)^\s*[-•]\s+")


class TtsEngine(Protocol):
    @property
    def is_speaking(self) -> bool: ...
    def speak(self, text: str, *, on_done: Callable[[], None] | None = None) -> None: ...
    def stop(self) -> None: ...
    def list_voices(self) -> list[str]: ...


def sanitize_spoken_text(text: str, *, max_chars: int = MAX_TTS_CHARS) -> str:
    """Strip markdown artifacts and normalize whitespace so TTS speaks naturally."""
    raw = (text or "").replace("\x00", " ")
    raw = _BULLET_PREFIX_RE.sub("", raw)
    raw = _MARKDOWN_NOISE_RE.sub("", raw)
    cleaned = " ".join(raw.split()).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 1].rstrip() + "…"
    return cleaned


class SilentTts:
    """No-op TTS adapter for headless CI and non-Windows test runs."""

    def __init__(self) -> None:
        self.spoken: list[str] = []
        self._speaking = False

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def speak(self, text: str, *, on_done: Callable[[], None] | None = None) -> None:
        clean = sanitize_spoken_text(text)
        if clean:
            self.spoken.append(clean)
        if on_done is not None:
            on_done()

    def stop(self) -> None:
        self._speaking = False

    def list_voices(self) -> list[str]:
        return []


class WindowsSapiTts:
    """Basic built-in Windows SAPI5 offline fallback (mechanical timbre; zero downloads)."""

    is_neural = False

    def __init__(self, *, voice_name: str = "", rate: int = 0) -> None:
        self.voice_name = voice_name.strip()
        self.rate = max(-10, min(10, int(rate)))
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._speaking = False

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking

    def list_voices(self) -> list[str]:
        if sys.platform != "win32":
            return []
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name }; "
            "$s.Dispose()"
        )
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                stderr=subprocess.DEVNULL,
                timeout=8,
            )
            return [ln.strip() for ln in out.decode("utf-8", errors="ignore").splitlines() if ln.strip()]
        except Exception:
            return []

    def stop(self) -> None:
        """Immediately interrupt active utterance (safe to call from any thread)."""
        with self._lock:
            proc = self._proc
            self._proc = None
            self._speaking = False
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _build_script(self) -> str:
        # Read both voice selection and spoken text via environment / stdin (zero interpolation).
        return (
            "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; "
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.Rate = [int]$env:PVH_TTS_RATE; "
            "if ($env:PVH_TTS_VOICE) { try { $s.SelectVoice($env:PVH_TTS_VOICE) } catch {} }; "
            "$t = [Console]::In.ReadToEnd(); "
            "if ($t.Trim().Length -gt 0) { $s.Speak($t) }; "
            "$s.Dispose()"
        )

    def speak(self, text: str, *, on_done: Callable[[], None] | None = None) -> None:
        clean = sanitize_spoken_text(text)
        if not clean:
            if on_done is not None:
                on_done()
            return
        self.stop()
        if sys.platform != "win32":
            if on_done is not None:
                on_done()
            return

        def _worker() -> None:
            import os

            env = dict(os.environ)
            env["PVH_TTS_RATE"] = str(self.rate)
            env["PVH_TTS_VOICE"] = self.voice_name
            proc: subprocess.Popen[bytes] | None = None
            try:
                proc = subprocess.Popen(
                    ["powershell", "-NoProfile", "-NonInteractive", "-Command", self._build_script()],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=env,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                with self._lock:
                    self._proc = proc
                    self._speaking = True
                if proc.stdin is not None:
                    proc.stdin.write(clean.encode("utf-8"))
                    proc.stdin.close()
                proc.wait()
            except Exception:
                pass
            finally:
                with self._lock:
                    if self._proc is proc:
                        self._proc = None
                        self._speaking = False
                if on_done is not None:
                    on_done()

        threading.Thread(target=_worker, name="pvh-sapi-tts", daemon=True).start()


def build_local_tts(*, voice_name: str = "", rate: int = 0, enabled: bool = True) -> TtsEngine:
    if not enabled or sys.platform != "win32":
        return SilentTts()
    return WindowsSapiTts(voice_name=voice_name, rate=rate)
