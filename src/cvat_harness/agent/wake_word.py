"""Opt-in, local-only VAD-gated wake-word listener (in-memory audio, zero disk writes).

Stays silent/idle until RMS voice activity exceeds threshold, then transcribes the trailing
in-memory window using local CPU INT8 Whisper. Always paused during active PTT and TTS
playback to avoid self-triggering loops.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower()).strip()


def match_wake_phrase(transcript: str, phrase: str = "hey vision") -> tuple[bool, str]:
    """Return ``(matched, trailing_command)`` when transcript starts with or contains wake phrase."""
    norm_text = " ".join(_normalize(transcript).split())
    norm_phrase = " ".join(_normalize(phrase).split())
    if not norm_text or not norm_phrase:
        return False, ""
    if norm_text == norm_phrase:
        return True, ""
    idx = norm_text.find(norm_phrase)
    if idx == -1:
        return False, ""
    tail = norm_text[idx + len(norm_phrase) :].strip()
    return True, tail


class WakeWordListener:
    """Background sliding-window wake-call detector using injected or local sounddevice + ASR."""

    def __init__(
        self,
        *,
        phrase: str = "hey vision",
        transcribe_fn: Callable[[np.ndarray], str],
        on_wake: Callable[[str], None],
        sample_rate: int = 16000,
        window_seconds: float = 2.2,
        rms_threshold: float = 0.018,
        cooldown_seconds: float = 2.5,
        sd_module: Any | None = None,
        input_device: int | str | None = None,
    ) -> None:
        self.phrase = phrase.strip() or "hey vision"
        self.transcribe_fn = transcribe_fn
        self.on_wake = on_wake
        self.sample_rate = int(sample_rate)
        self.window_seconds = float(max(1.0, min(window_seconds, 5.0)))
        self.rms_threshold = float(rms_threshold)
        self.cooldown_seconds = float(cooldown_seconds)
        self._sd = sd_module
        self.input_device = input_device

        self._max_samples = int(self.sample_rate * self.window_seconds)
        self._ring: deque[np.ndarray] = deque()
        self._ring_samples = 0
        self._lock = threading.Lock()
        self._paused = False
        self._running = False
        self._last_trigger = 0.0
        self._stream: Any = None
        self._worker: threading.Thread | None = None
        self._speech_event = threading.Event()

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_paused(self) -> bool:
        return self._paused

    def pause(self) -> None:
        with self._lock:
            self._paused = True
            self._ring.clear()
            self._ring_samples = 0

    def resume(self) -> None:
        with self._lock:
            self._paused = False
            self._ring.clear()
            self._ring_samples = 0

    def feed_audio(self, chunk: np.ndarray) -> bool:
        """Push one float32 mono chunk into the VAD-gated ring buffer; returns True if speech detected."""
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return False
        rms = float(np.sqrt(np.mean(np.square(arr))))
        with self._lock:
            if self._paused:
                return False
            self._ring.append(arr.copy())
            self._ring_samples += arr.size
            while self._ring_samples > self._max_samples and self._ring:
                old = self._ring.popleft()
                self._ring_samples -= old.size
        if rms >= self.rms_threshold:
            self._speech_event.set()
            return True
        return False

    def process_pending_window(self) -> tuple[bool, str]:
        """Synchronously inspect the buffered window (used by background worker and unit tests)."""
        now = time.monotonic()
        with self._lock:
            if self._paused or (now - self._last_trigger) < self.cooldown_seconds or self._ring_samples < int(self.sample_rate * 0.4):
                return False, ""
            audio = np.concatenate(list(self._ring)) if self._ring else np.zeros(0, dtype=np.float32)
        if audio.size == 0:
            return False, ""
        text = self.transcribe_fn(audio)
        matched, tail = match_wake_phrase(text, self.phrase)
        if matched:
            with self._lock:
                self._last_trigger = time.monotonic()
                self._ring.clear()
                self._ring_samples = 0
            self.on_wake(tail)
            return True, tail
        return False, ""

    def start(self) -> None:
        if self._running:
            return
        if self._sd is None:
            from .voice import _load_sounddevice

            sd = _load_sounddevice()
        else:
            sd = self._sd

        def _cb(indata, _frames, _time_info, _status):
            self.feed_audio(indata[:, 0] if indata.ndim == 2 else indata)

        self._running = True
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            device=self.input_device,
            callback=_cb,
        )
        self._stream.start()

        def _loop() -> None:
            while self._running:
                if self._speech_event.wait(timeout=0.35):
                    self._speech_event.clear()
                    time.sleep(0.35)  # allow trailing wake words to settle cleanly
                    if not self._running:
                        break
                    try:
                        self.process_pending_window()
                    except Exception:
                        pass

        self._worker = threading.Thread(target=_loop, name="pvh-wake-word", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._running = False
        self._speech_event.set()
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()
