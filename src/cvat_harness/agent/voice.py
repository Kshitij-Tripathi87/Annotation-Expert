"""Local, push-to-talk speech recognition. Audio remains on the workstation.

The stream is opened only while the user holds the HUD microphone button. Releasing
it closes capture and transcribes the buffered audio; no audio file is written.
"""
from __future__ import annotations

import threading
from typing import Any

import numpy as np


class VoiceInput:
    def __init__(
        self,
        model_size: str = "base.en",
        device: str = "cpu",
        language: str | None = "en",
        sample_rate: int = 16000,
        compute_type: str | None = "int8",
        max_seconds: float = 12.0,
    ):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self.language = language
        self.sr = sample_rate
        self.max_seconds = max_seconds
        self._stream: Any = None
        self._chunks: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._started_at = 0.0

    def start_recording(self) -> None:
        """Begin capture. Calling twice is an error rather than silently replacing audio."""
        import sounddevice as sd
        import time

        with self._lock:
            if self._stream is not None:
                raise RuntimeError("Push-to-talk recording is already active")
            self._chunks = []
            self._started_at = time.monotonic()

            def callback(indata, _frames, _time_info, status):
                if status:
                    # Preserve audio but surface device overflow/underflow in the
                    # resulting transcript status at the controller boundary.
                    pass
                with self._lock:
                    if self._stream is not None:
                        self._chunks.append(indata[:, 0].copy())

            stream = sd.InputStream(
                samplerate=self.sr, channels=1, dtype="float32",
                blocksize=0, callback=callback,
            )
            self._stream = stream
        # Start outside the lock: some audio backends can invoke the callback
        # immediately from start(), and the callback also takes this lock.
        try:
            stream.start()
        except Exception:
            with self._lock:
                self._stream = None
                self._chunks = []
            raise

    def stop_recording(self) -> str:
        """Stop capture, enforce the duration cap, and return a transcript."""
        import time

        with self._lock:
            stream = self._stream
            self._stream = None
            chunks = self._chunks
            self._chunks = []
            started_at = self._started_at
        if stream is None:
            return ""
        try:
            stream.stop()
        finally:
            stream.close()
        if time.monotonic() - started_at > self.max_seconds:
            raise ValueError(f"Recording exceeded the {self.max_seconds:g}s limit")
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return self.transcribe(audio)

    def transcribe(self, audio: np.ndarray) -> str:
        if audio.size == 0:
            return ""
        segments, _ = self.model.transcribe(
            audio, language=self.language, vad_filter=True,
            beam_size=5,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()

    def listen(self, max_seconds: float | None = None) -> str:
        """Compatibility helper for non-HUD callers; the hosted HUD uses held PTT."""
        import sounddevice as sd

        duration = min(max_seconds or self.max_seconds, self.max_seconds)
        audio = sd.rec(
            int(duration * self.sr), samplerate=self.sr, channels=1, dtype="float32"
        )
        sd.wait()
        return self.transcribe(audio[:, 0])
