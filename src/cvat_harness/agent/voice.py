"""Local, push-to-talk speech recognition. Audio remains on the workstation.

The stream is opened only while the user holds the HUD microphone button. Releasing
it closes capture and transcribes the buffered audio; no audio file is written.
"""
from __future__ import annotations

import io
import threading
import wave
from typing import Any

import numpy as np


class VoiceInput:
    def __init__(
        self,
        model_size: str | None = "base.en",
        device: str = "cpu",
        language: str | None = "en",
        sample_rate: int = 16000,
        compute_type: str | None = "int8",
        max_seconds: float = 12.0,
    ):
        self.model = None
        if model_size:
            from faster_whisper import WhisperModel
            self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self.has_local_model = self.model is not None
        self.language = language
        self.sr = sample_rate
        self.max_seconds = max_seconds
        self._stream: Any = None
        self._chunks: list[np.ndarray] = []
        self._captured_samples = 0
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
            self._captured_samples = 0
            self._started_at = time.monotonic()

            def callback(indata, _frames, _time_info, status):
                if status:
                    # Device status is not safe to treat as transcript content. The
                    # sample-count bound still applies; a future UI can surface a
                    # separate microphone health event without exposing device details.
                with self._lock:
                    if self._stream is not None:
                        remaining = max(int(self.max_seconds * self.sr) - self._captured_samples, 0)
                        if remaining:
                            chunk = indata[:remaining, 0].copy()
                            self._chunks.append(chunk)
                            self._captured_samples += len(chunk)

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
                self._captured_samples = 0
            try:
                stream.close()
            except Exception:
                pass
            raise

    def _stop_capture(self) -> np.ndarray:
        """Close the input stream and return captured samples without writing a file."""
        import time

        with self._lock:
            stream = self._stream
            self._stream = None
            chunks = self._chunks
            self._chunks = []
            self._captured_samples = 0
            started_at = self._started_at
        if stream is None:
            return np.zeros(0, dtype=np.float32)
        try:
            stream.stop()
        finally:
            stream.close()
        if time.monotonic() - started_at > self.max_seconds + 0.25:
            raise ValueError(f"Recording exceeded the {self.max_seconds:g}s limit")
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

    def stop_recording_audio(self) -> bytes:
        """Stop capture and encode bounded mono PCM WAV in memory for hosted ASR."""
        audio = self._stop_capture()
        if audio.size == 0:
            return b""
        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(self.sr)
            wav.writeframes(pcm.tobytes())
        return buffer.getvalue()

    def stop_recording(self) -> str:
        """Stop capture and transcribe locally when a local model was provisioned."""
        return self.transcribe(self._stop_capture())

    def transcribe(self, audio: np.ndarray) -> str:
        if audio.size == 0:
            return ""
        if self.model is None:
            raise RuntimeError("No local speech model is configured; use hosted transcription")
        segments, _ = self.model.transcribe(
            audio, language=self.language, vad_filter=True,
            beam_size=5,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()

    @staticmethod
    def play_wav(payload: bytes) -> None:
        """Play a bounded PCM WAV response using the existing sounddevice dependency."""
        import sounddevice as sd

        if not payload or len(payload) > 5_000_000:
            raise ValueError("Speech output is empty or exceeds the 5 MB limit")
        with wave.open(io.BytesIO(payload), "rb") as wav:
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            sample_rate = wav.getframerate()
            frames = wav.readframes(wav.getnframes())
        if sample_width != 2 or channels not in (1, 2) or not frames:
            raise ValueError("Speech output must be non-empty PCM16 mono or stereo WAV")
        samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        if channels == 2:
            samples = samples.reshape(-1, 2)
        sd.play(samples, samplerate=sample_rate, blocking=True)

    def listen(self, max_seconds: float | None = None) -> str:
        """Compatibility helper for non-HUD callers; the hosted HUD uses held PTT."""
        import sounddevice as sd

        duration = min(max_seconds or self.max_seconds, self.max_seconds)
        audio = sd.rec(
            int(duration * self.sr), samplerate=self.sr, channels=1, dtype="float32"
        )
        sd.wait()
        return self.transcribe(audio[:, 0])
