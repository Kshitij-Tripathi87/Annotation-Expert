"""Local English push-to-talk speech-to-text. Nothing leaves the machine.

Default configuration targets laptop CPU INT8 (``base.en``) so the workstation GPU
remains free for development. Supports explicit local model paths with
``local_files_only=True`` so HUD startup never silently downloads models.
No raw audio is saved to disk.
"""
from __future__ import annotations

import io
import threading
import time
import wave
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np


class VoiceError(RuntimeError):
    """Raised when audio capture or local transcription fails."""


class VoiceDeviceError(VoiceError):
    """Raised when the microphone device cannot be opened or read."""


class EmptyAudioError(VoiceError):
    """Raised when a recording contains no usable speech samples."""


def _load_sounddevice():
    try:
        return import_module("sounddevice")
    except Exception as exc:
        raise VoiceDeviceError(f"sounddevice is unavailable: {exc}") from exc


def list_input_devices() -> list[dict[str, Any]]:
    """Enumerate available microphone input devices without opening a stream."""
    sd = _load_sounddevice()
    devices = sd.query_devices()
    default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
    out: list[dict[str, Any]] = []
    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) > 0:
            out.append(
                {
                    "index": idx,
                    "name": str(dev.get("name", f"Device {idx}")),
                    "channels": int(dev.get("max_input_channels", 1)),
                    "default": idx == default_in,
                }
            )
    return out


class PushToTalkVoice:
    """Ergonomic press-and-hold push-to-talk recorder and local background transcriber."""

    def __init__(
        self,
        *,
        model_size: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str = "en",
        sample_rate: int = 16000,
        max_seconds: float = 12.0,
        input_device: int | str | None = None,
        local_model_path: str | Path | None = None,
        local_files_only: bool = True,
        on_level: Callable[[float], None] | None = None,
        min_rms: float = 0.004,
        model_factory: Callable[[], Any] | None = None,
        sd_module: Any | None = None,
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.sample_rate = int(sample_rate)
        self.max_seconds = float(max(1.0, min(max_seconds, 30.0)))
        self.input_device = input_device
        self.local_model_path = str(local_model_path) if local_model_path else None
        self.local_files_only = bool(local_files_only)
        self.on_level = on_level
        self.min_rms = float(min_rms)
        self._model_factory = model_factory
        self._sd = sd_module

        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._stream: Any = None
        self._recording = False
        self._cancelled = False
        self._started_at = 0.0
        self._current_level = 0.0
        self._model: Any = None
        self._max_timer: threading.Timer | None = None

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    @property
    def current_level(self) -> float:
        with self._lock:
            return self._current_level

    def _sounddevice(self):
        return self._sd if self._sd is not None else _load_sounddevice()

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        if self._model_factory is not None:
            self._model = self._model_factory()
            return self._model
        try:
            whisper = import_module("faster_whisper")
            target = self.local_model_path or self.model_size
            self._model = whisper.WhisperModel(
                target,
                device=self.device,
                compute_type=self.compute_type,
                local_files_only=self.local_files_only,
            )
            return self._model
        except Exception as exc:
            raise VoiceError(f"Could not load local speech model ({self.model_size}): {exc}") from exc

    def _audio_callback(self, indata, _frames, _time_info, _status) -> None:
        chunk = np.asarray(indata, dtype=np.float32)
        if chunk.ndim > 1:
            chunk = chunk[:, 0]
        chunk = chunk.copy()
        rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
        level = min(1.0, rms * 10.0)
        with self._lock:
            if not self._recording:
                return
            self._chunks.append(chunk)
            self._current_level = level
        if self.on_level is not None:
            try:
                self.on_level(level)
            except Exception:
                pass

    def start(self) -> None:
        """Open the microphone and begin recording while PTT is held.

        Starts the audio stream outside ``self._lock`` so backends that fire the
        callback synchronously inside ``stream.start()`` never deadlock.
        """
        sd = self._sounddevice()
        with self._lock:
            if self._recording:
                raise RuntimeError("Push-to-talk recording already active")
            self._chunks = []
            self._cancelled = False
            self._current_level = 0.0
            try:
                stream = sd.InputStream(
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="float32",
                    device=self.input_device,
                    callback=self._audio_callback,
                )
            except Exception as exc:
                raise VoiceDeviceError(f"Microphone unavailable: {exc}") from exc
            self._stream = stream
            self._recording = True
            self._started_at = time.monotonic()

        # Start outside the lock to prevent callback deadlock.
        try:
            stream.start()
        except Exception as exc:
            with self._lock:
                self._stream = None
                self._recording = False
                self._chunks = []
            raise VoiceDeviceError(f"Microphone unavailable: {exc}") from exc

        with self._lock:
            if self._recording and self._stream is stream:
                timer = threading.Timer(self.max_seconds, self._on_max_duration)
                timer.daemon = True
                self._max_timer = timer
                timer.start()

    def _on_max_duration(self) -> None:
        self._close_stream()

    def _close_stream(self) -> np.ndarray:
        with self._lock:
            timer = self._max_timer
            self._max_timer = None
            stream = self._stream
            self._stream = None
            self._recording = False
            self._current_level = 0.0
            chunks = list(self._chunks)
            self._chunks = []
        if timer is not None:
            timer.cancel()
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks)

    def stop(self) -> np.ndarray:
        """Stop recording immediately and release the microphone; returns in-memory PCM only."""
        audio = self._close_stream()
        if self.on_level is not None:
            try:
                self.on_level(0.0)
            except Exception:
                pass
        return audio

    def cancel(self) -> None:
        """Abort an active recording and discard buffered audio immediately."""
        with self._lock:
            self._cancelled = True
        self._close_stream()
        if self.on_level is not None:
            try:
                self.on_level(0.0)
            except Exception:
                pass

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe an in-memory float32 PCM buffer without persisting audio."""
        with self._lock:
            if self._cancelled:
                self._cancelled = False
                return ""
        if audio is None or audio.size == 0:
            raise EmptyAudioError("No audio captured. Hold the microphone button while speaking.")
        rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        if rms < self.min_rms:
            raise EmptyAudioError("Recording was too quiet. Speak closer to the microphone.")
        model = self._ensure_model()
        segments, _ = model.transcribe(audio, language=self.language, vad_filter=True)
        text = " ".join(s.text.strip() for s in segments).strip()
        if not text:
            raise EmptyAudioError("No English speech was recognized. Try again or type the command.")
        return text

    def stop_and_transcribe(self) -> str:
        """Convenience helper stopping the stream and transcribing in memory."""
        audio = self.stop()
        return self.transcribe(audio)

    def transcribe_async(
        self,
        audio: np.ndarray,
        on_done: Callable[[str], None],
        on_error: Callable[[Exception], None],
    ) -> threading.Thread:
        """Run local transcription off the UI thread."""
        def _worker() -> None:
            try:
                text = self.transcribe(audio)
                on_done(text)
            except Exception as exc:
                on_error(exc)

        thread = threading.Thread(target=_worker, name="pvh-voice-transcribe", daemon=True)
        thread.start()
        return thread


class VoiceInput:
    """Backward-compatible wrapper supporting both one-shot and held PTT lifecycles."""

    def __init__(
        self,
        model_size: str | None = "base.en",
        device: str = "cpu",
        language: str | None = "en",
        sample_rate: int = 16000,
        compute_type: str = "int8",
        max_seconds: float = 12.0,
        local_files_only: bool = True,
    ):
        self.model = None
        if model_size:
            whisper = import_module("faster_whisper")
            self.model = whisper.WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
                local_files_only=local_files_only,
            )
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
        sd = _load_sounddevice()

        with self._lock:
            if self._stream is not None:
                raise RuntimeError("Push-to-talk recording is already active")
            self._chunks = []
            self._captured_samples = 0
            self._started_at = time.monotonic()

            def callback(indata, _frames, _time_info, _status):
                # Device status flags are intentionally not exposed to the transcript.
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

    def record(self, max_seconds: float = 10.0, silence_seconds: float = 1.0, threshold: float = 0.01) -> np.ndarray:
        sd = _load_sounddevice()
        block = int(self.sr * 0.1)
        chunks, quiet, spoke = [], 0, False
        with sd.InputStream(samplerate=self.sr, channels=1, dtype="float32") as stream:
            for _ in range(int(max_seconds * 10)):
                data, _ = stream.read(block)
                level = float(np.abs(data).mean())
                chunks.append(data[:, 0])
                if level > threshold:
                    spoke, quiet = True, 0
                elif spoke:
                    quiet += 1
                    if quiet >= int(silence_seconds * 10):
                        break
        return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)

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
        sd = _load_sounddevice()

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
        sd = _load_sounddevice()

        duration = min(max_seconds or self.max_seconds, self.max_seconds)
        audio = sd.rec(
            int(duration * self.sr), samplerate=self.sr, channels=1, dtype="float32"
        )
        sd.wait()
        return self.transcribe(audio[:, 0])
