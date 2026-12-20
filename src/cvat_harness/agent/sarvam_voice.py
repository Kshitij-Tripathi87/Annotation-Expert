"""Local desktop adapters for Sarvam AI speech-to-text, text-to-speech, and conversation.

Uses the official ``sarvamai`` SDK with ``SARVAM_API_KEY`` loaded from the environment or
project ``.env``. Never hardcodes, logs, or prints the API key, and never writes raw audio
to disk.
"""
from __future__ import annotations

import base64
import io
import os
import threading
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .tts import sanitize_spoken_text
from .voice import EmptyAudioError, VoiceDeviceError, VoiceError, _load_sounddevice

DEFAULT_STT_MODEL = "saaras:v4"
DEFAULT_TTS_MODEL = "bulbul:v4-flash"
DEFAULT_TTS_SPEAKER = "simran_en_customer"
DEFAULT_TTS_LANGUAGE = "en-IN"
DEFAULT_CHAT_MODEL = "sarvam-105b-conversations"


def load_sarvam_api_key(env_path: str | Path | None = None) -> str:
    """Resolve SARVAM_API_KEY from environment or local .env without printing it."""
    key = os.environ.get("SARVAM_API_KEY", "").strip()
    if key:
        return key
    candidates = [Path(env_path)] if env_path else [Path.cwd() / ".env", Path(__file__).resolve().parents[3] / ".env"]
    for p in candidates:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("SARVAM_API_KEY="):
                val = s.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    return ""


def _make_client(api_key: str | None = None, *, timeout: float = 25.0):
    key = (api_key or load_sarvam_api_key()).strip()
    if not key:
        raise VoiceError("SARVAM_API_KEY is not set; paste it into .env or switch Voice Provider to 'local'.")
    from sarvamai import SarvamAI

    return SarvamAI(api_subscription_key=key, timeout=timeout)


def _encode_wav_pcm16(audio: np.ndarray, sample_rate: int = 16000) -> bytes:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(sample_rate))
        wav.writeframes(pcm.tobytes())
    return buf.getvalue()


class SarvamVoiceStt:
    """Push-to-talk recorder sending in-memory mono 16 kHz WAV to Sarvam ``saaras:v4``."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        mode: str = "codemix",
        sample_rate: int = 16000,
        max_seconds: float = 12.0,
        input_device: int | str | None = None,
        on_level: Callable[[float], None] | None = None,
        min_rms: float = 0.004,
        keyterms: list[str] | None = None,
        sd_module: Any | None = None,
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._api_key = api_key
        self.mode = mode if mode in {"transcribe", "codemix", "verbatim", "translit", "translate"} else "codemix"
        self.sample_rate = int(sample_rate)
        self.max_seconds = float(max(1.0, min(max_seconds, 12.0)))
        self.input_device = input_device
        self.on_level = on_level
        self.min_rms = float(min_rms)
        self.keyterms = list(keyterms or ["CVAT", "bounding box", "polygon", "mask", "HIT-UAV", "thermal", "segment", "track"])
        self._sd = sd_module
        self._client_factory = client_factory

        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._stream: Any = None
        self._recording = False
        self._max_timer: threading.Timer | None = None

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    def _sounddevice(self):
        return self._sd if self._sd is not None else _load_sounddevice()

    def start(self) -> None:
        sd = self._sounddevice()
        with self._lock:
            if self._recording:
                raise VoiceError("Recording is already active")
            self._chunks = []
            self._recording = True

        def _cb(indata, _frames, _time_info, _status):
            arr = np.asarray(indata[:, 0] if indata.ndim == 2 else indata, dtype=np.float32).copy()
            rms = float(np.sqrt(np.mean(np.square(arr)))) if arr.size else 0.0
            with self._lock:
                if not self._recording:
                    return
                self._chunks.append(arr)
            if self.on_level is not None:
                self.on_level(min(1.0, rms * 8.0))

        try:
            stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                device=self.input_device,
                callback=_cb,
            )
            with self._lock:
                self._stream = stream
            stream.start()
        except Exception as exc:
            self.cancel()
            raise VoiceDeviceError(f"Microphone unavailable: {exc}") from exc

        timer = threading.Timer(self.max_seconds, self._auto_stop_flag)
        timer.daemon = True
        timer.start()
        with self._lock:
            self._max_timer = timer

    def _auto_stop_flag(self) -> None:
        with self._lock:
            self._recording = False

    def cancel(self) -> None:
        with self._lock:
            stream = self._stream
            self._stream = None
            timer = self._max_timer
            self._max_timer = None
            self._recording = False
            self._chunks = []
        if timer is not None:
            timer.cancel()
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()

    def stop(self) -> np.ndarray:
        with self._lock:
            stream = self._stream
            self._stream = None
            timer = self._max_timer
            self._max_timer = None
            self._recording = False
            chunks = self._chunks
            self._chunks = []
        if timer is not None:
            timer.cancel()
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        max_n = int(self.sample_rate * self.max_seconds)
        return np.concatenate(chunks)[:max_n]

    def transcribe(self, audio: np.ndarray) -> str:
        if audio.size == 0:
            raise EmptyAudioError("No audio captured.")
        rms = float(np.sqrt(np.mean(np.square(audio))))
        if rms < self.min_rms:
            raise EmptyAudioError("No speech detected above microphone floor.")
        wav_bytes = _encode_wav_pcm16(audio, self.sample_rate)
        client = self._client_factory() if self._client_factory else _make_client(self._api_key)
        bio = io.BytesIO(wav_bytes)
        bio.name = "command.wav"
        resp = client.speech_to_text.transcribe(
            file=bio,
            model=DEFAULT_STT_MODEL,
            mode=self.mode,
            keyterms=self.keyterms[:50],
        )
        text = str(getattr(resp, "transcript", "") if not isinstance(resp, dict) else resp.get("transcript", "")).strip()
        if not text:
            raise EmptyAudioError("Sarvam returned an empty transcript.")
        return text

    def stop_and_transcribe_async(
        self,
        *,
        on_text: Callable[[str], None],
        on_error: Callable[[Exception], None],
    ) -> threading.Thread:
        def _worker() -> None:
            try:
                audio = self.stop()
                on_text(self.transcribe(audio))
            except Exception as exc:
                on_error(exc)

        thread = threading.Thread(target=_worker, name="pvh-sarvam-stt", daemon=True)
        thread.start()
        return thread


class SarvamVoiceTts:
    """Natural voice reply via Sarvam ``bulbul:v4-flash`` with instant barge-in ``stop()``."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        language_code: str = DEFAULT_TTS_LANGUAGE,
        speaker: str = DEFAULT_TTS_SPEAKER,
        pace: float = 1.0,
        sample_rate: int = 22050,
        sd_module: Any | None = None,
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._api_key = api_key
        self.language_code = language_code
        self.speaker = speaker
        self.pace = max(0.5, min(2.0, float(pace)))
        self.sample_rate = int(sample_rate)
        self._sd = sd_module
        self._client_factory = client_factory
        self._lock = threading.Lock()
        self._speaking = False
        self._cancelled = False

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking

    def list_voices(self) -> list[str]:
        return [
            "simran_en_customer",
            "simran_en_conversation",
            "dev_en_conversational",
            "ishita_enhi_companion",
            "shubh_enhi_companion",
            "shubh_enhi_ads",
        ]

    def synthesize_wav(self, text: str) -> bytes:
        clean = sanitize_spoken_text(text)
        if not clean:
            raise ValueError("Cannot synthesize empty text")
        client = self._client_factory() if self._client_factory else _make_client(self._api_key)
        resp = client.text_to_speech.convert(
            text=clean,
            language_code=self.language_code,
            model=DEFAULT_TTS_MODEL,
            speaker=self.speaker,
            pace=self.pace,
            speech_sample_rate=self.sample_rate,
            output_audio_codec="wav",
        )
        audios = resp.get("audios", []) if isinstance(resp, dict) else getattr(resp, "audios", [])
        if not audios:
            raise VoiceError("Sarvam TTS returned no audio")
        return base64.b64decode(str(audios[0]), validate=True)

    def stop(self) -> None:
        with self._lock:
            self._cancelled = True
            self._speaking = False
        try:
            sd = self._sd if self._sd is not None else _load_sounddevice()
            if hasattr(sd, "stop"):
                sd.stop()
        except Exception:
            pass

    def speak(
        self,
        text: str,
        *,
        on_done: Callable[[], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        clean = sanitize_spoken_text(text)
        if not clean:
            if on_done is not None:
                on_done()
            return
        self.stop()
        with self._lock:
            self._cancelled = False
            self._speaking = True

        def _worker() -> None:
            try:
                wav_bytes = self.synthesize_wav(clean)
                with self._lock:
                    if self._cancelled:
                        return
                with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
                    channels = wav.getnchannels()
                    rate = wav.getframerate()
                    frames = wav.readframes(wav.getnframes())
                samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
                if channels == 2:
                    samples = samples.reshape(-1, 2)
                sd = self._sd if self._sd is not None else _load_sounddevice()
                sd.play(samples, samplerate=rate, blocking=True)
            except Exception as exc:
                if on_error is not None:
                    on_error(f"Sarvam voice playback failed: {exc}")
            finally:
                with self._lock:
                    self._speaking = False
                if on_done is not None:
                    on_done()

        threading.Thread(target=_worker, name="pvh-sarvam-tts", daemon=True).start()


class SarvamConversationBrain:
    """Grounded conversational assistant powered by ``sarvam-105b-conversations``."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_CHAT_MODEL,
        max_history_turns: int = 4,
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self.max_history_turns = max(1, int(max_history_turns))
        self._client_factory = client_factory
        self._history: list[dict[str, str]] = []
        self._lock = threading.Lock()

    def clear_history(self) -> None:
        with self._lock:
            self._history.clear()

    def reply(self, user_prompt: str, *, screen_context: str) -> str:
        clean_prompt = (user_prompt or "").strip()[:500]
        if not clean_prompt:
            return ""
        system_msg = (
            "You are Project Vision, a concise voice assistant running on an enterprise workstation. "
            "Answer in 1 to 2 short spoken-friendly sentences (no markdown bullets or asterisks). "
            "State ONLY facts supported by the provided Screen Context below; never invent objects, "
            "bounding boxes, or CVAT annotations that are not listed.\n"
            f"Screen Context: {screen_context}"
        )
        with self._lock:
            history = list(self._history[-(self.max_history_turns * 2) :])
        messages = [{"role": "system", "content": system_msg}, *history, {"role": "user", "content": clean_prompt}]
        client = self._client_factory() if self._client_factory else _make_client(self._api_key)
        resp = client.chat.completions(
            model=self.model,
            messages=messages,
            temperature=0.2,
            max_tokens=160,
        )
        answer = str(resp.choices[0].message.content or "").strip()
        if answer:
            with self._lock:
                self._history.append({"role": "user", "content": clean_prompt})
                self._history.append({"role": "assistant", "content": answer})
        return answer
