"""Local desktop adapters for Sarvam AI speech-to-text, text-to-speech, and conversation.

Uses the official ``sarvamai`` SDK with ``SARVAM_API_KEY`` loaded from the environment or
project ``.env``. Never hardcodes, logs, or prints the API key, and never writes raw audio
to disk.
"""
from __future__ import annotations

import base64
import io
import os
import re
import threading
import time
import wave
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from .tts import sanitize_spoken_text
from .voice import EmptyAudioError, VoiceDeviceError, VoiceError, _load_sounddevice

DEFAULT_STT_MODEL = "saaras:v4"
DEFAULT_TTS_MODEL = "bulbul:v4-flash"
DEFAULT_TTS_SPEAKER = "simran_en_conversation"
DEFAULT_TTS_LANGUAGE = "en-IN"
DEFAULT_TTS_SAMPLE_RATE = 24000
DEFAULT_TTS_PACE = 0.98
DEFAULT_TTS_TEMPERATURE = 0.75
DEFAULT_CHAT_MODEL = "sarvam-105b-conversations"

CONVERSATIONAL_SPEAKERS: tuple[str, ...] = (
    "simran_en_conversation",
    "aparna_en_companion",
    "dev_en_conversational",
    "amelia_en_conversational",
    "sophia_en_conversational",
    "roopa_en_conversational",
    "sanchita_en_companion",
    "ishita_enhi_companion",
    "shubh_enhi_companion",
    "simran_enhi_companion",
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\u201c])")


def split_into_spoken_sentences(text: str, *, max_chunk_chars: int = 220) -> list[str]:
    """Split a reply into natural spoken sentence chunks for fast first-audio pipelining."""
    clean = sanitize_spoken_text(text)
    if not clean:
        return []
    raw_parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(clean) if p.strip()]
    if not raw_parts:
        return [clean]
    # Merge tiny opener fragments (e.g. "Got it.") with the following short sentence so cadence stays fluid.
    chunks: list[str] = []
    for part in raw_parts:
        if chunks and len(chunks[-1]) < 24 and len(chunks[-1]) + 1 + len(part) <= max_chunk_chars:
            chunks[-1] = f"{chunks[-1]} {part}"
        else:
            chunks.append(part)
    return chunks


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
    """Natural human-paced voice reply via Sarvam ``bulbul:v4-flash`` with pipelined playback."""

    is_neural = True

    def __init__(
        self,
        *,
        api_key: str | None = None,
        language_code: str = DEFAULT_TTS_LANGUAGE,
        speaker: str = DEFAULT_TTS_SPEAKER,
        pace: float = DEFAULT_TTS_PACE,
        temperature: float = DEFAULT_TTS_TEMPERATURE,
        pitch: float = 0.0,
        loudness: float = 1.05,
        sample_rate: int = DEFAULT_TTS_SAMPLE_RATE,
        enable_preprocessing: bool = True,
        sd_module: Any | None = None,
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._api_key = api_key
        self.language_code = language_code
        self.speaker = speaker
        self.pace = max(0.5, min(2.0, float(pace)))
        self.temperature = max(0.01, min(1.0, float(temperature)))
        self.pitch = max(-0.5, min(0.5, float(pitch)))
        self.loudness = max(0.1, min(2.5, float(loudness)))
        self.sample_rate = int(sample_rate)
        self.enable_preprocessing = bool(enable_preprocessing)
        self._sd = sd_module
        self._client_factory = client_factory
        self._lock = threading.Lock()
        self._speaking = False
        self._cancelled = False
        self._generation = 0

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking

    def list_voices(self) -> list[str]:
        return list(CONVERSATIONAL_SPEAKERS)

    def synthesize_wav(self, text: str) -> bytes:
        clean = sanitize_spoken_text(text)
        if not clean:
            raise ValueError("Cannot synthesize empty text")
        client = self._client_factory() if self._client_factory else _make_client(self._api_key)
        kwargs: dict[str, Any] = {
            "text": clean,
            "language_code": self.language_code,
            "model": DEFAULT_TTS_MODEL,
            "speaker": self.speaker,
            "pace": self.pace,
            "temperature": self.temperature,
            "loudness": self.loudness,
            "speech_sample_rate": self.sample_rate,
            "enable_preprocessing": self.enable_preprocessing,
            "output_audio_codec": "wav",
        }
        if abs(self.pitch) > 1e-4:
            kwargs["pitch"] = self.pitch
        resp = client.text_to_speech.convert(**kwargs)
        audios = resp.get("audios", []) if isinstance(resp, dict) else getattr(resp, "audios", [])
        if not audios:
            raise VoiceError("Sarvam TTS returned no audio")
        return base64.b64decode(str(audios[0]), validate=True)

    def stop(self) -> None:
        with self._lock:
            self._generation += 1
            self._cancelled = True
            self._speaking = False
        try:
            sd = self._sd if self._sd is not None else _load_sounddevice()
            if hasattr(sd, "stop"):
                sd.stop()
        except Exception:
            pass

    def _decode_pcm(self, wav_bytes: bytes) -> tuple[np.ndarray, int]:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            channels = wav.getnchannels()
            rate = wav.getframerate()
            frames = wav.readframes(wav.getnframes())
        samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        if channels == 2:
            samples = samples.reshape(-1, 2)
        return samples, rate

    def speak(
        self,
        text: str,
        *,
        on_done: Callable[[], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        sentences = split_into_spoken_sentences(text)
        if not sentences:
            if on_done is not None:
                on_done()
            return
        self.stop()
        with self._lock:
            self._generation += 1
            gen = self._generation
            self._cancelled = False
            self._speaking = True

        def _is_stale() -> bool:
            with self._lock:
                return self._cancelled or self._generation != gen

        def _worker() -> None:
            try:
                # Pipeline synthesis: start sentence N+1 while sentence N plays for natural human turn-taking.
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pvh-tts-pf") as pool:
                    next_future = pool.submit(self.synthesize_wav, sentences[0])
                    for idx in range(len(sentences)):
                        if _is_stale():
                            return
                        wav_bytes = next_future.result()
                        if idx + 1 < len(sentences) and not _is_stale():
                            next_future = pool.submit(self.synthesize_wav, sentences[idx + 1])
                        if _is_stale():
                            return
                        samples, rate = self._decode_pcm(wav_bytes)
                        sd = self._sd if self._sd is not None else _load_sounddevice()
                        sd.play(samples, samplerate=rate, blocking=True)
            except Exception as exc:
                if not _is_stale() and on_error is not None:
                    on_error(f"Sarvam voice playback failed: {exc}")
            finally:
                with self._lock:
                    if self._generation == gen:
                        self._speaking = False
                if on_done is not None:
                    on_done()

        threading.Thread(target=_worker, name="pvh-sarvam-tts", daemon=True).start()


class SarvamConversationBrain:
    """Warm, grounded conversational partner powered by ``sarvam-105b-conversations``."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_CHAT_MODEL,
        max_history_turns: int = 8,
        temperature: float = 0.65,
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self.max_history_turns = max(1, int(max_history_turns))
        self.temperature = max(0.0, min(1.0, float(temperature)))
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
            "You are Project Vision, a warm, sharp teammate sitting right next to the annotator. "
            "Talk naturally like one human speaking to another — use contractions (I'm, you've, looks like, that's), "
            "easy conversational rhythm, and 1 to 2 short spoken sentences. "
            "Never use markdown, bullet lists, asterisks, or robotic status dumps. "
            "Never read out pixel dimensions, bit depth, or contrast numbers unless the user asks for them.\n"
            "If the user greets you or chats casually, reply warmly and briefly. "
            "Stay 100% honest: state ONLY facts backed by Screen Context below, and never invent objects, "
            "boxes, or CVAT annotations that aren't listed.\n"
            f"Screen Context: {screen_context}"
        )
        with self._lock:
            history = list(self._history[-(self.max_history_turns * 2) :])
        messages = [{"role": "system", "content": system_msg}, *history, {"role": "user", "content": clean_prompt}]
        client = self._client_factory() if self._client_factory else _make_client(self._api_key)
        resp = client.chat.completions(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=180,
        )
        answer = str(resp.choices[0].message.content or "").strip()
        if answer:
            with self._lock:
                self._history.append({"role": "user", "content": clean_prompt})
                self._history.append({"role": "assistant", "content": answer})
                cap = self.max_history_turns * 2
                if len(self._history) > cap:
                    self._history = self._history[-cap:]
        return answer
