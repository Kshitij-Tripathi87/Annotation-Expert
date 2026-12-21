from __future__ import annotations

import io
import sys
import types
import wave

import numpy as np
import pytest

from cvat_harness.agent.voice import VoiceInput


class FakeStream:
    def __init__(self, **kwargs):
        self.callback = kwargs["callback"]
        self.stopped = False
        self.closed = False

    def start(self):
        self.callback(np.ones((160, 1), dtype=np.float32) * 0.1, 160, None, None)

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


class FakeWhisper:
    def __init__(self, *args, **kwargs):
        pass

    def transcribe(self, audio, **kwargs):
        assert audio.size == 160
        return iter([types.SimpleNamespace(text=" track this part ")]), None


def install_fakes(monkeypatch):
    sd = types.ModuleType("sounddevice")
    sd.InputStream = FakeStream
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    fw = types.ModuleType("faster_whisper")
    fw.WhisperModel = FakeWhisper
    monkeypatch.setitem(sys.modules, "faster_whisper", fw)


def test_push_to_talk_captures_only_between_start_and_stop(monkeypatch):
    install_fakes(monkeypatch)
    voice = VoiceInput(model_size="local-model", device="cpu", compute_type="int8")
    voice.start_recording()
    transcript = voice.stop_recording()
    assert transcript == "track this part"


def test_push_to_talk_rejects_duplicate_start(monkeypatch):
    install_fakes(monkeypatch)
    voice = VoiceInput(model_size="local-model", device="cpu", compute_type="int8")
    voice.start_recording()
    with pytest.raises(RuntimeError, match="already active"):
        voice.start_recording()
    voice.stop_recording()


def test_stop_without_active_recording_is_safe(monkeypatch):
    install_fakes(monkeypatch)
    voice = VoiceInput(model_size="local-model", device="cpu", compute_type="int8")
    assert voice.stop_recording() == ""



def test_hosted_capture_encodes_wav_in_memory_without_local_model(monkeypatch):
    install_fakes(monkeypatch)
    voice = VoiceInput(model_size=None)
    assert voice.has_local_model is False
    voice.start_recording()
    payload = voice.stop_recording_audio()
    assert payload.startswith(b"RIFF")
    with wave.open(io.BytesIO(payload), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getframerate() == 16000
        assert wav.getnframes() == 160
        assert wav.getsampwidth() == 2


def test_play_wav_uses_sounddevice_without_persisting_audio(monkeypatch):
    played = {}
    sd = types.ModuleType("sounddevice")
    def play(samples, samplerate, blocking):
        played["samples"] = samples
        played["samplerate"] = samplerate
        played["blocking"] = blocking
    sd.play = play
    monkeypatch.setitem(sys.modules, "sounddevice", sd)

    payload = io.BytesIO()
    with wave.open(payload, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(22050)
        wav.writeframes(np.array([0, 1000, -1000], dtype="<i2").tobytes())

    VoiceInput.play_wav(payload.getvalue())
    assert played["samplerate"] == 22050
    assert played["blocking"] is True
    assert played["samples"].shape == (3,)
