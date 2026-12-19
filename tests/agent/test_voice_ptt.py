from __future__ import annotations

import sys
import types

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
