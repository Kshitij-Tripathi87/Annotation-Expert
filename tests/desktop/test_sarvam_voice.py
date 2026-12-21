"""Unit tests for local Sarvam AI adapters (Saaras v4 STT, Bulbul v4-flash TTS, 105B chat)."""
from __future__ import annotations

import base64
import io
import os
import threading
import types
import wave

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from cvat_harness.agent.glow_hud import GlowHud
from cvat_harness.agent.sarvam_voice import (
    CONVERSATIONAL_SPEAKERS,
    DEFAULT_CHAT_MODEL,
    DEFAULT_STT_MODEL,
    DEFAULT_TTS_MODEL,
    DEFAULT_TTS_SPEAKER,
    SarvamConversationBrain,
    SarvamVoiceStt,
    SarvamVoiceTts,
    split_into_spoken_sentences,
)
from cvat_harness.agent.tts import sanitize_spoken_text
from cvat_harness.desktop.local_screen_agent import ForegroundWindowInfo, LocalScreenAgent
from cvat_harness.desktop.user_settings import PrivacySettings, UserSettings, VoiceSettings


def _sample_wav_bytes(rate: int = 22050, samples: int = 2205) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(np.zeros(samples, dtype="<i2").tobytes())
    return buf.getvalue()


class _FakeSarvamClient:
    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.speech_to_text = types.SimpleNamespace(transcribe=self._stt)
        self.text_to_speech = types.SimpleNamespace(convert=self._tts)
        self.chat = types.SimpleNamespace(completions=self._chat)

    def _stt(self, **kwargs):
        self.calls.append(("stt", kwargs))
        assert kwargs["model"] == DEFAULT_STT_MODEL
        return types.SimpleNamespace(transcript="Check the thermal frame")

    def _tts(self, **kwargs):
        self.calls.append(("tts", kwargs))
        assert kwargs["model"] == DEFAULT_TTS_MODEL
        return types.SimpleNamespace(audios=[base64.b64encode(_sample_wav_bytes()).decode("ascii")])

    def _chat(self, **kwargs):
        self.calls.append(("chat", kwargs))
        assert kwargs["model"] == DEFAULT_CHAT_MODEL
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="I see a thermal frame in CVAT."))]
        )


def test_sarvam_stt_tts_and_chat_adapters():
    fake = _FakeSarvamClient()
    stopped = []
    played = []

    class _FakeSD:
        def play(self, samples, samplerate, blocking):
            played.append((samples.shape, samplerate, blocking))

        def stop(self):
            stopped.append(True)

    stt = SarvamVoiceStt(mode="codemix", client_factory=lambda: fake)
    tone = (0.2 * np.sin(np.linspace(0, 10, 4000))).astype(np.float32)
    assert stt.transcribe(tone) == "Check the thermal frame"

    assert DEFAULT_TTS_SPEAKER == "simran_en_conversation"
    assert "simran_en_conversation" in CONVERSATIONAL_SPEAKERS
    assert "dev_en_conversational" in CONVERSATIONAL_SPEAKERS
    assert sanitize_spoken_text("**Hey!** Check `frame 4`.\n- Tank visible") == "Hey! Check frame 4. Tank visible"
    chunks = split_into_spoken_sentences("Got it. Looks like you have thermal imagery open. Want me to scan it?")
    assert len(chunks) == 2 and chunks[0].startswith("Got it. Looks like")

    tts = SarvamVoiceTts(speaker="simran_en_conversation", sd_module=_FakeSD(), client_factory=lambda: fake)
    wav_bytes = tts.synthesize_wav("I see a thermal frame in CVAT.")
    assert wav_bytes.startswith(b"RIFF")
    tts_kwargs = fake.calls[-1][1]
    assert tts_kwargs["speech_sample_rate"] == 24000
    assert tts_kwargs["enable_preprocessing"] is True
    assert tts_kwargs["temperature"] == 0.75
    assert tts_kwargs["pace"] == 0.98
    tts.stop()
    assert stopped

    # Pipelined multi-sentence playback finishes all sentences cleanly.
    done = threading.Event()
    tts.speak("Looks like thermal imagery is up. Ready when you are to inspect it.", on_done=done.set)
    assert done.wait(timeout=3.0)
    assert len(played) == 2

    brain = SarvamConversationBrain(client_factory=lambda: fake)
    reply = brain.reply("What is on screen?", screen_context="Window: CVAT HIT-UAV, 640x512, thermal")
    assert reply == "I see a thermal frame in CVAT."
    # Second turn carries prior assistant/user context for human-like continuity.
    _ = brain.reply("And is it thermal?", screen_context="Window: CVAT HIT-UAV, 640x512, thermal")
    second_messages = fake.calls[-1][1]["messages"]
    assert len(second_messages) == 4
    assert [c[0] for c in fake.calls] == ["stt", "tts", "tts", "tts", "chat", "chat"]


def test_local_screen_agent_uses_sarvam_chat_brain_when_selected():
    _ = QApplication.instance() or QApplication([])
    fake = _FakeSarvamClient()
    brain = SarvamConversationBrain(client_factory=lambda: fake)
    gh = GlowHud(corner="center", exclude_from_capture=False)
    settings = UserSettings(
        voice=VoiceSettings(provider="sarvam", sarvam_chat_enabled=True, tts_enabled=False),
        privacy=PrivacySettings(allow_cloud_voice=True),
    )
    agent = LocalScreenAgent(
        settings,
        gh,
        chat_brain=brain,
        screen_grabber=lambda: np.full((64, 80, 3), 100, dtype=np.uint8),
        window_reader=lambda: ForegroundWindowInfo(title="CVAT HIT-UAV", process_name="msedge.exe"),
        persist_settings=False,
    )
    assert gh._source_label == "WATCH · SARVAM"
    title, reply = agent.analyze_screen("What am I looking at?")
    assert title == "CVAT · Sarvam"
    assert "thermal frame" in reply
