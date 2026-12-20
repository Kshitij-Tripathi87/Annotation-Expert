"""Unit tests for offline Windows SAPI5 TTS and opt-in VAD-gated wake-word listener."""
from __future__ import annotations

import numpy as np

from cvat_harness.agent.tts import MAX_TTS_CHARS, SilentTts, WindowsSapiTts, sanitize_spoken_text
from cvat_harness.agent.wake_word import WakeWordListener, match_wake_phrase


def test_tts_sanitizes_bounds_and_avoids_command_interpolation():
    long_text = "hello " * 200
    cleaned = sanitize_spoken_text(long_text)
    assert len(cleaned) <= MAX_TTS_CHARS
    assert cleaned.endswith("…")

    silent = SilentTts()
    done = []
    silent.speak("I see a CVAT tab.", on_done=lambda: done.append(True))
    assert silent.spoken == ["I see a CVAT tab."]
    assert done == [True]

    # PowerShell script must read text from stdin, never embed spoken content directly.
    sapi = WindowsSapiTts(voice_name="Microsoft Zira Desktop", rate=1)
    script = sapi._build_script()
    assert "[Console]::In.ReadToEnd()" in script
    assert "Microsoft Zira Desktop" not in script


def test_wake_phrase_matching_and_trailing_command():
    assert match_wake_phrase("Hey vision, what is on my screen?", "hey vision") == (True, "what is on my screen")
    assert match_wake_phrase("hey vision", "hey vision") == (True, "")
    assert match_wake_phrase("good morning everyone", "hey vision") == (False, "")


def test_wake_listener_vad_gate_pause_and_trigger():
    calls = []
    wakes = []

    def fake_transcribe(audio: np.ndarray) -> str:
        calls.append(audio.size)
        return "hey vision what am i looking at"

    listener = WakeWordListener(
        phrase="hey vision",
        transcribe_fn=fake_transcribe,
        on_wake=wakes.append,
        sample_rate=16000,
        rms_threshold=0.02,
        cooldown_seconds=0.0,
    )
    # Silent audio must not trigger transcription.
    assert listener.feed_audio(np.zeros(8000, dtype=np.float32)) is False
    # Loud voice chunk triggers VAD.
    t = np.linspace(0, 0.5, 8000, dtype=np.float32)
    loud = 0.2 * np.sin(2 * np.pi * 240 * t)
    assert listener.feed_audio(loud) is True
    matched, tail = listener.process_pending_window()
    assert matched is True
    assert tail == "what am i looking at"
    assert wakes == ["what am i looking at"]
    assert len(calls) == 1

    # While paused (e.g. during TTS reply), audio is ignored completely (no self-trigger).
    listener.pause()
    assert listener.feed_audio(loud) is False
    assert listener.process_pending_window() == (False, "")
    assert len(calls) == 1
