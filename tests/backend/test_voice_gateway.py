from __future__ import annotations

import base64
import io
import sys
import types
import wave

import pytest

from cvat_harness.server.model_registry import ModelRegistry
from cvat_harness.server.secrets import EnvSecretProvider
from cvat_harness.server.voice import VoiceGateway, VoiceGatewayError, sarvam_bulbul_artifact, sarvam_saaras_artifact


def make_test_wav(duration_seconds: float = 0.01, sample_rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    frames = int(duration_seconds * sample_rate)
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(bytes(frames * 2))
    return buffer.getvalue()


def make_tts_wav() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(22050)
        wav.writeframes(b"\\x00\\x00" * 220)
    return buffer.getvalue()


def install_fake_sarvam(monkeypatch, transcript="இந்த பொருளை track செய்"):
    class FakeSpeechToText:
        def transcribe(self, *, file, model, mode, keyterms):
            assert file.read().startswith(b"RIFF")
            assert model == "saaras:v4"
            assert mode == "codemix"
            assert keyterms == ["CVAT", "track ID"]
            return types.SimpleNamespace(
                transcript=transcript,
                language_code="ta-IN",
                language_probability=0.97,
            )

    class FakeSarvamAI:
        def __init__(self, *, api_subscription_key, timeout):
            assert api_subscription_key == "server-secret"
            assert timeout > 0
            self.speech_to_text = FakeSpeechToText()

    module = types.ModuleType("sarvamai")
    module.SarvamAI = FakeSarvamAI
    monkeypatch.setitem(sys.modules, "sarvamai", module)


def test_saaras_gateway_uses_official_sdk_and_returns_language_metadata(monkeypatch):
    install_fake_sarvam(monkeypatch)
    registry = ModelRegistry()
    registry.register(sarvam_saaras_artifact())
    gateway = VoiceGateway(
        registry,
        EnvSecretProvider({"SARVAM_API_KEY": "server-secret"}),
    )

    result = gateway.transcribe(
        "org-1",
        make_test_wav(),
        content_type="audio/wav",
        mode="codemix",
        keyterms=["CVAT", "track ID"],
    )

    assert result.transcript == "இந்த பொருளை track செய்"
    assert result.language_code == "ta-IN"
    assert result.language_probability == 0.97
    assert result.provider == "sarvam"
    assert result.model_version == "saaras:v4"


def test_saaras_gateway_fails_closed_when_org_has_no_asr_model():
    gateway = VoiceGateway(ModelRegistry(), EnvSecretProvider({}))
    with pytest.raises(VoiceGatewayError, match="No approved speech recognition"):
        gateway.transcribe("org-without-model", make_test_wav())


def test_saaras_gateway_rejects_oversized_audio_before_provider_call():
    gateway = VoiceGateway(ModelRegistry(), EnvSecretProvider({}))
    with pytest.raises(VoiceGatewayError, match="2 MB"):
        gateway.transcribe("org-1", b"x" * (2_000_001))


def test_bulbul_gateway_returns_decoded_wav_without_writing_file(monkeypatch):
    wav = make_tts_wav()

    class FakeTTS:
        def convert(self, *, text, language_code, model, speaker, pace, temperature, loudness,
                    speech_sample_rate, enable_preprocessing, output_audio_codec):
            assert text == "Plan ready. Review the proposed boxes."
            assert language_code == "hi-IN"
            assert model == "bulbul:v4-flash"
            assert speaker == "speaker-hi"
            assert pace == 0.98
            assert temperature == 0.75
            assert loudness == 1.05
            assert speech_sample_rate == 24000
            assert enable_preprocessing is True
            assert output_audio_codec == "wav"
            return types.SimpleNamespace(audios=[base64.b64encode(wav).decode("ascii")])

    class FakeSarvamAI:
        def __init__(self, *, api_subscription_key, timeout):
            assert api_subscription_key == "server-secret"
            self.text_to_speech = FakeTTS()

    module = types.ModuleType("sarvamai")
    module.SarvamAI = FakeSarvamAI
    monkeypatch.setitem(sys.modules, "sarvamai", module)

    registry = ModelRegistry()
    registry.register(sarvam_bulbul_artifact())
    gateway = VoiceGateway(registry, EnvSecretProvider({"SARVAM_API_KEY": "server-secret"}))

    audio, model_id, version, latency = gateway.synthesize(
        "org-1",
        "Plan ready. Review the proposed boxes.",
        language_code="hi-IN",
        speaker="speaker-hi",
    )
    assert audio == wav
    assert model_id == "sarvam-bulbul"
    assert version == "bulbul:v4-flash"
    assert latency >= 0


def test_bulbul_gateway_rejects_unsupported_language_without_provider_call():
    registry = ModelRegistry()
    registry.register(sarvam_bulbul_artifact())
    gateway = VoiceGateway(registry, EnvSecretProvider({"SARVAM_API_KEY": "server-secret"}))
    with pytest.raises(VoiceGatewayError, match="not enabled"):
        gateway.synthesize("org-1", "Hello", language_code="ur-PK", speaker="speaker")


def test_saaras_gateway_rejects_audio_longer_than_capture_limit():
    gateway = VoiceGateway(ModelRegistry(), EnvSecretProvider({}))
    with pytest.raises(VoiceGatewayError, match="12 seconds"):
        gateway.transcribe("org-1", make_test_wav(duration_seconds=12.5))


def test_saaras_gateway_rejects_wrong_sample_rate_before_provider_call():
    gateway = VoiceGateway(ModelRegistry(), EnvSecretProvider({}))
    with pytest.raises(VoiceGatewayError, match="16 kHz"):
        gateway.transcribe("org-1", make_test_wav(sample_rate=8000))


def test_bulbul_gateway_rejects_malformed_wav_from_provider(monkeypatch):
    class FakeTTS:
        def convert(self, **kwargs):
            return types.SimpleNamespace(audios=[base64.b64encode(b"RIFFbroken").decode("ascii")])

    class FakeSarvamAI:
        def __init__(self, *, api_subscription_key, timeout):
            self.text_to_speech = FakeTTS()

    module = types.ModuleType("sarvamai")
    module.SarvamAI = FakeSarvamAI
    monkeypatch.setitem(sys.modules, "sarvamai", module)

    registry = ModelRegistry()
    registry.register(sarvam_bulbul_artifact())
    gateway = VoiceGateway(registry, EnvSecretProvider({"SARVAM_API_KEY": "server-secret"}))
    with pytest.raises(VoiceGatewayError, match="malformed WAV"):
        gateway.synthesize(
            "org-1",
            "Plan ready",
            language_code="hi-IN",
            speaker="speaker-hi",
        )
