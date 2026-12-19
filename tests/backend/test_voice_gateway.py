from __future__ import annotations

import io
import sys
import types

import pytest

from cvat_harness.server.model_registry import ModelRegistry
from cvat_harness.server.secrets import EnvSecretProvider
from cvat_harness.server.voice import VoiceGateway, VoiceGatewayError, sarvam_saaras_artifact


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
        b"RIFF" + b"0" * 64,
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
        gateway.transcribe("org-without-model", b"RIFF" + b"0" * 64)


def test_saaras_gateway_rejects_oversized_audio_before_provider_call():
    gateway = VoiceGateway(ModelRegistry(), EnvSecretProvider({}))
    with pytest.raises(VoiceGatewayError, match="2 MB"):
        gateway.transcribe("org-1", b"x" * (2_000_001))
