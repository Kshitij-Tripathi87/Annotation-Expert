"""Tenant-scoped hosted speech recognition.

Audio is received over the authenticated API, processed in memory, and never persisted.
The initial provider adapter uses the official Sarvam Python SDK with a REST fallback.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import time
import wave
from dataclasses import dataclass
from typing import Any

import httpx

from .contracts import ModelRole
from .model_registry import ModelArtifact, ModelRegistry
from .secrets import SecretProvider


class VoiceGatewayError(RuntimeError):
    """Speech provider unavailable or returned an invalid response."""


def is_cloud_voice_allowed(deployment_policy: dict[str, Any] | None) -> bool:
    """Enforce C5: block managed cloud voice in air-gapped/on-prem orgs or when explicitly disabled."""
    if not isinstance(deployment_policy, dict):
        return True
    if deployment_policy.get("allow_cloud_voice") is False:
        return False
    profile = str(deployment_policy.get("deployment_profile", "")).strip().lower()
    if profile in {"on_prem", "air_gapped"} and deployment_policy.get("allow_cloud_voice") is not True:
        return False
    return True


@dataclass(frozen=True)
class VoiceTranscript:
    transcript: str
    language_code: str | None
    language_probability: float | None
    provider: str
    model_id: str
    model_version: str
    latency_ms: float


class VoiceGateway:
    """Routes speech input/output through organization-authorized model registrations."""

    MAX_AUDIO_BYTES = 2_000_000
    MAX_AUDIO_SECONDS = 12.0
    MODES = frozenset({"transcribe", "codemix", "verbatim", "translit", "translate"})

    def __init__(
        self,
        registry: ModelRegistry,
        secrets: SecretProvider,
        *,
        transport: httpx.BaseTransport | None = None,
    ):
        self.registry = registry
        self.secrets = secrets
        self.transport = transport

    @staticmethod
    def _field(value: Any, key: str, default: Any = None) -> Any:
        if isinstance(value, dict):
            return value.get(key, default)
        return getattr(value, key, default)

    def transcribe(
        self,
        organization_id: str,
        audio: bytes,
        *,
        content_type: str = "audio/wav",
        mode: str = "codemix",
        keyterms: list[str] | None = None,
    ) -> VoiceTranscript:
        if not audio or len(audio) > self.MAX_AUDIO_BYTES:
            raise VoiceGatewayError("Audio payload is empty or exceeds the 2 MB limit")
        if content_type not in {"audio/wav", "audio/x-wav", "audio/wave"}:
            raise VoiceGatewayError("Only mono WAV audio is accepted by the hosted voice endpoint")
        if mode not in self.MODES:
            raise VoiceGatewayError("Unsupported speech transcription mode")
        try:
            with wave.open(io.BytesIO(audio), "rb") as wav:
                if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getframerate() != 16000:
                    raise VoiceGatewayError("Audio must be mono 16 kHz PCM16 WAV")
                duration = wav.getnframes() / float(wav.getframerate())
                if duration <= 0 or duration > self.MAX_AUDIO_SECONDS:
                    raise VoiceGatewayError("Audio duration must be between 0 and 12 seconds")
        except VoiceGatewayError:
            raise
        except (wave.Error, EOFError, OSError):
            raise VoiceGatewayError("Audio payload is not a valid WAV file") from None

        artifact = self.registry.resolve_role(ModelRole.SPEECH_ASR, organization_id)
        if artifact is None:
            raise VoiceGatewayError("No approved speech recognition model is configured for this organization")
        if artifact.architecture != "sarvam_saaras_v4":
            raise VoiceGatewayError("The registered speech model provider is not supported by this adapter")
        if artifact.status != "approved":
            raise VoiceGatewayError("The registered speech model is not approved")

        api_key = self.secrets.get_secret(artifact.api_key_ref)
        clean_terms = [str(term).strip()[:64] for term in (keyterms or []) if str(term).strip()]
        clean_terms = clean_terms[:50]
        started = time.perf_counter()

        try:
            try:
                from sarvamai import SarvamAI

                client = SarvamAI(
                    api_subscription_key=api_key,
                    timeout=artifact.timeout_seconds,
                )
                response = client.speech_to_text.transcribe(
                    file=io.BytesIO(audio),
                    model="saaras:v4",
                    mode=mode,
                    keyterms=clean_terms or None,
                )
            except ImportError:
                # Minimal REST fallback for constrained deployments; API key stays server-side.
                with httpx.Client(timeout=artifact.timeout_seconds, transport=self.transport) as client:
                    response = client.post(
                        artifact.endpoint_url.rstrip("/") + "/speech-to-text",
                        headers={"api-subscription-key": api_key},
                        data={
                            "model": "saaras:v4",
                            "mode": mode,
                            "keyterms": json.dumps(clean_terms, ensure_ascii=False),
                        },
                        files={"file": ("command.wav", audio, content_type)},
                    )
                    if response.status_code >= 400:
                        raise VoiceGatewayError(f"Speech provider rejected the request (HTTP {response.status_code})")
                    response = response.json()
        except VoiceGatewayError:
            raise
        except Exception as exc:
            # Do not echo provider request/response bodies or credentials into logs/HUD.
            raise VoiceGatewayError(f"Speech provider request failed ({type(exc).__name__})") from None

        transcript = str(self._field(response, "transcript", "") or "").strip()
        if not transcript:
            raise VoiceGatewayError("Speech provider returned an empty transcript")
        language_code = self._field(response, "language_code")
        probability = self._field(response, "language_probability")
        try:
            probability = float(probability) if probability is not None else None
        except (TypeError, ValueError):
            probability = None
        return VoiceTranscript(
            transcript=transcript[:500],
            language_code=str(language_code) if language_code else None,
            language_probability=probability,
            provider="sarvam",
            model_id=artifact.model_id,
            model_version=artifact.version,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )


    def synthesize(
        self,
        organization_id: str,
        text: str,
        *,
        language_code: str,
        speaker: str,
    ) -> tuple[bytes, str, str, float]:
        """Synthesize a short response to WAV bytes; audio is returned, never persisted."""
        clean_text = text.strip()
        if not clean_text or len(clean_text) > 600:
            raise VoiceGatewayError("Speech response must contain between 1 and 600 characters")
        supported_languages = {
            "hi-IN", "en-IN", "bn-IN", "gu-IN", "kn-IN", "ml-IN",
            "mr-IN", "od-IN", "pa-IN", "ta-IN", "te-IN",
        }
        if language_code not in supported_languages:
            raise VoiceGatewayError("Spoken response is not enabled for this detected language")
        if not speaker or len(speaker) > 80:
            raise VoiceGatewayError("A valid configured TTS speaker is required")

        artifact = self.registry.resolve_role(ModelRole.SPEECH_TTS, organization_id)
        if artifact is None or artifact.status != "approved":
            raise VoiceGatewayError("No approved speech synthesis model is configured")
        if artifact.architecture != "sarvam_bulbul_v4_flash":
            raise VoiceGatewayError("The registered speech synthesis model is not supported by this adapter")

        api_key = self.secrets.get_secret(artifact.api_key_ref)
        started = time.perf_counter()
        try:
            from sarvamai import SarvamAI

            client = SarvamAI(
                api_subscription_key=api_key,
                timeout=artifact.timeout_seconds,
            )
            response = client.text_to_speech.convert(
                text=clean_text,
                language_code=language_code,
                model="bulbul:v4-flash",
                speaker=speaker,
                pace=0.98,
                temperature=0.75,
                loudness=1.05,
                speech_sample_rate=24000,
                enable_preprocessing=True,
                output_audio_codec="wav",
            )
            audios = self._field(response, "audios", [])
            if not isinstance(audios, (list, tuple)) or not audios:
                raise VoiceGatewayError("Speech provider returned no audio")
            encoded_audio = str(audios[0])
            if not encoded_audio or len(encoded_audio) > 6_666_668:
                raise VoiceGatewayError("Speech provider returned oversized audio encoding")
            try:
                audio_bytes = base64.b64decode(encoded_audio, validate=True)
            except (ValueError, binascii.Error):
                raise VoiceGatewayError("Speech provider returned invalid audio encoding") from None
        except VoiceGatewayError:
            raise
        except Exception as exc:
            raise VoiceGatewayError(f"Speech synthesis request failed ({type(exc).__name__})") from None
        if not audio_bytes or len(audio_bytes) > 5_000_000:
            raise VoiceGatewayError("Speech provider returned empty or oversized WAV audio")
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wav:
                if (
                    wav.getnchannels() not in (1, 2)
                    or wav.getsampwidth() != 2
                    or not 8000 <= wav.getframerate() <= 48000
                    or wav.getnframes() <= 0
                    or wav.getnframes() / float(wav.getframerate()) > 30.0
                ):
                    raise VoiceGatewayError("Speech provider returned unsupported WAV audio")
        except VoiceGatewayError:
            raise
        except (wave.Error, EOFError, OSError):
            raise VoiceGatewayError("Speech provider returned malformed WAV audio") from None
        return (
            audio_bytes,
            artifact.model_id,
            artifact.version,
            round((time.perf_counter() - started) * 1000.0, 2),
        )


def sarvam_saaras_artifact() -> ModelArtifact:
    """Pinned external-model contract digest; this hashes the API contract, not remote weights."""
    model_id, version = "sarvam-saaras", "saaras:v4"
    digest = hashlib.sha256(b"sarvam.ai|saaras:v4|speech-to-text|contract-2026-12").hexdigest()
    return ModelArtifact(
        model_id=model_id,
        version=version,
        role=ModelRole.SPEECH_ASR,
        sha256_digest=digest,
        architecture="sarvam_saaras_v4",
        modality="audio_to_text",
        license="managed-provider-api-terms",
        provenance="sarvam-managed-api",
        endpoint_url="https://api.sarvam.ai",
        api_key_ref="env://SARVAM_API_KEY",
        max_concurrency=8,
        timeout_seconds=25.0,
        status="approved",
    )


def sarvam_bulbul_artifact() -> ModelArtifact:
    """Managed TTS API contract; digest identifies the pinned provider/model contract."""
    model_id, version = "sarvam-bulbul", "bulbul:v4-flash"
    digest = hashlib.sha256(b"sarvam.ai|bulbul:v4-flash|text-to-speech|contract-2026-12").hexdigest()
    return ModelArtifact(
        model_id=model_id,
        version=version,
        role=ModelRole.SPEECH_TTS,
        sha256_digest=digest,
        architecture="sarvam_bulbul_v4_flash",
        modality="text_to_audio",
        license="managed-provider-api-terms",
        provenance="sarvam-managed-api",
        endpoint_url="https://api.sarvam.ai",
        api_key_ref="env://SARVAM_API_KEY",
        max_concurrency=4,
        timeout_seconds=25.0,
        status="approved",
    )
