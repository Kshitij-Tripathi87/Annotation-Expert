"""Tenant-scoped hosted speech recognition.

Audio is received over the authenticated API, processed in memory, and never persisted.
The initial provider adapter uses the official Sarvam Python SDK with a REST fallback.
"""
from __future__ import annotations

import hashlib
import io
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .contracts import ModelRole
from .model_registry import ModelArtifact, ModelRegistry
from .secrets import SecretProvider


class VoiceGatewayError(RuntimeError):
    """Speech provider unavailable or returned an invalid response."""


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
    """Routes ASR through an organization-authorized, versioned model registration."""

    MAX_AUDIO_BYTES = 2_000_000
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
                        data={"model": "saaras:v4", "mode": mode},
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
