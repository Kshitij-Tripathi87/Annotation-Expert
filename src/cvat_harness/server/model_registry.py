"""Versioned model registry. Workers may invoke only registered, hash-verified artifacts."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from .contracts import ModelRole


class ModelRegistryError(ValueError):
    """Raised when a model artifact is missing, unregistered, or invalid."""


@dataclass(frozen=True)
class ModelArtifact:
    model_id: str
    version: str
    role: ModelRole
    sha256_digest: str
    architecture: str
    modality: str
    license: str
    provenance: str
    endpoint_url: str
    api_key_ref: str = ""
    vram_min_mb: int = 0
    vram_peak_mb: int = 0
    precision: str = "bf16"
    max_concurrency: int = 4
    timeout_seconds: float = 30.0
    status: Literal["approved", "provisional", "disabled"] = "approved"
    allowed_orgs: frozenset[str] = field(default_factory=frozenset)  # empty = all orgs
    benchmark_receipt: dict = field(default_factory=dict)


class ModelRegistry:
    """In-memory catalog populated from vetted configuration or DB records.

    No automatic downloads from public model hubs are permitted.
    """

    def __init__(self) -> None:
        self._artifacts: dict[tuple[str, str], ModelArtifact] = {}

    @staticmethod
    def _validate(artifact: ModelArtifact) -> None:
        if not artifact.model_id or not artifact.version:
            raise ModelRegistryError("model_id and version are required")
        if not re.fullmatch(r"[0-9a-f]{64}", artifact.sha256_digest):
            raise ModelRegistryError(f"Model {artifact.model_id}:{artifact.version} requires a 64-hex SHA-256 digest")
        if not artifact.endpoint_url.startswith(("https://", "http://127.0.0.1", "http://localhost")):
            raise ModelRegistryError("Model endpoint must use HTTPS (or loopback for local tests)")
        if artifact.timeout_seconds <= 0 or artifact.max_concurrency <= 0:
            raise ModelRegistryError("timeout_seconds and max_concurrency must be positive")

    def register(self, artifact: ModelArtifact) -> None:
        self._validate(artifact)
        self._artifacts[(artifact.model_id, artifact.version)] = artifact

    def get(self, model_id: str, version: str, organization_id: str) -> ModelArtifact:
        art = self._artifacts.get((model_id, version))
        if art is None:
            raise ModelRegistryError(f"Unregistered model artifact: {model_id}:{version}")
        if art.status == "disabled":
            raise ModelRegistryError(f"Model artifact is disabled: {model_id}:{version}")
        if art.allowed_orgs and organization_id not in art.allowed_orgs:
            raise ModelRegistryError(f"Organization {organization_id} is not permitted to use {model_id}:{version}")
        return art

    def resolve_role(self, role: ModelRole, organization_id: str) -> ModelArtifact | None:
        candidates = [
            a
            for a in self._artifacts.values()
            if a.role == role
            and a.status != "disabled"
            and (not a.allowed_orgs or organization_id in a.allowed_orgs)
        ]
        if not candidates:
            return None
        # Prefer approved artifacts over provisional ones.
        candidates.sort(key=lambda a: (0 if a.status == "approved" else 1, a.model_id, a.version))
        return candidates[0]

    def list_public(self, organization_id: str) -> list[dict]:
        out = []
        for a in self._artifacts.values():
            if a.allowed_orgs and organization_id not in a.allowed_orgs:
                continue
            out.append(
                {
                    "model_id": a.model_id,
                    "version": a.version,
                    "role": a.role.value,
                    "sha256_digest": a.sha256_digest,
                    "modality": a.modality,
                    "license": a.license,
                    "status": a.status,
                    "precision": a.precision,
                    "vram_peak_mb": a.vram_peak_mb,
                    "max_concurrency": a.max_concurrency,
                }
            )
        return out
