"""Signature and digest verification for portable CVAT-HARNESS runtime bundles.

A model file, agent catalogue and policy bundle are admitted only when named by a manifest
signed by a trusted Ed25519 release key. The verifier performs no downloads and no training.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class BundleVerificationError(RuntimeError):
    """The runtime bundle is missing, expired, unsigned or does not match its manifest."""


@dataclass(frozen=True)
class VerifiedBundleFile:
    kind: str
    path: Path
    sha256: str
    model_id: str | None = None
    model_version: str | None = None
    role: str | None = None
    architecture: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class VerifiedRuntimeBundle:
    bundle_id: str
    version: str
    manifest_sha256: str
    files: tuple[VerifiedBundleFile, ...]
    signed_by: str

    @property
    def agent_catalog_verified(self) -> bool:
        return any(item.kind == "agent_catalog" for item in self.files)

    @property
    def policy_bundle_verified(self) -> bool:
        return any(item.kind == "policy" for item in self.files)

    def resolve_model(self, *, role: str, model_id: str | None = None) -> VerifiedBundleFile:
        matches = [
            item for item in self.files
            if item.kind == "model"
            and item.role == role
            and (model_id is None or item.model_id == model_id)
        ]
        if len(matches) != 1:
            raise BundleVerificationError(
                f"Expected exactly one signed model for role {role!r}; found {len(matches)}"
            )
        return matches[0]

    def resolve_file(self, *, kind: str) -> VerifiedBundleFile:
        matches = [item for item in self.files if item.kind == kind]
        if len(matches) != 1:
            raise BundleVerificationError(
                f"Expected exactly one signed file of kind {kind!r}; found {len(matches)}"
            )
        return matches[0]


def _canonical_json(value: dict[str, Any]) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise BundleVerificationError(f"Cannot read signed bundle file {path.name!r} ({type(exc).__name__})") from None
    return digest.hexdigest()


def verify_runtime_bundle(
    *,
    root: str | Path,
    manifest_path: str | Path,
    trusted_public_key_b64: str,
    required_file_kinds: tuple[str, ...] = ("agent_catalog", "policy"),
) -> VerifiedRuntimeBundle:
    """Verify Ed25519 signature, expiry, path containment and every file digest."""
    bundle_root = Path(root).expanduser().resolve()
    manifest_file = Path(manifest_path).expanduser().resolve()
    if not bundle_root.is_dir():
        raise BundleVerificationError("Runtime bundle root does not exist")
    try:
        manifest_file.relative_to(bundle_root)
    except ValueError:
        raise BundleVerificationError("Signed manifest must be inside the runtime bundle root") from None
    if not manifest_file.is_file():
        raise BundleVerificationError("Signed runtime manifest is missing")

    try:
        envelope = json.loads(manifest_file.read_text(encoding="utf-8"))
        payload = envelope["payload"]
        signature = base64.b64decode(envelope["signature"], validate=True)
        public_key_bytes = base64.b64decode(trusted_public_key_b64, validate=True)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, binascii.Error):
        raise BundleVerificationError("Runtime manifest envelope or trust key is malformed") from None
    if not isinstance(payload, dict) or len(public_key_bytes) != 32 or len(signature) != 64:
        raise BundleVerificationError("Runtime manifest does not contain a valid Ed25519 envelope")

    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        Ed25519PublicKey.from_public_bytes(public_key_bytes).verify(
            signature,
            _canonical_json(payload),
        )
    except ImportError:
        raise BundleVerificationError("The cryptography package is required to verify signed bundles") from None
    except InvalidSignature:
        raise BundleVerificationError("Runtime manifest signature is not trusted") from None
    except Exception as exc:
        raise BundleVerificationError(f"Runtime manifest signature verification failed ({type(exc).__name__})") from None

    if payload.get("schema_version") != 1:
        raise BundleVerificationError("Unsupported runtime bundle manifest schema")
    bundle_id = str(payload.get("bundle_id") or "").strip()
    version = str(payload.get("version") or "").strip()
    signed_by = str(payload.get("signed_by") or "").strip()
    if not bundle_id or not version or not signed_by:
        raise BundleVerificationError("Runtime bundle identity and signer are required")

    expires_at_raw = payload.get("expires_at")
    if not expires_at_raw:
        raise BundleVerificationError("Signed runtime bundle must include expires_at")
    try:
        expires_at = datetime.fromisoformat(str(expires_at_raw).replace("Z", "+00:00"))
        if expires_at.tzinfo is None:
            raise ValueError("timezone is required")
    except ValueError:
        raise BundleVerificationError("Runtime bundle expires_at must be timezone-aware ISO-8601") from None
    if expires_at <= datetime.now(timezone.utc):
        raise BundleVerificationError("Runtime bundle has expired")

    entries = payload.get("files")
    if not isinstance(entries, list) or not entries:
        raise BundleVerificationError("Runtime bundle file list is empty")
    files: list[VerifiedBundleFile] = []
    seen_paths: set[str] = set()
    seen_kinds: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise BundleVerificationError("Runtime bundle file entry is not an object")
        relative = str(entry.get("path") or "")
        expected = str(entry.get("sha256") or "").lower()
        kind = str(entry.get("kind") or "")
        if (
            not relative or "\\" in relative or Path(relative).is_absolute()
            or ".." in Path(relative).parts
        ):
            raise BundleVerificationError("Runtime bundle contains an unsafe relative path")
        if relative in seen_paths:
            raise BundleVerificationError(f"Runtime bundle repeats file path {relative!r}")
        if len(expected) != 64 or any(ch not in "0123456789abcdef" for ch in expected):
            raise BundleVerificationError(f"Runtime bundle has an invalid SHA-256 for {relative!r}")
        if kind not in {"agent_catalog", "policy", "model", "runtime_config", "license"}:
            raise BundleVerificationError(f"Runtime bundle contains unknown file kind {kind!r}")
        file_path = (bundle_root / relative).resolve()
        try:
            file_path.relative_to(bundle_root)
        except ValueError:
            raise BundleVerificationError(f"Runtime bundle path escapes root: {relative!r}") from None
        if not file_path.is_file():
            raise BundleVerificationError(f"Runtime bundle file is missing: {relative!r}")
        actual = _sha256_file(file_path)
        if actual != expected:
            raise BundleVerificationError(f"Runtime bundle file digest mismatch: {relative!r}")
        if kind in {"agent_catalog", "policy"}:
            seen_kinds.add(kind)
        if kind == "model":
            for required in ("model_id", "model_version", "role", "architecture"):
                if not entry.get(required):
                    raise BundleVerificationError(f"Model entry {relative!r} is missing {required}")
        files.append(
            VerifiedBundleFile(
                kind=kind,
                path=file_path,
                sha256=actual,
                model_id=entry.get("model_id"),
                model_version=entry.get("model_version"),
                role=entry.get("role"),
                architecture=entry.get("architecture"),
                metadata=dict(entry.get("metadata") or {}),
            )
        )
        seen_paths.add(relative)

    missing = set(required_file_kinds) - seen_kinds
    if missing:
        raise BundleVerificationError(
            "Runtime bundle omits required signed files: " + ", ".join(sorted(missing))
        )
    return VerifiedRuntimeBundle(
        bundle_id=bundle_id,
        version=version,
        manifest_sha256=hashlib.sha256(manifest_file.read_bytes()).hexdigest(),
        files=tuple(files),
        signed_by=signed_by,
    )
