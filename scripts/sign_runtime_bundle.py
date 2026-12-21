#!/usr/bin/env python3
"""Build and Ed25519-sign a CVAT-HARNESS offline runtime bundle.

The private key is supplied through an environment variable and is never written into the
bundle or logs. In production, the signing operation should be backed by the release KMS/HSM.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any


def _canonical_json(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_signed_manifest(
    *,
    root: Path,
    files_manifest: Path,
    bundle_id: str,
    version: str,
    signed_by: str,
    expires_at: str,
    private_key_b64: str,
) -> tuple[dict[str, Any], str]:
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    except ImportError as exc:
        raise RuntimeError("Install the CVAT-HARNESS release dependencies before signing") from exc

    bundle_root = root.resolve()
    file_list_path = files_manifest.resolve()
    try:
        file_list_path.relative_to(bundle_root)
    except ValueError:
        raise ValueError("files manifest must be inside the bundle root") from None
    raw = json.loads(file_list_path.read_text(encoding="utf-8"))
    entries = raw.get("files") if isinstance(raw, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("files manifest must contain a non-empty files array")

    signed_entries = []
    seen: set[str] = set()
    kinds: set[str] = set()
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError("each files entry must be an object")
        relative = str(item.get("path") or "")
        kind = str(item.get("kind") or "")
        if (
            not relative
            or "\\" in relative
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
        ):
            raise ValueError(f"unsafe bundle path: {relative!r}")
        if relative in seen or relative == "manifest.json":
            raise ValueError(f"duplicate/reserved bundle path: {relative!r}")
        path = (bundle_root / relative).resolve()
        try:
            path.relative_to(bundle_root)
        except ValueError:
            raise ValueError(f"bundle path escapes root: {relative!r}") from None
        if not path.is_file():
            raise FileNotFoundError(f"bundle file does not exist: {relative}")
        if kind not in {"agent_catalog", "policy", "model", "runtime_config", "license"}:
            raise ValueError(f"unsupported bundle file kind: {kind!r}")
        entry = {"path": relative, "kind": kind, "sha256": _sha256(path)}
        if kind == "model":
            for key in ("model_id", "model_version", "role", "architecture"):
                value = str(item.get(key) or "").strip()
                if not value:
                    raise ValueError(f"model entry {relative!r} requires {key}")
                entry[key] = value
        if item.get("metadata") is not None:
            if not isinstance(item["metadata"], dict):
                raise ValueError("bundle metadata must be an object")
            entry["metadata"] = item["metadata"]
        signed_entries.append(entry)
        seen.add(relative)
        kinds.add(kind)

    missing = {"agent_catalog", "policy"} - kinds
    if missing:
        raise ValueError("bundle is missing required file kinds: " + ", ".join(sorted(missing)))

    expiry = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
    if expiry.tzinfo is None:
        raise ValueError("expires_at must include a timezone")

    private_bytes = base64.b64decode(private_key_b64, validate=True)
    private_key = Ed25519PrivateKey.from_private_bytes(private_bytes)
    payload = {
        "schema_version": 1,
        "bundle_id": bundle_id,
        "version": version,
        "signed_by": signed_by,
        "expires_at": expiry.isoformat(),
        "files": signed_entries,
    }
    signature = private_key.sign(_canonical_json(payload))
    public_key = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    envelope = {
        "payload": payload,
        "signature": base64.b64encode(signature).decode("ascii"),
    }
    return envelope, base64.b64encode(public_key).decode("ascii")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="bundle root directory")
    parser.add_argument("--files", required=True, help="relative JSON files manifest inside bundle root")
    parser.add_argument("--bundle-id", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--signed-by", required=True)
    parser.add_argument("--expires-at", required=True, help="timezone-aware ISO-8601 expiry")
    parser.add_argument(
        "--private-key-env",
        default="PVH_RELEASE_ED25519_PRIVATE_KEY_B64",
        help="environment variable containing raw 32-byte Ed25519 private key in base64",
    )
    args = parser.parse_args(argv)

    key = os.environ.get(args.private_key_env, "")
    if not key:
        raise SystemExit(f"Signing key environment variable {args.private_key_env} is not configured")
    root = Path(args.root).expanduser().resolve()
    envelope, public_key = build_signed_manifest(
        root=root,
        files_manifest=root / args.files,
        bundle_id=args.bundle_id,
        version=args.version,
        signed_by=args.signed_by,
        expires_at=args.expires_at,
        private_key_b64=key,
    )
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(envelope, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Signed bundle manifest written: {manifest_path}")
    print(f"Trusted public key (base64): {public_key}")
    print("Private signing material was not written to the bundle.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
