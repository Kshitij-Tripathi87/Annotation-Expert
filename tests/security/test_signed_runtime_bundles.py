from __future__ import annotations

import base64
import hashlib
import json
from datetime import datetime, timedelta, timezone

import pytest

from cvat_harness.server.bundles import BundleVerificationError, verify_runtime_bundle


def sign_payload(payload, private_key):
    from cryptography.hazmat.primitives import serialization

    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    public = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    envelope = {
        "payload": payload,
        "signature": base64.b64encode(private_key.sign(canonical)).decode("ascii"),
    }
    return envelope, base64.b64encode(public).decode("ascii")


def make_bundle(tmp_path, private_key):
    root = tmp_path / "bundle"
    (root / "agents").mkdir(parents=True)
    (root / "policies").mkdir()
    (root / "models").mkdir()
    agent = root / "agents" / "catalog.json"
    policy = root / "policies" / "default.json"
    model = root / "models" / "sam3-image.pt"
    agent.write_text('{"agents":["vision_segmenter"]}', encoding="utf-8")
    policy.write_text('{"require_human_review":true}', encoding="utf-8")
    model.write_bytes(b"staged-sam-checkpoint")

    def entry(path, kind, **extra):
        return {
            "path": path.relative_to(root).as_posix(),
            "kind": kind,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            **extra,
        }

    payload = {
        "schema_version": 1,
        "bundle_id": "cvat-harness-runtime",
        "version": "2026.12.19.1",
        "signed_by": "cvat-harness-release",
        "issued_at": datetime.now(timezone.utc).isoformat(),
        "expires_at": (datetime.now(timezone.utc) + timedelta(days=30)).isoformat(),
        "files": [
            entry(agent, "agent_catalog"),
            entry(policy, "policy"),
            entry(
                model,
                "model",
                model_id="sam3-image",
                model_version="sam3.1-image-2026.12",
                role="segmenter",
                architecture="sam3_image",
            ),
        ],
    }
    envelope, public_key = sign_payload(payload, private_key)
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(envelope), encoding="utf-8")
    return root, manifest, public_key


def test_verify_signed_runtime_bundle_and_resolve_model(tmp_path):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    private_key = Ed25519PrivateKey.generate()
    root, manifest, public = make_bundle(tmp_path, private_key)

    verified = verify_runtime_bundle(
        root=root,
        manifest_path=manifest,
        trusted_public_key_b64=public,
    )
    assert verified.bundle_id == "cvat-harness-runtime"
    assert verified.agent_catalog_verified
    assert verified.policy_bundle_verified
    model = verified.resolve_model(role="segmenter")
    assert model.model_id == "sam3-image"
    assert model.model_version == "sam3.1-image-2026.12"
    assert model.path.read_bytes() == b"staged-sam-checkpoint"


def test_reject_tampered_model_file_even_if_manifest_signature_is_valid(tmp_path):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    root, manifest, public = make_bundle(tmp_path, Ed25519PrivateKey.generate())
    (root / "models" / "sam3-image.pt").write_bytes(b"tampered")
    with pytest.raises(BundleVerificationError, match="digest mismatch"):
        verify_runtime_bundle(root=root, manifest_path=manifest, trusted_public_key_b64=public)


def test_reject_manifest_signed_by_unknown_key(tmp_path):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    _, manifest, _ = make_bundle(tmp_path, Ed25519PrivateKey.generate())
    unrelated = Ed25519PrivateKey.generate()
    from cryptography.hazmat.primitives import serialization
    public = base64.b64encode(unrelated.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )).decode("ascii")
    with pytest.raises(BundleVerificationError, match="signature is not trusted"):
        verify_runtime_bundle(
            root=manifest.parent,
            manifest_path=manifest,
            trusted_public_key_b64=public,
        )


def test_reject_expired_runtime_bundle(tmp_path):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    private_key = Ed25519PrivateKey.generate()
    root, manifest, public = make_bundle(tmp_path, private_key)
    envelope = json.loads(manifest.read_text(encoding="utf-8"))
    envelope["payload"]["expires_at"] = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    canonical = json.dumps(
        envelope["payload"],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    envelope["signature"] = base64.b64encode(private_key.sign(canonical)).decode("ascii")
    manifest.write_text(json.dumps(envelope), encoding="utf-8")

    with pytest.raises(BundleVerificationError, match="expired"):
        verify_runtime_bundle(root=root, manifest_path=manifest, trusted_public_key_b64=public)


def test_reject_bundle_path_escape(tmp_path):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    private_key = Ed25519PrivateKey.generate()
    root, manifest, public = make_bundle(tmp_path, private_key)
    envelope = json.loads(manifest.read_text(encoding="utf-8"))
    envelope["payload"]["files"][0]["path"] = "../outside"
    canonical = json.dumps(
        envelope["payload"],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    envelope["signature"] = base64.b64encode(private_key.sign(canonical)).decode("ascii")
    manifest.write_text(json.dumps(envelope), encoding="utf-8")

    with pytest.raises(BundleVerificationError, match="unsafe relative path"):
        verify_runtime_bundle(root=root, manifest_path=manifest, trusted_public_key_b64=public)
