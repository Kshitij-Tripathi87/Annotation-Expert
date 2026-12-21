from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cvat_harness.server.bundles import BundleVerificationError, VerifiedBundleFile, VerifiedRuntimeBundle
from cvat_harness.workers.policy import WorkerPolicy


def verified_bundle(tmp_path: Path, payload: dict) -> VerifiedRuntimeBundle:
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return VerifiedRuntimeBundle(
        bundle_id="test",
        version="1",
        manifest_sha256="a" * 64,
        signed_by="test-key",
        files=(
            VerifiedBundleFile(
                kind="policy",
                path=path,
                sha256="b" * 64,
            ),
        ),
    )


def base_policy():
    return {
        "schema_version": 1,
        "policy_id": "supervised-test",
        "version": "1.0.0",
        "require_human_review": True,
        "allow_agent_approval": False,
        "allow_agent_write": False,
        "max_frames_per_run": 3000,
        "max_chunk_frames": 300,
        "max_proposals_per_frame": 24,
        "allowed_model_ids": ["sam3-image"],
        "allowed_actions": ["annotate_range", "track_selected_part"],
        "allowed_geometry_types": ["rectangle", "mask", "polygon"],
    }


def test_worker_policy_requires_human_approval_and_rejects_agent_write(tmp_path):
    payload = base_policy()
    payload["allow_agent_write"] = True
    with pytest.raises(BundleVerificationError, match="may not write"):
        WorkerPolicy.from_verified_bundle(verified_bundle(tmp_path, payload))


def test_worker_policy_rejects_missing_human_review(tmp_path):
    payload = base_policy()
    payload["require_human_review"] = False
    with pytest.raises(BundleVerificationError, match="require human review"):
        WorkerPolicy.from_verified_bundle(verified_bundle(tmp_path, payload))


def test_worker_policy_enforces_run_frame_and_chunk_budgets(tmp_path):
    policy = WorkerPolicy.from_verified_bundle(verified_bundle(tmp_path, base_policy()))
    policy.validate_model("sam3-image")

    valid = SimpleNamespace(
        frame_start=10,
        frame_end=200,
        chunk_frames=100,
        plan_json={"action": "annotate_range"},
    )
    policy.validate_run(valid)

    invalid_range = SimpleNamespace(
        frame_start=0,
        frame_end=4000,
        chunk_frames=100,
        plan_json={"action": "annotate_range"},
    )
    with pytest.raises(BundleVerificationError, match="frame count"):
        policy.validate_run(invalid_range)

    invalid_chunk = SimpleNamespace(
        frame_start=0,
        frame_end=200,
        chunk_frames=1000,
        plan_json={"action": "annotate_range"},
    )
    with pytest.raises(BundleVerificationError, match="chunk size"):
        policy.validate_run(invalid_chunk)


def test_worker_policy_rejects_model_and_action_not_in_allow_list(tmp_path):
    policy = WorkerPolicy.from_verified_bundle(verified_bundle(tmp_path, base_policy()))
    with pytest.raises(BundleVerificationError, match="not allowed by signed policy"):
        policy.validate_model("unapproved-model")
    with pytest.raises(BundleVerificationError, match="not allowed by signed policy"):
        policy.validate_run(SimpleNamespace(
            frame_start=0,
            frame_end=10,
            chunk_frames=10,
            plan_json={"action": "arbitrary_tool"},
        ))
