"""Signed, locally enforced worker policy for cloud and on-prem execution."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..server.bundles import VerifiedRuntimeBundle, BundleVerificationError
from ..server.db import HostedRun


@dataclass(frozen=True)
class WorkerPolicy:
    policy_id: str
    version: str
    max_frames_per_run: int
    max_chunk_frames: int
    allowed_model_ids: frozenset[str]
    allowed_actions: frozenset[str]
    allowed_geometry_types: frozenset[str]
    require_human_review: bool
    allow_agent_approval: bool
    allow_agent_write: bool
    max_proposals_per_frame: int

    @classmethod
    def from_verified_bundle(cls, bundle: VerifiedRuntimeBundle) -> "WorkerPolicy":
        item = bundle.resolve_file(kind="policy")
        try:
            payload: dict[str, Any] = json.loads(item.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise BundleVerificationError("Signed worker policy file is malformed") from None
        if payload.get("schema_version") != 1:
            raise BundleVerificationError("Unsupported worker policy schema")
        if not payload.get("policy_id") or not payload.get("version"):
            raise BundleVerificationError("Worker policy identity is required")

        # These values are security invariants, not negotiable model/prompt settings.
        if payload.get("require_human_review") is not True:
            raise BundleVerificationError("Worker policy must require human review")
        if payload.get("allow_agent_approval") is not False:
            raise BundleVerificationError("Agents may not approve their own annotation chunks")
        if payload.get("allow_agent_write") is not False:
            raise BundleVerificationError("Agents may not write to CVAT")
        max_frames = int(payload.get("max_frames_per_run", 0))
        max_chunk = int(payload.get("max_chunk_frames", 0))
        max_proposals = int(payload.get("max_proposals_per_frame", 0))
        if min(max_frames, max_chunk, max_proposals) < 1:
            raise BundleVerificationError("Worker policy limits must be positive")
        model_ids = frozenset(str(value) for value in payload.get("allowed_model_ids", []))
        actions = frozenset(str(value) for value in payload.get("allowed_actions", []))
        geometries = frozenset(str(value) for value in payload.get("allowed_geometry_types", []))
        if not model_ids or not actions or not geometries:
            raise BundleVerificationError("Worker policy model, action and geometry allow-lists are required")
        if not geometries.issubset({"rectangle", "mask", "polygon"}):
            raise BundleVerificationError("Worker policy contains unsupported CVAT geometry")
        return cls(
            policy_id=str(payload["policy_id"]),
            version=str(payload["version"]),
            max_frames_per_run=max_frames,
            max_chunk_frames=max_chunk,
            allowed_model_ids=model_ids,
            allowed_actions=actions,
            allowed_geometry_types=geometries,
            require_human_review=True,
            allow_agent_approval=False,
            allow_agent_write=False,
            max_proposals_per_frame=max_proposals,
        )

    def validate_model(self, model_id: str) -> None:
        if model_id not in self.allowed_model_ids:
            raise BundleVerificationError(
                f"Model {model_id!r} is not allowed by signed policy {self.policy_id}:{self.version}"
            )

    def validate_run(self, run: HostedRun) -> None:
        frame_count = int(run.frame_end) - int(run.frame_start) + 1
        if frame_count < 1 or frame_count > self.max_frames_per_run:
            raise BundleVerificationError(
                f"Run frame count {frame_count} exceeds signed policy limit {self.max_frames_per_run}"
            )
        if int(run.chunk_frames) < 1 or int(run.chunk_frames) > self.max_chunk_frames:
            raise BundleVerificationError(
                f"Run chunk size {run.chunk_frames} exceeds signed policy limit {self.max_chunk_frames}"
            )
        plan = run.plan_json or {}
        action = str(plan.get("action") or "")
        if action and action not in self.allowed_actions:
            raise BundleVerificationError(
                f"Action {action!r} is not allowed by signed policy {self.policy_id}:{self.version}"
            )
