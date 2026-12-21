"""SAM 3 image proposer backed by an explicitly installed, digest-verified checkpoint.

There is intentionally no Hugging Face auto-download path here. The worker deployment must
stage the approved checkpoint and configure its path and SHA-256 from the signed model manifest.
"""
from __future__ import annotations

import os

import numpy as np

from ..types import RawCandidate
from .base import register
from .sam3_1 import CheckpointRef, Sam3Backend, Sam3BackendConfig


@register("proposer", "sam3")
class Sam3Proposer:
    def __init__(
        self,
        cfg,
        name: str = "sam3",
        image_checkpoint_path: str | None = None,
        image_checkpoint_sha256: str | None = None,
        device: str = "cuda",
        workspace_root: str | None = None,
        **_,
    ):
        checkpoint_path = image_checkpoint_path or os.environ.get("PVH_SAM3_IMAGE_CHECKPOINT")
        checkpoint_sha = image_checkpoint_sha256 or os.environ.get("PVH_SAM3_IMAGE_SHA256")
        if not checkpoint_path or not checkpoint_sha:
            raise ValueError(
                "SAM proposer requires PVH_SAM3_IMAGE_CHECKPOINT and PVH_SAM3_IMAGE_SHA256 "
                "or explicit image_checkpoint_path/image_checkpoint_sha256 parameters"
            )
        self.cfg, self.name = cfg, name
        self.backend = Sam3Backend(
            Sam3BackendConfig(
                workspace_root=workspace_root or os.environ.get("PVH_WORKER_WORKSPACE", "."),
                image_checkpoint=CheckpointRef(path=checkpoint_path, sha256=checkpoint_sha),
                device=device,
            )
        )

    def propose(self, image: np.ndarray, frame_index: int) -> list[RawCandidate]:
        output: list[RawCandidate] = []
        for spec in self.cfg.classes:
            prompt = (spec.prompt or spec.name).strip()
            candidates = self.backend.segment_image(
                image,
                prompt=prompt,
                label=spec.name,
                confidence_threshold=spec.min_score,
            )
            output.extend(candidates)
        return output

