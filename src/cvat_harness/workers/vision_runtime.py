"""Real vision proposal runtime for the leased CVAT-HARNESS worker."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..backends.sam3_1 import Sam3Backend
from ..geometry import box_from_mask


@dataclass(frozen=True)
class VisionModelIdentity:
    model_id: str
    version: str


class Sam3MaskProposer:
    """Turn SAM image masks into review-only proposals for the durable chunk worker."""

    def __init__(
        self,
        backend: Sam3Backend,
        identity: VisionModelIdentity,
        *,
        max_proposals_per_frame: int = 100,
    ):
        if not identity.model_id.strip() or not identity.version.strip():
            raise ValueError("SAM model ID and immutable version are required")
        if max_proposals_per_frame < 1:
            raise ValueError("max_proposals_per_frame must be positive")
        self.backend = backend
        self.identity = identity
        self.max_proposals_per_frame = max_proposals_per_frame

    def __call__(
        self,
        image: np.ndarray,
        frame_index: int,
        context: dict[str, Any],
    ) -> list[dict[str, Any]]:
        labels = list(context.get("classes") or context.get("label_names") or [])
        if not labels:
            raise ValueError(
                "No CVAT label names were supplied in authorized task context; refusing unscoped segmentation"
            )

        proposals: list[dict[str, Any]] = []
        for label in labels:
            class_name = str(label).strip()
            if not class_name:
                continue
            masks = self.backend.segment_image(
                image,
                prompt=class_name,
                label=class_name,
            )
            for candidate in masks:
                mask = np.asarray(candidate.mask).astype(bool)
                if mask.shape != image.shape[:2] or not mask.any():
                    continue
                box = box_from_mask(mask)
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                proposals.append({
                    "label": class_name,
                    "box": list(box),
                    "mask": mask,
                    "score": float(candidate.score),
                    # Vision output is a proposal. Verification/review decides acceptance.
                    "decision": "review",
                    "model_id": self.identity.model_id,
                    "model_version": self.identity.version,
                    "provenance": "local_model",
                    "reasons": ["sam3_promptable_mask_requires_human_review"],
                })
        proposals.sort(key=lambda item: float(item["score"]), reverse=True)
        return proposals[: self.max_proposals_per_frame]
