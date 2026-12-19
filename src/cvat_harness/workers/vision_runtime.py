"""Real vision proposal runtime for the leased CVAT-HARNESS worker."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..backends.sam3_1 import Sam3Backend
from ..backends.vision_tools import VisionBackendTools, VisionCallContext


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
        self.tools = VisionBackendTools(
            backend,
            model_id=identity.model_id,
            model_version=identity.version,
        )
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

        vision_context = VisionCallContext(
            organization_id=str(context.get("organization_id") or ""),
            project_id=str(context.get("project_id") or ""),
            task_id=int(context.get("task_id") or 0),
            job_id=int(context.get("job_id") or 0),
            run_id=str(context.get("run_id") or ""),
            frame_start=int(context.get("frame_start", frame_index)),
            frame_end=int(context.get("frame_end", frame_index)),
            allowed_labels=tuple(str(label).strip() for label in labels if str(label).strip()),
        )
        selection = context.get("selection") or {}
        selection_box = None
        if (
            selection
            and int(selection.get("frame", -1)) == frame_index
            and all(name in selection for name in ("x1", "y1", "x2", "y2"))
        ):
            selection_box = tuple(int(selection[name]) for name in ("x1", "y1", "x2", "y2"))

        proposals: list[dict[str, Any]] = []
        for label in vision_context.allowed_labels:
            results = self.tools.segment_frame(
                vision_context,
                image,
                frame=frame_index,
                label=label,
                positive_box=selection_box,
                max_candidates=self.max_proposals_per_frame,
            )
            for candidate in results:
                proposals.append({
                    "label": candidate.label,
                    "box": list(candidate.box),
                    "mask": candidate.mask,
                    "score": candidate.score,
                    # Vision output is a proposal. Verification/review decides acceptance.
                    "decision": "review",
                    "model_id": candidate.model_id,
                    "model_version": candidate.model_version,
                    "provenance": candidate.provenance,
                    "reasons": ["sam3_promptable_mask_requires_human_review"],
                })
        proposals.sort(key=lambda item: float(item["score"]), reverse=True)
        return proposals[: self.max_proposals_per_frame]
