"""Internal typed vision functions used by CVAT-HARNESS agents.

These functions are Python backend calls, not MCP tools or external network endpoints.
The same contract can be served by SAM, a lightweight local backend, or an approved worker pool.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..geometry import box_from_mask, encode_mask_points, mask_to_polygons
from .sam3_1 import Sam3Backend


class VisionToolError(RuntimeError):
    """A vision capability call failed its context or output checks."""


@dataclass(frozen=True)
class VisionCallContext:
    organization_id: str
    project_id: str
    task_id: int
    job_id: int
    run_id: str
    frame_start: int
    frame_end: int
    allowed_labels: tuple[str, ...]


@dataclass(frozen=True)
class VisionMaskProposal:
    task_id: int
    job_id: int
    run_id: str
    frame: int
    label: str
    mask: np.ndarray
    box: tuple[int, int, int, int]
    mask_points: tuple[int, ...]
    score: float
    model_id: str
    model_version: str
    provenance: str = "local_model"
    requires_human_review: bool = True


class VisionBackendTools:
    """Closed internal capability facade over an installed segmentation backend."""

    def __init__(self, backend: Sam3Backend, *, model_id: str, model_version: str):
        self.backend = backend
        self.model_id = model_id
        self.model_version = model_version

    @staticmethod
    def _validate_context(context: VisionCallContext, frame: int, label: str) -> None:
        if not context.organization_id or not context.project_id or not context.run_id:
            raise VisionToolError("Vision call is missing authorized tenant/project/run context")
        if context.task_id <= 0 or context.job_id <= 0:
            raise VisionToolError("Vision call is missing authorized CVAT task/job IDs")
        if frame < context.frame_start or frame > context.frame_end:
            raise VisionToolError("Vision call frame is outside the authorized run interval")
        if label not in context.allowed_labels:
            raise VisionToolError(f"Label {label!r} is not in the authoritative CVAT label schema")

    def segment_frame(
        self,
        context: VisionCallContext,
        image: np.ndarray,
        *,
        frame: int,
        label: str,
        prompt: str | None = None,
        positive_box: tuple[int, int, int, int] | None = None,
        negative_box: tuple[int, int, int, int] | None = None,
        max_candidates: int = 24,
    ) -> list[VisionMaskProposal]:
        self._validate_context(context, frame, label)
        if max_candidates < 1 or max_candidates > 100:
            raise ValueError("max_candidates must be between 1 and 100")
        backend_kwargs: dict[str, Any] = {
            "prompt": (prompt or label),
            "label": label,
        }
        if positive_box is not None:
            backend_kwargs["positive_box"] = positive_box
        if negative_box is not None:
            backend_kwargs["negative_box"] = negative_box
        candidates = self.backend.segment_image(image, **backend_kwargs)
        candidates.sort(key=lambda candidate: float(candidate.score), reverse=True)
        output: list[VisionMaskProposal] = []
        for candidate in candidates[:max_candidates]:
            mask = np.asarray(candidate.mask).astype(bool)
            if mask.ndim != 2 or mask.shape != image.shape[:2] or not mask.any():
                continue
            box = box_from_mask(mask)
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            output.append(
                VisionMaskProposal(
                    task_id=context.task_id,
                    job_id=context.job_id,
                    run_id=context.run_id,
                    frame=frame,
                    label=label,
                    mask=mask,
                    box=box,
                    mask_points=tuple(encode_mask_points(mask)),
                    score=float(candidate.score),
                    model_id=self.model_id,
                    model_version=self.model_version,
                )
            )
        return output

    def mask_to_polygon(self, proposal: VisionMaskProposal) -> list[list[float]]:
        """Convert a mask to polygon only when topology can be preserved."""
        if proposal.mask is None or not np.asarray(proposal.mask).any():
            raise VisionToolError("Cannot convert an empty mask to polygon")
        return mask_to_polygons(proposal.mask)

    def start_video_session(self, resource_path: str) -> str:
        return self.backend.start_video_session(resource_path)

    def add_video_prompt(self, session_id: str, **prompt: Any) -> list[Any]:
        return self.backend.add_video_prompt(session_id, **prompt)

    def propagate_video(self, session_id: str, **options: Any):
        yield from self.backend.propagate_video(session_id, **options)

    def close_video_session(self, session_id: str) -> None:
        self.backend.close_video_session(session_id)
