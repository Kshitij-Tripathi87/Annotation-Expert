"""Three logical specialist roles + human-only mutation tools with strict schemas.

Roles:
- ``context_perception``: active CVAT context, authorized jobs, frame fetch, visual description.
- ``annotation``: detector, segmenter, tracker, project-scoped exemplar memory.
- ``review_verification``: candidate verification and review chunk preview.
- ``human_only``: approval, write, and undo (strictly non-callable by agents/LLMs).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..geometry import box_from_mask, decode_mask_rle, encode_mask_rle, mask_to_polygon
from .contracts import Role
from .tool_dispatcher import SpecialistRole, ToolDefinition, ToolDispatcher, ToolRisk


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---- Schemas ----
class EmptyIn(_Strict):
    pass


class FrameIn(_Strict):
    task_id: int = Field(gt=0)
    frame: int = Field(ge=0)


class DetectIn(_Strict):
    task_id: int = Field(gt=0)
    frame_start: int = Field(ge=0)
    frame_end: int = Field(ge=0)
    classes: list[str] = Field(default_factory=list)
    selection: Optional[list[int]] = None


class TrackIn(_Strict):
    task_id: int = Field(gt=0)
    frame_start: int = Field(ge=0)
    frame_end: int = Field(ge=0)
    seed_box: Optional[list[int]] = None


class VerifyIn(_Strict):
    task_id: int = Field(gt=0)
    proposals: list[dict[str, Any]] = Field(default_factory=list)


class MemoryIn(_Strict):
    class_name: str = Field(min_length=1, max_length=200)
    limit: int = Field(default=5, ge=1, le=20)


class PreviewIn(_Strict):
    chunk_index: int = Field(ge=0)


class HumanActionIn(_Strict):
    chunk_index: int = Field(default=0, ge=0)
    reason: str = ""


class GenericOut(BaseModel):
    provenance: str = "deterministic_rules"
    evidence_refs: list[str] = Field(default_factory=list)
    model_config = ConfigDict(extra="allow")


class ContextOut(GenericOut):
    task_id: Optional[int] = None
    job_id: Optional[int] = None
    frame: Optional[int] = None
    source: str = "user_selected"


class JobsOut(GenericOut):
    jobs: list[dict[str, Any]] = Field(default_factory=list)


class FrameOut(GenericOut):
    task_id: int
    frame: int
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class DescribeOut(GenericOut):
    description: str
    visible_objects: list[str] = Field(default_factory=list)


class DetectOut(GenericOut):
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    unresolved_frames: list[int] = Field(default_factory=list)


class TrackOut(GenericOut):
    tracks: list[dict[str, Any]] = Field(default_factory=list)
    unresolved_frames: list[int] = Field(default_factory=list)


class VerifyOut(GenericOut):
    accepted: int = Field(ge=0)
    review_required: int = Field(ge=0)
    rejected: int = Field(ge=0)
    issues: list[str] = Field(default_factory=list)


class MemoryOut(GenericOut):
    exemplars: list[dict[str, Any]] = Field(default_factory=list)
    guidelines: list[dict[str, Any]] = Field(default_factory=list)


class PreviewOut(GenericOut):
    chunk_index: int
    summary: dict[str, Any] = Field(default_factory=dict)
    requires_human_approval: bool = True


class MaskIn(_Strict):
    mask_rle: dict[str, Any]


class MaskGeometryOut(GenericOut):
    bbox_xyxy: Optional[list[int]] = None
    mask: Optional[dict[str, Any]] = None
    polygon: Optional[list[list[int]]] = None
    polygon_raster_iou: Optional[float] = None


def _default_encode_mask(args: MaskIn, _ctx, _p) -> dict[str, Any]:
    mask = decode_mask_rle(args.mask_rle)
    return {"mask": encode_mask_rle(mask), "provenance": "deterministic_geometry"}


def _default_mask_to_bbox(args: MaskIn, _ctx, _p) -> dict[str, Any]:
    mask = decode_mask_rle(args.mask_rle)
    return {"bbox_xyxy": list(box_from_mask(mask)), "provenance": "deterministic_geometry"}


def _default_mask_to_polygon(args: MaskIn, _ctx, _p) -> dict[str, Any]:
    mask = decode_mask_rle(args.mask_rle)
    poly, iou = mask_to_polygon(mask)
    return {"polygon": poly, "polygon_raster_iou": iou, "provenance": "deterministic_geometry"}


def build_default_dispatcher(
    *,
    handlers: dict[str, Callable] | None = None,
    audit_sink: Callable | None = None,
) -> ToolDispatcher:
    """Register all 14 governed agent + human-only tools with strict role boundaries."""
    h = handlers or {}
    dispatcher = ToolDispatcher(audit_sink=audit_sink)

    definitions = [
        # Context / perception specialist
        ToolDefinition(
            name="get_active_context",
            role_owner=SpecialistRole.CONTEXT_PERCEPTION,
            risk=ToolRisk.READ,
            min_role=Role.VIEWER,
            description="Read active authorized CVAT task, job, frame, and context provenance.",
            input_schema=EmptyIn,
            output_schema=ContextOut,
            preconditions=("authenticated_principal",),
            postconditions=("context_bound_to_org",),
            handler=h.get("get_active_context"),
        ),
        ToolDefinition(
            name="list_authorized_jobs",
            role_owner=SpecialistRole.CONTEXT_PERCEPTION,
            risk=ToolRisk.READ,
            min_role=Role.VIEWER,
            description="List enabled CVAT jobs permitted for the caller's organization and projects.",
            input_schema=EmptyIn,
            output_schema=JobsOut,
            handler=h.get("list_authorized_jobs"),
        ),
        ToolDefinition(
            name="get_frame",
            role_owner=SpecialistRole.CONTEXT_PERCEPTION,
            risk=ToolRisk.READ,
            min_role=Role.VIEWER,
            description="Fetch metadata/reference for one authorized frame.",
            input_schema=FrameIn,
            output_schema=FrameOut,
            handler=h.get("get_frame"),
        ),
        ToolDefinition(
            name="describe_frame",
            role_owner=SpecialistRole.CONTEXT_PERCEPTION,
            risk=ToolRisk.SPECIALIST_INFERENCE,
            min_role=Role.ANNOTATOR,
            description="Ground visual scene and selected object using the registered Context VLM.",
            input_schema=FrameIn,
            output_schema=DescribeOut,
            max_retries=1,
            handler=h.get("describe_frame"),
        ),
        # Annotation specialist
        ToolDefinition(
            name="run_detector",
            role_owner=SpecialistRole.ANNOTATION,
            risk=ToolRisk.SPECIALIST_INFERENCE,
            min_role=Role.ANNOTATOR,
            description="Generate candidate bounding boxes across an authorized frame range.",
            input_schema=DetectIn,
            output_schema=DetectOut,
            max_retries=1,
            handler=h.get("run_detector"),
        ),
        ToolDefinition(
            name="run_segmenter",
            role_owner=SpecialistRole.ANNOTATION,
            risk=ToolRisk.SPECIALIST_INFERENCE,
            min_role=Role.ANNOTATOR,
            description="Generate candidate masks for an authorized frame range when configured.",
            input_schema=DetectIn,
            output_schema=DetectOut,
            max_retries=1,
            handler=h.get("run_segmenter"),
        ),
        ToolDefinition(
            name="track_sequence",
            role_owner=SpecialistRole.ANNOTATION,
            risk=ToolRisk.COMPUTE,
            min_role=Role.ANNOTATOR,
            description="Track object identities across consecutive frames and flag occlusions.",
            input_schema=TrackIn,
            output_schema=TrackOut,
            handler=h.get("track_sequence"),
        ),
        ToolDefinition(
            name="retrieve_exemplars",
            role_owner=SpecialistRole.ANNOTATION,
            risk=ToolRisk.MEMORY_READ,
            min_role=Role.ANNOTATOR,
            description="Retrieve project-scoped approved exemplars and guidelines.",
            input_schema=MemoryIn,
            output_schema=MemoryOut,
            handler=h.get("retrieve_exemplars"),
        ),
        ToolDefinition(
            name="mask_to_bbox",
            role_owner=SpecialistRole.ANNOTATION,
            risk=ToolRisk.COMPUTE,
            min_role=Role.ANNOTATOR,
            description="Compute tight bounding box from a binary RLE mask.",
            input_schema=MaskIn,
            output_schema=MaskGeometryOut,
            handler=h.get("mask_to_bbox", _default_mask_to_bbox),
        ),
        ToolDefinition(
            name="mask_to_polygon",
            role_owner=SpecialistRole.ANNOTATION,
            risk=ToolRisk.COMPUTE,
            min_role=Role.ANNOTATOR,
            description="Extract fidelity-checked polygon if mask is single and hole-free.",
            input_schema=MaskIn,
            output_schema=MaskGeometryOut,
            handler=h.get("mask_to_polygon", _default_mask_to_polygon),
        ),
        ToolDefinition(
            name="encode_mask",
            role_owner=SpecialistRole.ANNOTATION,
            risk=ToolRisk.COMPUTE,
            min_role=Role.ANNOTATOR,
            description="Preserve binary mask in lossless row-major RLE format.",
            input_schema=MaskIn,
            output_schema=MaskGeometryOut,
            handler=h.get("encode_mask", _default_encode_mask),
        ),
        # Review / verification specialist
        ToolDefinition(
            name="verify_proposal",
            role_owner=SpecialistRole.REVIEW_VERIFICATION,
            risk=ToolRisk.SPECIALIST_INFERENCE,
            min_role=Role.ANNOTATOR,
            description="Verify geometry, class consistency, uncertainty, and missed intervals.",
            input_schema=VerifyIn,
            output_schema=VerifyOut,
            max_retries=1,
            handler=h.get("verify_proposal"),
        ),
        ToolDefinition(
            name="preview_chunk",
            role_owner=SpecialistRole.REVIEW_VERIFICATION,
            risk=ToolRisk.READ,
            min_role=Role.VIEWER,
            description="Prepare a reviewable chunk summary requiring explicit human approval.",
            input_schema=PreviewIn,
            output_schema=PreviewOut,
            handler=h.get("preview_chunk"),
        ),
        # Human-only mutation actions (NEVER callable by LLMs/agents)
        ToolDefinition(
            name="approve_chunk",
            role_owner=SpecialistRole.HUMAN_ONLY,
            risk=ToolRisk.HUMAN_APPROVAL_ONLY,
            min_role=Role.ANNOTATOR,
            description="Human-only approval bound to proposal digest and CVAT revision.",
            input_schema=HumanActionIn,
            output_schema=GenericOut,
            agent_callable=False,
            idempotent=False,
        ),
        ToolDefinition(
            name="write_approved_chunk",
            role_owner=SpecialistRole.HUMAN_ONLY,
            risk=ToolRisk.HUMAN_APPROVED_WRITE,
            min_role=Role.ANNOTATOR,
            description="Server mutation writing explicitly approved drafts with readback check.",
            input_schema=HumanActionIn,
            output_schema=GenericOut,
            agent_callable=False,
            idempotent=False,
        ),
        ToolDefinition(
            name="undo_verified_run",
            role_owner=SpecialistRole.HUMAN_ONLY,
            risk=ToolRisk.EXPLICIT_HUMAN_UNDO,
            min_role=Role.ANNOTATOR,
            description="Explicit human undo deleting only unchanged agent-created shapes.",
            input_schema=HumanActionIn,
            output_schema=GenericOut,
            agent_callable=False,
            idempotent=False,
        ),
    ]
    for td in definitions:
        dispatcher.register(td)
    return dispatcher
