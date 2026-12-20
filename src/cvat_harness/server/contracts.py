"""Typed Pydantic contracts, deterministic state machine, and closed tool registry.

Every component in the integrated application — desktop HUD, API gateway, orchestrator,
model workers, and CVAT mutation service — shares these contracts.
"""
from __future__ import annotations

import enum
import hashlib
import json
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_AFFIRMATIVE_CONFIRM_RE = re.compile(
    r"^\s*(?:yes[\s,]+)?(?:please\s+)?(?:looks?\s+good[\s,.]+)?(?:confirm|approve)(?:\s+(?:it|this|write|batch|chunk|action|now))?\s*[.!]?\s*$",
    re.IGNORECASE,
)


def is_strict_affirmative_phrase(text: str) -> bool:
    """Accept only unambiguous short confirmation phrases; never match negations or hedging."""
    cleaned = (text or "").strip()
    if not cleaned or len(cleaned) > 80:
        return False
    if re.search(r"\b(?:no|not|don't|dont|never|wait|cancel|stop|maybe|later|hold)\b", cleaned, re.IGNORECASE):
        return False
    return bool(_AFFIRMATIVE_CONFIRM_RE.match(cleaned))


def canonical_digest(payload: Any) -> str:
    """Return a deterministic SHA-256 hex digest of any JSON-serializable structure."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class RunState(str, enum.Enum):
    IDLE = "IDLE"
    CONTEXT_VALIDATION = "CONTEXT_VALIDATION"
    CAPTURE_SELECTION = "CAPTURE_SELECTION"
    TRANSCRIPT_REVIEW = "TRANSCRIPT_REVIEW"
    PLAN_GENERATION = "PLAN_GENERATION"
    PLAN_VALIDATION = "PLAN_VALIDATION"
    USER_CONFIRMATION = "USER_CONFIRMATION"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    CHUNK_REVIEW = "CHUNK_REVIEW"
    WRITE_INTENT = "WRITE_INTENT"
    CVAT_WRITE = "CVAT_WRITE"
    SERVER_READBACK = "SERVER_READBACK"
    VERIFIED = "VERIFIED"
    CONFLICT = "CONFLICT"
    RECONCILIATION_REQUIRED = "RECONCILIATION_REQUIRED"
    COMPLETED = "COMPLETED"
    PARTIAL = "PARTIAL"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"


TERMINAL_STATES: frozenset[RunState] = frozenset(
    {RunState.COMPLETED, RunState.PARTIAL, RunState.CANCELLED, RunState.FAILED}
)

ALLOWED_TRANSITIONS: dict[RunState, frozenset[RunState]] = {
    RunState.IDLE: frozenset({RunState.CONTEXT_VALIDATION, RunState.CANCELLED}),
    RunState.CONTEXT_VALIDATION: frozenset({RunState.CAPTURE_SELECTION, RunState.TRANSCRIPT_REVIEW, RunState.FAILED, RunState.CANCELLED}),
    RunState.CAPTURE_SELECTION: frozenset({RunState.TRANSCRIPT_REVIEW, RunState.PLAN_GENERATION, RunState.FAILED, RunState.CANCELLED}),
    RunState.TRANSCRIPT_REVIEW: frozenset({RunState.PLAN_GENERATION, RunState.CANCELLED, RunState.FAILED}),
    RunState.PLAN_GENERATION: frozenset({RunState.PLAN_VALIDATION, RunState.FAILED, RunState.CANCELLED}),
    RunState.PLAN_VALIDATION: frozenset({RunState.USER_CONFIRMATION, RunState.FAILED, RunState.CANCELLED}),
    RunState.USER_CONFIRMATION: frozenset({RunState.QUEUED, RunState.CANCELLED}),
    RunState.QUEUED: frozenset({RunState.RUNNING, RunState.CANCELLED, RunState.FAILED}),
    RunState.RUNNING: frozenset({RunState.CHUNK_REVIEW, RunState.COMPLETED, RunState.PARTIAL, RunState.CANCELLED, RunState.FAILED}),
    RunState.CHUNK_REVIEW: frozenset({RunState.WRITE_INTENT, RunState.RUNNING, RunState.COMPLETED, RunState.PARTIAL, RunState.CANCELLED}),
    RunState.WRITE_INTENT: frozenset({RunState.CVAT_WRITE, RunState.CONFLICT, RunState.FAILED, RunState.CANCELLED}),
    RunState.CVAT_WRITE: frozenset({RunState.SERVER_READBACK, RunState.RECONCILIATION_REQUIRED, RunState.CONFLICT, RunState.FAILED}),
    RunState.SERVER_READBACK: frozenset({RunState.VERIFIED, RunState.CONFLICT, RunState.RECONCILIATION_REQUIRED}),
    RunState.VERIFIED: frozenset({RunState.RUNNING, RunState.CHUNK_REVIEW, RunState.COMPLETED, RunState.PARTIAL, RunState.CANCELLED}),
    RunState.CONFLICT: frozenset({RunState.PARTIAL, RunState.FAILED, RunState.CANCELLED, RunState.RECONCILIATION_REQUIRED}),
    RunState.RECONCILIATION_REQUIRED: frozenset({RunState.VERIFIED, RunState.CONFLICT, RunState.PARTIAL, RunState.FAILED}),
    RunState.COMPLETED: frozenset(),
    RunState.PARTIAL: frozenset(),
    RunState.CANCELLED: frozenset(),
    RunState.FAILED: frozenset(),
}


def validate_transition(current: RunState, target: RunState) -> None:
    if target not in ALLOWED_TRANSITIONS[current]:
        raise ValueError(f"Illegal run state transition: {current.value} -> {target.value}")


class Role(str, enum.Enum):
    VIEWER = "viewer"
    ANNOTATOR = "annotator"
    REVIEWER = "reviewer"
    ADMIN = "admin"


class ExecutionMode(str, enum.Enum):
    MODE_A_NO_VLM = "mode_a_no_vlm"
    MODE_B_LLM_ASSISTED = "mode_b_llm_assisted"
    MODE_C_MULTIMODAL = "mode_c_multimodal"


class ContextSource(str, enum.Enum):
    API_CONFIRMED = "api_confirmed"
    USER_SELECTED = "user_selected"
    SCREEN_UNCONFIRMED = "screen_unconfirmed"


class ModelRole(str, enum.Enum):
    PLANNER_LLM = "planner_llm"
    CONTEXT_VLM = "context_vlm"
    DETECTOR = "detector"
    SEGMENTER = "segmenter"
    VERIFIER_VLM = "verifier_vlm"
    EMBEDDER = "embedder"
    SPEECH_ASR = "speech_asr"
    SPEECH_TTS = "speech_tts"


class ToolCategory(str, enum.Enum):
    READ = "read"
    COMPUTE = "compute"
    APPROVE = "approve"
    WRITE = "write"
    UNDO = "undo"


class ToolSpec(BaseModel):
    model_config = ConfigDict(frozen=True)
    name: str
    category: ToolCategory
    description: str
    requires_approval: bool = False


CLOSED_TOOL_REGISTRY: dict[str, ToolSpec] = {
    t.name: t
    for t in (
        ToolSpec(name="get_active_context", category=ToolCategory.READ, description="Read active task/job/frame context."),
        ToolSpec(name="list_authorized_jobs", category=ToolCategory.READ, description="List jobs permitted for this user/org."),
        ToolSpec(name="get_frame", category=ToolCategory.READ, description="Retrieve a single authorized frame."),
        ToolSpec(name="capture_selection", category=ToolCategory.READ, description="Record a calibrated object selection box."),
        ToolSpec(name="resolve_command", category=ToolCategory.COMPUTE, description="Normalize confirmed text/voice command."),
        ToolSpec(name="plan_inspection", category=ToolCategory.COMPUTE, description="Generate a structured inspection plan."),
        ToolSpec(name="run_detector", category=ToolCategory.COMPUTE, description="Propose candidate boxes for a frame/chunk."),
        ToolSpec(name="run_segmenter", category=ToolCategory.COMPUTE, description="Propose masks for a frame/chunk."),
        ToolSpec(name="verify_proposal", category=ToolCategory.COMPUTE, description="Verify candidate quality and class."),
        ToolSpec(name="track_sequence", category=ToolCategory.COMPUTE, description="Associate detections across frames/chunks."),
        ToolSpec(name="inspect_concept_track.v1", category=ToolCategory.COMPUTE, description="Segment and track an approved concept without VLM."),
        ToolSpec(name="track_selected_object.v1", category=ToolCategory.COMPUTE, description="Track a user-selected object across frames."),
        ToolSpec(name="mask_to_bbox", category=ToolCategory.COMPUTE, description="Compute tight xyxy box from a binary mask."),
        ToolSpec(name="mask_to_polygon", category=ToolCategory.COMPUTE, description="Extract fidelity-checked polygon if mask is single and hole-free."),
        ToolSpec(name="encode_mask", category=ToolCategory.COMPUTE, description="Encode a binary mask as lossless row-major RLE."),
        ToolSpec(name="get_project_guidelines", category=ToolCategory.READ, description="Load approved project guidelines."),
        ToolSpec(name="preview_chunk", category=ToolCategory.READ, description="Return chunk summary and geometry for review."),
        ToolSpec(name="approve_chunk", category=ToolCategory.APPROVE, description="Explicitly approve a chunk for write.", requires_approval=True),
        ToolSpec(name="reject_chunk", category=ToolCategory.APPROVE, description="Reject a chunk; writes nothing."),
        ToolSpec(name="cancel_run", category=ToolCategory.COMPUTE, description="Request cancellation at safe boundary."),
        ToolSpec(name="get_run_status", category=ToolCategory.READ, description="Inspect durable run status and receipts."),
        ToolSpec(name="write_approved_chunk", category=ToolCategory.WRITE, description="Write approved drafts to CVAT.", requires_approval=True),
        ToolSpec(name="readback_write", category=ToolCategory.READ, description="Verify stored CVAT annotations match approved payload."),
        ToolSpec(name="undo_verified_run", category=ToolCategory.UNDO, description="Safely delete unchanged agent-created annotations.", requires_approval=True),
    )
}


def validate_tool_name(name: str) -> ToolSpec:
    spec = CLOSED_TOOL_REGISTRY.get(name)
    if spec is None:
        raise ValueError(f"Tool {name!r} is not in the closed tool registry")
    return spec


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SelectionBox(StrictModel):
    x1: int = Field(ge=0)
    y1: int = Field(ge=0)
    x2: int = Field(ge=1)
    y2: int = Field(ge=1)
    frame: int = Field(ge=0)
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> SelectionBox:
        if self.x1 >= self.x2 or self.y1 >= self.y2:
            raise ValueError("Selection box must be non-empty (x1 < x2 and y1 < y2)")
        if self.x2 > self.image_width or self.y2 > self.image_height:
            raise ValueError("Selection box exceeds authoritative image dimensions")
        return self

    def as_list(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]


class ActiveContext(StrictModel):
    organization_id: str = Field(min_length=1, max_length=64)
    project_id: str = Field(min_length=1, max_length=64)
    cvat_host: str = Field(min_length=1, max_length=256)
    task_id: int = Field(gt=0)
    job_id: int = Field(gt=0)
    frame: int = Field(ge=0)
    frame_width: Optional[int] = Field(default=None, gt=0)
    frame_height: Optional[int] = Field(default=None, gt=0)
    source: ContextSource = ContextSource.USER_SELECTED
    source_digest: Optional[str] = None


class PlanStep(StrictModel):
    tool: str
    describe: str = Field(min_length=1, max_length=240)
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tool")
    @classmethod
    def _known_tool(cls, v: str) -> str:
        validate_tool_name(v)
        return v


class InterpretedPlan(StrictModel):
    action: Literal["track_selected_part", "annotate_range"] = "track_selected_part"
    task_id: int = Field(gt=0)
    job_id: int = Field(gt=0)
    frame_start: int = Field(ge=0)
    frame_end: int = Field(ge=0)
    scope_kind: Literal["current_context", "frame_range", "entire_job", "unspecified"] = "unspecified"
    classes: list[str] = Field(default_factory=list)
    summary: str = Field(min_length=1, max_length=500)
    steps: list[PlanStep] = Field(min_length=1, max_length=12)
    write_mode: Literal["draft_after_approval"] = "draft_after_approval"
    model_id: str = "deterministic-fallback"
    model_version: str = "v1"
    provenance: Literal["real_remote", "provisional_fallback", "deterministic_rules", "local_model"] = "deterministic_rules"

    @model_validator(mode="after")
    def _range_ok(self) -> InterpretedPlan:
        if self.frame_end < self.frame_start:
            raise ValueError("frame_end must be >= frame_start")
        return self


class RunCreateRequest(StrictModel):
    project_id: str = Field(min_length=1, max_length=64)
    task_id: int = Field(gt=0)
    job_id: int = Field(gt=0)
    frame_start: int = Field(ge=0)
    frame_end: int = Field(ge=0)
    command_text: str = Field(min_length=1, max_length=500)
    input_source: Literal["typed", "voice_confirmed"] = "typed"
    voice_language_code: Optional[str] = Field(default=None, min_length=2, max_length=16, pattern=r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")
    voice_language_probability: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    selection: Optional[SelectionBox] = None
    classes: list[str] = Field(default_factory=list)
    chunk_frames: int = Field(default=300, ge=1, le=1000)
    execution_mode: ExecutionMode = ExecutionMode.MODE_B_LLM_ASSISTED
    commercial_target: bool = False
    idempotency_key: str = Field(min_length=8, max_length=128)
    context_source: ContextSource = ContextSource.USER_SELECTED

    @model_validator(mode="after")
    def _validate_range(self) -> RunCreateRequest:
        if self.frame_end < self.frame_start:
            raise ValueError("frame_end must be >= frame_start")
        if self.input_source == "typed" and (
            self.voice_language_code is not None or self.voice_language_probability is not None
        ):
            raise ValueError("Voice metadata is only valid for voice-originated requests")
        return self


class TranscriptConfirmRequest(StrictModel):
    transcript: str = Field(min_length=1, max_length=500)
    confirmed: Literal[True]


class ChunkApprovalRequest(StrictModel):
    payload_digest: str = Field(min_length=16, max_length=128)
    base_revision: str = Field(min_length=8, max_length=128)
    nonce: str = Field(min_length=8, max_length=128)
    ttl_seconds: int = Field(default=300, ge=1, le=300)
    confirmation_method: Literal["click", "verbal_only", "dual_factor_verbal"] = "click"
    on_screen_reviewed: bool = True
    expires_at: Optional[str] = None
    verbal_phrase: str = Field(default="", max_length=240)


class ChunkRejectRequest(StrictModel):
    reason: str = Field(default="rejected_by_reviewer", max_length=240)


class ProposalItem(StrictModel):
    frame: int = Field(ge=0)
    label: str
    box: list[int]
    score: float = Field(ge=0.0, le=1.0)
    decision: Literal["accept", "review", "reject"]
    track_id: Optional[str] = None
    source: str = "model"
    model_id: str = "unknown"
    model_version: str = "unknown"
    provenance: Literal["real_remote", "provisional_fallback", "deterministic_rules", "local_model"] = "deterministic_rules"
    reasons: list[str] = Field(default_factory=list)


class WriteReceipt(StrictModel):
    mutation_id: str
    run_id: str
    chunk_index: int
    intent_digest: str
    before_revision: str
    state: Literal["intent_recorded", "written", "verified", "conflict", "reconciliation_required"]
    server_annotation_ids: list[int] = Field(default_factory=list)
    written_count: int = 0
    detail: str = ""


class ReadbackResult(StrictModel):
    mutation_id: str
    matched: bool
    expected_count: int
    actual_count: int
    mismatches: list[str] = Field(default_factory=list)
    after_revision: str = ""


class UndoReceipt(StrictModel):
    run_id: str
    deleted_ids: list[int] = Field(default_factory=list)
    preserved_human_edited_ids: list[int] = Field(default_factory=list)
    missing_ids: list[int] = Field(default_factory=list)
    verified: bool = False
    state: Literal["verified", "partial_preserved", "conflict"] = "verified"
    detail: str = ""


class EventEnvelope(BaseModel):
    organization_id: str
    run_id: str
    sequence: int
    event_type: str
    state: RunState
    payload: dict[str, Any] = Field(default_factory=dict)
    payload_digest: str
    trace_id: str
    timestamp: str


class EnvironmentPerceptionRequest(StrictModel):
    origin: str = Field(default="", max_length=256)
    task_id: Optional[int] = Field(default=None, gt=0)
    job_id: Optional[int] = Field(default=None, gt=0)
    frame: int = Field(default=0, ge=0)
    window_title: str = Field(default="", max_length=300)
    url: str = Field(default="", max_length=500)


class EnvironmentPerceptionResponse(BaseModel):
    authorized: bool
    project_id: Optional[str] = None
    task_id: Optional[int] = None
    job_id: Optional[int] = None
    display_name: str = ""
    task_kind: str = "2d"
    modality: str = "unknown"
    license_tier: str = "research_verify"
    write_mode: Literal["readonly_sample", "writable_canary", "unauthorized"] = "readonly_sample"
    frame: int = 0
    frame_count: int = 0
    frame_width: int = 0
    frame_height: int = 0
    bit_depth: int = 8
    needs_agc: bool = False
    labels: list[str] = Field(default_factory=list)
    existing_annotations: int = 0
    missing_harness_attributes: Any = Field(default_factory=dict)
    online_models: dict[str, str] = Field(default_factory=dict)
    summary: str = ""
    provenance: str = "deterministic_rules"
