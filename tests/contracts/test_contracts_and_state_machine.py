"""Contract tests for the deterministic state machine, closed tool registry, and schemas."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from cvat_harness.server.contracts import (
    CLOSED_TOOL_REGISTRY,
    InterpretedPlan,
    PlanStep,
    RunState,
    SelectionBox,
    canonical_digest,
    validate_tool_name,
    validate_transition,
)


def test_state_machine_allows_valid_and_rejects_illegal_transitions():
    validate_transition(RunState.IDLE, RunState.CONTEXT_VALIDATION)
    validate_transition(RunState.TRANSCRIPT_REVIEW, RunState.PLAN_GENERATION)
    validate_transition(RunState.RUNNING, RunState.CHUNK_REVIEW)
    validate_transition(RunState.CHUNK_REVIEW, RunState.WRITE_INTENT)
    validate_transition(RunState.WRITE_INTENT, RunState.CVAT_WRITE)
    validate_transition(RunState.CVAT_WRITE, RunState.SERVER_READBACK)
    validate_transition(RunState.SERVER_READBACK, RunState.VERIFIED)
    validate_transition(RunState.CVAT_WRITE, RunState.RECONCILIATION_REQUIRED)

    # Illegal jumps must raise.
    with pytest.raises(ValueError, match="Illegal"):
        validate_transition(RunState.IDLE, RunState.CVAT_WRITE)
    with pytest.raises(ValueError, match="Illegal"):
        validate_transition(RunState.TRANSCRIPT_REVIEW, RunState.QUEUED)
    with pytest.raises(ValueError, match="Illegal"):
        validate_transition(RunState.COMPLETED, RunState.RUNNING)


def test_closed_tool_registry_blocks_unknown_tools():
    assert len(CLOSED_TOOL_REGISTRY) == 24
    for required in ("encode_mask", "mask_to_bbox", "mask_to_polygon", "inspect_concept_track.v1", "track_selected_object.v1"):
        assert required in CLOSED_TOOL_REGISTRY
    assert validate_tool_name("write_approved_chunk").requires_approval is True
    assert validate_tool_name("undo_verified_run").requires_approval is True
    with pytest.raises(ValueError, match="closed tool registry"):
        validate_tool_name("delete_entire_task")


def test_plan_and_selection_validation():
    sel = SelectionBox(x1=10, y1=20, x2=100, y2=80, frame=0, image_width=640, image_height=480)
    assert sel.as_list() == [10, 20, 100, 80]

    with pytest.raises(ValidationError):
        SelectionBox(x1=50, y1=20, x2=50, y2=80, frame=0, image_width=640, image_height=480)
    with pytest.raises(ValidationError):
        SelectionBox(x1=0, y1=0, x2=700, y2=100, frame=0, image_width=640, image_height=480)

    plan = InterpretedPlan(
        action="track_selected_part",
        task_id=1,
        job_id=2,
        frame_start=0,
        frame_end=15,
        summary="Track selected part",
        steps=[PlanStep(tool="run_detector", describe="Propose boxes")],
    )
    assert plan.write_mode == "draft_after_approval"

    with pytest.raises(ValidationError):
        InterpretedPlan(
            action="track_selected_part",
            task_id=1,
            job_id=2,
            frame_start=0,
            frame_end=15,
            summary="Bad tool",
            steps=[PlanStep(tool="invented_shell_exec", describe="Nope")],
        )


def test_canonical_digest_is_order_independent():
    assert canonical_digest({"a": 1, "b": 2}) == canonical_digest({"b": 2, "a": 1})
