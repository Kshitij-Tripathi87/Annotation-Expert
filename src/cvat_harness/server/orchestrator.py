"""Deterministic orchestrator owning the run state machine, planning, and approval gates."""
from __future__ import annotations

import re
import uuid
from typing import Any

from sqlalchemy import select

from ..datasets.validators import assert_license_allowed
from .auth import Principal
from .contracts import (
    ChunkApprovalRequest,
    InterpretedPlan,
    ModelRole,
    PlanStep,
    Role,
    RunCreateRequest,
    RunState,
    UndoReceipt,
    WriteReceipt,
    canonical_digest,
    validate_transition,
)
from .db import (
    AuditRecord,
    CvatJobRecord,
    HostedRun,
    ProjectPolicy,
    ProposalRecord,
    RunChunk,
    SaaSDatabase,
)
from .events import EventLog
from .model_gateway import ModelGateway, ModelGatewayError
from .queue import WorkQueue
from .tenancy import enforce_project_scope, enforce_role
from .writeback import WritebackService

INFERENCE_QUEUE = "inference"


class Orchestrator:
    """Single deterministic state machine for hosted SaaS runs."""

    def __init__(
        self,
        db: SaaSDatabase,
        queue: WorkQueue,
        events: EventLog,
        writeback: WritebackService,
        model_gateway: ModelGateway | None = None,
    ):
        self.db = db
        self.queue = queue
        self.events = events
        self.writeback = writeback
        self.model_gateway = model_gateway

    def _policy_check(self, organization_id: str, project_id: str, frame_count: int) -> None:
        with self.db.Session() as s:
            policy = s.scalar(
                select(ProjectPolicy).where(
                    ProjectPolicy.organization_id == organization_id,
                    ProjectPolicy.project_id == project_id,
                )
            )
        if policy is not None and frame_count > policy.max_frames_per_run:
            raise ValueError(
                f"Requested range ({frame_count} frames) exceeds project policy limit ({policy.max_frames_per_run})"
            )

    def build_plan(
        self,
        *,
        organization_id: str,
        req: RunCreateRequest,
        trace_id: str,
    ) -> InterpretedPlan:
        """Interpret a confirmed instruction against one authorized CVAT job."""
        job_bounds = None
        with self.db.Session() as s:
            job = s.scalar(
                select(CvatJobRecord).where(
                    CvatJobRecord.organization_id == organization_id,
                    CvatJobRecord.project_id == req.project_id,
                    CvatJobRecord.task_id == req.task_id,
                    CvatJobRecord.job_id == req.job_id,
                    CvatJobRecord.enabled.is_(True),
                )
            )
            if job is not None:
                job_bounds = (int(job.frame_start), int(job.frame_end))
        action = "track_selected_part" if req.selection is not None else "annotate_range"
        if self.model_gateway is not None:
            try:
                res = self.model_gateway.chat_json(
                    ModelRole.PLANNER_LLM,
                    organization_id,
                    [
                        {
                            "role": "system",
                            "content": (
                                "Return one JSON object with keys action, summary, scope_kind, frame_start, and frame_end. "
                                "action must be track_selected_part or annotate_range. summary must be one short sentence "
                                "in the same language or natural code-mixed style as the confirmed user command. "
                                "scope_kind must be current_context, frame_range, entire_job, or ambiguous. "
                                "For frame_range, return both integer frame_start and frame_end. For entire_job, return "
                                "the exact authorized job bounds supplied below. For current_context or ambiguous, "
                                "return null for both frame bounds. If the task, target, or scope is ambiguous, use "
                                "scope_kind ambiguous; do not guess. "
                                "The command may be in any language or code-mixed (Hindi-English, Kannada-English, "
                                "Tamil-English, and others). Understand intent directly without requiring English "
                                "translation. Preserve CVAT terminology, project label names, IDs, frame numbers, "
                                "directions, negations, and uncertainty. Never invent tools, task IDs, frame bounds, "
                                "classes, permissions, or an action the system cannot perform."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Command: {req.command_text}\n"
                                f"Current selected range: {req.frame_start}..{req.frame_end}\n"
                                f"Authorized job range: {job_bounds if job_bounds is not None else 'not available; do not expand current range'}\n"
                                f"Classes already supplied by caller: {req.classes}\n"
                                f"Has selection: {req.selection is not None}"
                            ),
                        },
                    ],
                    trace_id=trace_id,
                )
                required_fields = {"action", "summary", "scope_kind", "frame_start", "frame_end"}
                if not required_fields.issubset(res.data):
                    raise ValueError("Planner response omitted required intent fields")
                chosen_action = res.data["action"]
                if chosen_action not in ("track_selected_part", "annotate_range"):
                    raise ValueError("Planner returned a disallowed action; no run was queued")
                scope_kind = res.data["scope_kind"]
                if chosen_action == "track_selected_part" and req.selection is None:
                    raise ValueError(
                        "Tracking requires an explicit selected region. Select the target or clarify the request before running."
                    )
                all_scope_hint = re.search(
                    r"(?:"
                    r"\b(?:all|every|whole|entire|full|sab|sabhi|poora|poori|poore)\b"
                    r".{0,40}\b(?:frames?|frame|video|task|sequence|job)\b"
                    r"|(?:पूरा|पूरी|पूरे|सभी|सारा|सारी|सारे|सब|முழு|முழுவதும்|எல்லா|அனைத்து|ಪೂರ್ಣ|ಎಲ್ಲಾ|ಸಂಪೂರ್ಣ)"
                    r".{0,40}(?:frame|frames|video|task|sequence|job|फ्रेम|வீடியோ|ಫ್ರೇಮ್)"
                    r")",
                    req.command_text,
                    re.IGNORECASE,
                )
                if all_scope_hint and scope_kind != "entire_job":
                    raise ValueError("The command requests the entire job but the planner did not resolve that scope")
                if scope_kind == "ambiguous":
                    raise ValueError("The voice command is ambiguous; clarify the task or frame scope before running")
                if scope_kind not in ("current_context", "frame_range", "entire_job"):
                    raise ValueError("Planner returned an unsupported scope kind")
                raw_start = res.data.get("frame_start")
                raw_end = res.data.get("frame_end")
                if scope_kind == "frame_range":
                    if raw_start is None or raw_end is None:
                        raise ValueError("Planner did not resolve the explicit frame range")
                    if (
                        not isinstance(raw_start, int) or isinstance(raw_start, bool)
                        or not isinstance(raw_end, int) or isinstance(raw_end, bool)
                    ):
                        raise ValueError("Planner returned non-integer frame bounds")
                    chosen_start, chosen_end = raw_start, raw_end
                elif scope_kind == "entire_job":
                    if job_bounds is None:
                        raise ValueError("Cannot use entire_job scope without authorized CVAT job bounds")
                    if raw_start != job_bounds[0] or raw_end != job_bounds[1]:
                        raise ValueError("Planner's entire_job range does not match authorized CVAT job bounds")
                    chosen_start, chosen_end = job_bounds
                else:
                    if raw_start is not None or raw_end is not None:
                        raise ValueError("current_context scope must not override frame bounds")
                    chosen_start, chosen_end = req.frame_start, req.frame_end
                if chosen_start < 0 or chosen_end < chosen_start:
                    raise ValueError("Planner returned an invalid frame range")
                if job_bounds is not None and (
                    chosen_start < job_bounds[0] or chosen_end > job_bounds[1]
                ):
                    raise ValueError(
                        f"Requested frames {chosen_start}–{chosen_end} are outside authorized job range "
                        f"{job_bounds[0]}–{job_bounds[1]}"
                    )
                if job_bounds is None and (
                    chosen_start < req.frame_start or chosen_end > req.frame_end
                ):
                    raise ValueError(
                        "Cannot expand the selected range because authorized CVAT job bounds are unavailable"
                    )
                raw_summary = res.data["summary"]
                if not isinstance(raw_summary, str) or not raw_summary.strip():
                    raise ValueError("Planner returned an empty or invalid summary")
                range_hint = re.search(
                    r"(?:frames?|फ्रेम)\D{0,24}(\d+)\D{1,24}(\d+)",
                    req.command_text,
                    re.IGNORECASE,
                )
                if range_hint and scope_kind != "frame_range":
                    raise ValueError("Planner did not resolve the explicit frame range in the command")
                if scope_kind == "entire_job" and job_bounds is None:
                    raise ValueError("Cannot resolve all frames without authorized CVAT job bounds")
                summary = raw_summary.strip()[:500]
                planned_req = req.model_copy(update={"frame_start": chosen_start, "frame_end": chosen_end})
                return InterpretedPlan(
                    action=chosen_action,
                    task_id=req.task_id,
                    job_id=req.job_id,
                    frame_start=chosen_start,
                    frame_end=chosen_end,
                    scope_kind=scope_kind,
                    classes=req.classes,
                    summary=summary,
                    steps=self._default_steps(chosen_action, planned_req),
                    model_id=res.model_id,
                    model_version=res.model_version,
                    provenance=res.provenance,
                )
            except ModelGatewayError:
                pass  # Fall back honestly to deterministic rules, never claiming remote inference.

        # Deterministic fallback is deliberately limited to clear English commands.
        # Do not pretend that keyword matching understands a mixed-language instruction.
        command = req.command_text.casefold()
        if re.search(r"\b(segment|segmentation|mask|polygon|contour)\b", command):
            raise ValueError(
                "This run path does not yet execute segmentation or mask writeback; no run was queued."
            )
        if any(ord(char) > 127 for char in command) or re.search(
            r"\b(karo|karna|kar|sab|sabhi|poore|wala|wali|ko|se|tak|mein)\b",
            command,
        ):
            raise ValueError(
                "No approved multilingual planner is configured. This voice instruction was not queued; "
                "configure PVH_PLANNER_* or use a supported English command."
            )
        if not re.search(
            r"\b(annotat\w*|label\w*|detect\w*|find|mark\w*|segment\w*|track\w*|outline\w*|follow)\b",
            command,
        ):
            raise ValueError(
                "The instruction could not be interpreted safely by deterministic rules; no run was queued."
            )
        chosen_start, chosen_end = req.frame_start, req.frame_end
        scope_kind = "current_context"
        explicit_range = re.search(
            r"\bframes?\s*(\d+)\s*(?:to|through|until|-)\s*(\d+)\b",
            command,
        )
        if explicit_range:
            scope_kind = "frame_range"
            chosen_start, chosen_end = int(explicit_range.group(1)), int(explicit_range.group(2))
        elif re.search(r"\b(all|every|whole|entire)\b.*\b(frames?|video|task|sequence)\b", command):
            if job_bounds is None:
                raise ValueError("Cannot expand to all frames because the authorized CVAT job range is unavailable")
            scope_kind = "entire_job"
            chosen_start, chosen_end = job_bounds
        if job_bounds is not None and (chosen_start < job_bounds[0] or chosen_end > job_bounds[1]):
            raise ValueError("Requested frame range is outside the authorized CVAT job")
        if job_bounds is None and (
            chosen_start < req.frame_start or chosen_end > req.frame_end
        ):
            raise ValueError(
                "Cannot expand the selected range because authorized CVAT job bounds are unavailable"
            )
        if chosen_end < chosen_start:
            raise ValueError("Requested frame range is invalid")
        fallback_req = req.model_copy(update={"frame_start": chosen_start, "frame_end": chosen_end})
        return InterpretedPlan(
            action=action,
            task_id=req.task_id,
            job_id=req.job_id,
            frame_start=chosen_start,
            frame_end=chosen_end,
            scope_kind=scope_kind,
            classes=req.classes,
            summary=f"Run {action} on task {req.task_id}, job {req.job_id}, frames {chosen_start}–{chosen_end} (drafts require chunk approval).",
            steps=self._default_steps(action, fallback_req),
            model_id="deterministic-rules",
            model_version="v1",
            provenance="deterministic_rules",
        )

    @staticmethod
    def _default_steps(action: str, req: RunCreateRequest) -> list[PlanStep]:
        return [
            PlanStep(tool="get_frame", describe=f"Stream frames {req.frame_start}–{req.frame_end}"),
            PlanStep(tool="run_detector", describe="Generate candidate proposals"),
            PlanStep(tool="verify_proposal", describe="Verify candidate quality and class"),
            PlanStep(tool="track_sequence", describe=f"Track identities across {action}"),
            PlanStep(tool="preview_chunk", describe="Pause each chunk for explicit human approval"),
            PlanStep(tool="write_approved_chunk", describe="Write approved drafts only"),
            PlanStep(tool="readback_write", describe="Verify stored CVAT annotations by readback"),
        ]

    def create_and_enqueue_run(
        self,
        principal: Principal,
        req: RunCreateRequest,
        *,
        auto_confirm: bool = True,
    ) -> dict[str, Any]:
        enforce_project_scope(principal, principal.organization_id, req.project_id)
        enforce_role(principal, Role.ANNOTATOR)
        # Idempotency check before creating a second run.
        with self.db.Session() as s:
            if req.commercial_target:
                target_job = s.scalar(
                    select(CvatJobRecord).where(
                        CvatJobRecord.organization_id == principal.organization_id,
                        CvatJobRecord.project_id == req.project_id,
                        CvatJobRecord.task_id == req.task_id,
                        CvatJobRecord.job_id == req.job_id,
                    )
                )
                tier = target_job.license_tier if target_job is not None else "unknown"
                assert_license_allowed(tier, commercial_target=True)
            existing = s.scalar(
                select(HostedRun).where(
                    HostedRun.organization_id == principal.organization_id,
                    HostedRun.idempotency_key == req.idempotency_key,
                )
            )
            if existing is not None:
                return self.get_run(principal, existing.id)

        trace_id = uuid.uuid4().hex
        needs_transcript_review = req.input_source == "voice_confirmed"
        if needs_transcript_review:
            # Do not send unconfirmed ASR output to the planner. Planning starts only after correction.
            action = "track_selected_part" if req.selection is not None else "annotate_range"
            plan = InterpretedPlan(
                action=action,
                task_id=req.task_id,
                job_id=req.job_id,
                frame_start=req.frame_start,
                frame_end=req.frame_end,
                classes=req.classes,
                summary="Waiting for the user to confirm the recognized voice command.",
                steps=self._default_steps(action, req),
                model_id="awaiting-transcript-confirmation",
                model_version="v1",
                provenance="deterministic_rules",
            )
        else:
            plan = self.build_plan(organization_id=principal.organization_id, req=req, trace_id=trace_id)
        if not needs_transcript_review:
            frame_count = plan.frame_end - plan.frame_start + 1
            self._policy_check(principal.organization_id, req.project_id, frame_count)
        initial_state = (
            RunState.QUEUED
            if (auto_confirm and not needs_transcript_review)
            else (RunState.TRANSCRIPT_REVIEW if needs_transcript_review else RunState.USER_CONFIRMATION)
        )
        source_digest = canonical_digest(
            {
                "org": principal.organization_id,
                "project": req.project_id,
                "task": req.task_id,
                "job": req.job_id,
                "frames": [plan.frame_start, plan.frame_end],
                "selection": req.selection.model_dump() if req.selection else None,
            }
        )

        with self.db.Session.begin() as s:
            run = HostedRun(
                organization_id=principal.organization_id,
                project_id=req.project_id,
                owner_user_id=principal.user_id,
                task_id=req.task_id,
                job_id=req.job_id,
                frame_start=plan.frame_start,
                frame_end=plan.frame_end,
                chunk_frames=req.chunk_frames,
                command_text=req.command_text,
                input_source=req.input_source,
                transcript_confirmed=(not needs_transcript_review),
                selection_json=req.selection.model_dump() if req.selection else None,
                plan_json=plan.model_dump(),
                classes_json=plan.classes,
                context_source=req.context_source.value,
                source_digest=source_digest,
                status=initial_state.value,
                idempotency_key=req.idempotency_key,
                trace_id=trace_id,
            )
            s.add(run)
            s.flush()
            run_id = run.id
            s.add(
                AuditRecord(
                    organization_id=principal.organization_id,
                    actor=principal.user_id,
                    action="create_run",
                    target=f"run:{run_id}",
                    result=initial_state.value,
                    trace_id=trace_id,
                    detail_json={
                        "task_id": req.task_id,
                        "job_id": req.job_id,
                        "plan_provenance": plan.provenance,
                        "voice_language_code": req.voice_language_code,
                        "voice_language_probability": req.voice_language_probability,
                    },
                )
            )

        self.events.append(
            organization_id=principal.organization_id,
            run_id=run_id,
            event_type="run_created",
            state=initial_state,
            trace_id=trace_id,
            payload={
                "plan": plan.model_dump(),
                "source_digest": source_digest,
                "input_source": req.input_source,
                "voice_language_code": req.voice_language_code,
                "voice_language_probability": req.voice_language_probability,
            },
        )
        if initial_state == RunState.QUEUED:
            self.queue.enqueue(
                INFERENCE_QUEUE,
                f"run:{run_id}",
                {
                    "organization_id": principal.organization_id,
                    "project_id": req.project_id,
                    "task_id": req.task_id,
                    "job_id": req.job_id,
                    "run_id": run_id,
                    "trace_id": trace_id,
                },
            )
        return self.get_run(principal, run_id)

    def confirm_transcript(self, principal: Principal, run_id: str, corrected_text: str) -> dict[str, Any]:
        # Persist the user's correction and snapshot the run inputs while it is still gated.
        with self.db.Session.begin() as s:
            run = s.get(HostedRun, run_id)
            if run is None:
                raise LookupError("Run not found")
            enforce_project_scope(principal, run.organization_id, run.project_id)
            enforce_role(principal, Role.ANNOTATOR)
            if RunState(run.status) != RunState.TRANSCRIPT_REVIEW:
                raise ValueError(f"Run is in state {run.status}, not TRANSCRIPT_REVIEW")
            run.command_text = corrected_text.strip()
            run.transcript_confirmed = True
            trace_id = run.trace_id
            org_id = run.organization_id
            req = RunCreateRequest(
                project_id=run.project_id,
                task_id=run.task_id,
                job_id=run.job_id,
                frame_start=run.frame_start,
                frame_end=run.frame_end,
                command_text=run.command_text,
                input_source="voice_confirmed",
                selection=run.selection_json,
                classes=run.classes_json or [],
                chunk_frames=run.chunk_frames,
                idempotency_key=run.idempotency_key,
                context_source=run.context_source,
            )

        # The planner sees only the human-confirmed transcript. No execution is queued here.
        plan = self.build_plan(organization_id=org_id, req=req, trace_id=trace_id)
        frame_count = plan.frame_end - plan.frame_start + 1
        self._policy_check(org_id, req.project_id, frame_count)
        new_source_digest = canonical_digest(
            {
                "org": org_id,
                "project": req.project_id,
                "task": req.task_id,
                "job": req.job_id,
                "frames": [plan.frame_start, plan.frame_end],
                "selection": req.selection.model_dump() if req.selection else None,
            }
        )
        with self.db.Session.begin() as s:
            run = s.get(HostedRun, run_id)
            if run is None:
                raise LookupError("Run not found")
            if RunState(run.status) != RunState.TRANSCRIPT_REVIEW:
                raise ValueError(f"Run changed state during transcript planning: {run.status}")
            run.plan_json = plan.model_dump()
            run.frame_start = plan.frame_start
            run.frame_end = plan.frame_end
            run.classes_json = plan.classes
            run.source_digest = new_source_digest
            validate_transition(RunState.TRANSCRIPT_REVIEW, RunState.PLAN_GENERATION)
            validate_transition(RunState.PLAN_GENERATION, RunState.PLAN_VALIDATION)
            validate_transition(RunState.PLAN_VALIDATION, RunState.USER_CONFIRMATION)
            run.status = RunState.USER_CONFIRMATION.value
        self.events.append(
            organization_id=org_id,
            run_id=run_id,
            event_type="transcript_confirmed",
            state=RunState.USER_CONFIRMATION,
            trace_id=trace_id,
            payload={"transcript": corrected_text.strip(), "plan": plan.model_dump()},
        )
        return self.get_run(principal, run_id)

    def confirm_plan(self, principal: Principal, run_id: str) -> dict[str, Any]:
        with self.db.Session.begin() as s:
            run = s.get(HostedRun, run_id)
            if run is None:
                raise LookupError("Run not found")
            enforce_project_scope(principal, run.organization_id, run.project_id)
            enforce_role(principal, Role.ANNOTATOR)
            validate_transition(RunState(run.status), RunState.QUEUED)
            run.status = RunState.QUEUED.value
            trace_id = run.trace_id
            org_id = run.organization_id
        self.queue.enqueue(
            INFERENCE_QUEUE,
            f"run:{run_id}",
            {"organization_id": org_id, "run_id": run_id, "trace_id": trace_id},
        )
        self.events.append(
            organization_id=org_id,
            run_id=run_id,
            event_type="plan_confirmed",
            state=RunState.QUEUED,
            trace_id=trace_id,
        )
        return self.get_run(principal, run_id)

    def cancel_run(self, principal: Principal, run_id: str) -> dict[str, Any]:
        with self.db.Session.begin() as s:
            run = s.get(HostedRun, run_id)
            if run is None:
                raise LookupError("Run not found")
            enforce_project_scope(principal, run.organization_id, run.project_id)
            enforce_role(principal, Role.ANNOTATOR)
            run.cancel_requested = True
            if run.status in (RunState.QUEUED.value, RunState.USER_CONFIRMATION.value, RunState.TRANSCRIPT_REVIEW.value, RunState.CHUNK_REVIEW.value):
                run.status = RunState.CANCELLED.value
            trace_id = run.trace_id
            org_id = run.organization_id
            cur = RunState(run.status)
        self.events.append(
            organization_id=org_id,
            run_id=run_id,
            event_type="cancel_requested",
            state=cur,
            trace_id=trace_id,
        )
        return self.get_run(principal, run_id)

    def issue_approval_challenge(
        self,
        principal: Principal,
        run_id: str,
        chunk_index: int,
        *,
        ttl_seconds: int = 300,
    ) -> dict[str, Any]:
        with self.db.Session() as s:
            run = s.get(HostedRun, run_id)
            if run is None:
                raise LookupError("Run not found")
            enforce_project_scope(principal, run.organization_id, run.project_id)
            enforce_role(principal, Role.ANNOTATOR)
            org_id, proj_id = run.organization_id, run.project_id
        return self.writeback.issue_approval_challenge(
            organization_id=org_id,
            project_id=proj_id,
            user_id=principal.user_id,
            run_id=run_id,
            chunk_index=chunk_index,
            ttl_seconds=ttl_seconds,
        )

    def approve_chunk(
        self,
        principal: Principal,
        run_id: str,
        chunk_index: int,
        approval: ChunkApprovalRequest,
    ) -> dict[str, Any]:
        with self.db.Session() as s:
            run = s.get(HostedRun, run_id)
            if run is None:
                raise LookupError("Run not found")
            enforce_project_scope(principal, run.organization_id, run.project_id)
            enforce_role(principal, Role.ANNOTATOR)
            org_id, proj_id, trace_id = run.organization_id, run.project_id, run.trace_id

        receipt, readback = self.writeback.stage_and_write_chunk(
            organization_id=org_id,
            project_id=proj_id,
            user_id=principal.user_id,
            run_id=run_id,
            chunk_index=chunk_index,
            approval=approval,
            trace_id=trace_id,
        )
        self._update_run_after_chunk_decision(org_id, run_id, trace_id, receipt)
        return {
            "write_receipt": receipt.model_dump(),
            "readback": readback.model_dump() if readback else None,
            "run": self.get_run(principal, run_id),
        }

    def reject_chunk(self, principal: Principal, run_id: str, chunk_index: int, reason: str) -> dict[str, Any]:
        with self.db.Session.begin() as s:
            run = s.get(HostedRun, run_id)
            if run is None:
                raise LookupError("Run not found")
            enforce_project_scope(principal, run.organization_id, run.project_id)
            enforce_role(principal, Role.ANNOTATOR)
            chunk = s.scalar(
                select(RunChunk).where(RunChunk.run_id == run_id, RunChunk.chunk_index == chunk_index)
            )
            if chunk is None:
                raise LookupError("Chunk not found")
            chunk.status = "rejected"
            org_id, trace_id = run.organization_id, run.trace_id
            s.add(
                AuditRecord(
                    organization_id=org_id,
                    actor=principal.user_id,
                    action="reject_chunk",
                    target=f"run:{run_id}/chunk:{chunk_index}",
                    result="rejected_zero_writes",
                    trace_id=trace_id,
                    detail_json={"reason": reason},
                )
            )
        self._update_run_after_chunk_decision(org_id, run_id, trace_id, None)
        self.events.append(
            organization_id=org_id,
            run_id=run_id,
            event_type="chunk_rejected",
            state=RunState(self.get_run(principal, run_id)["status"]),
            trace_id=trace_id,
            payload={"chunk_index": chunk_index, "reason": reason, "written": 0},
        )
        return self.get_run(principal, run_id)

    def _update_run_after_chunk_decision(
        self, org_id: str, run_id: str, trace_id: str, receipt: WriteReceipt | None
    ) -> None:
        with self.db.Session.begin() as s:
            run = s.get(HostedRun, run_id)
            chunks = list(s.scalars(select(RunChunk).where(RunChunk.run_id == run_id)).all())
            states = {c.status for c in chunks}
            if receipt is not None and receipt.state == "reconciliation_required":
                run.status = RunState.RECONCILIATION_REQUIRED.value
            elif receipt is not None and receipt.state == "conflict":
                run.status = RunState.CONFLICT.value
            elif states and states <= {"verified", "rejected"}:
                run.status = RunState.COMPLETED.value if "verified" in states else RunState.PARTIAL.value
            else:
                run.status = RunState.CHUNK_REVIEW.value
            final = RunState(run.status)
        if receipt is not None:
            self.events.append(
                organization_id=org_id,
                run_id=run_id,
                event_type=f"write_{receipt.state}",
                state=final,
                trace_id=trace_id,
                payload=receipt.model_dump(),
            )

    def undo_run(self, principal: Principal, run_id: str) -> UndoReceipt:
        with self.db.Session() as s:
            run = s.get(HostedRun, run_id)
            if run is None:
                raise LookupError("Run not found")
            enforce_project_scope(principal, run.organization_id, run.project_id)
            enforce_role(principal, Role.ANNOTATOR)
            org_id, proj_id, trace_id = run.organization_id, run.project_id, run.trace_id
        receipt = self.writeback.undo_verified_run(
            organization_id=org_id,
            project_id=proj_id,
            user_id=principal.user_id,
            run_id=run_id,
            trace_id=trace_id,
        )
        self.events.append(
            organization_id=org_id,
            run_id=run_id,
            event_type="undo_completed",
            state=RunState(self.get_run(principal, run_id)["status"]),
            trace_id=trace_id,
            payload=receipt.model_dump(),
        )
        return receipt

    def get_run(self, principal: Principal, run_id: str) -> dict[str, Any]:
        with self.db.Session() as s:
            run = s.get(HostedRun, run_id)
            if run is None:
                raise LookupError("Run not found")
            enforce_project_scope(principal, run.organization_id, run.project_id)
            chunks = list(
                s.scalars(
                    select(RunChunk)
                    .where(RunChunk.run_id == run_id)
                    .order_by(RunChunk.chunk_index.asc())
                ).all()
            )
            chunk_list = []
            for c in chunks:
                props = list(
                    s.scalars(
                        select(ProposalRecord)
                        .where(ProposalRecord.chunk_id == c.id)
                        .order_by(ProposalRecord.frame.asc(), ProposalRecord.object_key.asc())
                    ).all()
                )
                chunk_list.append(
                    {
                        "chunk_index": c.chunk_index,
                        "frame_start": c.frame_start,
                        "frame_end": c.frame_end,
                        "status": c.status,
                        "payload_digest": c.payload_digest,
                        "base_revision": self.writeback.current_revision(run.task_id, c.frame_start, c.frame_end),
                        "summary": c.summary_json or {},
                        "proposals": [
                            {
                                "frame": p.frame,
                                "label": p.label,
                                "box": p.geometry_json,
                                "geometry_json": p.geometry_json,
                                "score": p.score,
                                "track_id": p.track_id,
                                "decision": p.review_state,
                                "model_id": p.model_id,
                                "model_version": p.model_version,
                                "provenance": p.provenance,
                                "reasons": p.reasons_json or [],
                            }
                            for p in props
                        ],
                    }
                )
            return {
                "run_id": run.id,
                "organization_id": run.organization_id,
                "project_id": run.project_id,
                "owner_user_id": run.owner_user_id,
                "task_id": run.task_id,
                "job_id": run.job_id,
                "frame_start": run.frame_start,
                "frame_end": run.frame_end,
                "chunk_frames": run.chunk_frames,
                "command_text": run.command_text,
                "input_source": run.input_source,
                "transcript_confirmed": run.transcript_confirmed,
                "context_source": run.context_source,
                "source_digest": run.source_digest,
                "status": run.status,
                "cancel_requested": run.cancel_requested,
                "trace_id": run.trace_id,
                "checkpoint_frame": run.checkpoint_frame,
                "plan": run.plan_json,
                "summary": run.summary_json or {},
                "error": run.error,
                "chunks": chunk_list,
                "base_revision": self.writeback.current_revision(run.task_id, run.frame_start, run.frame_end)
                if chunk_list
                else "",
            }
