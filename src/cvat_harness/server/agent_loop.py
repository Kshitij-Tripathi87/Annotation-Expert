"""Bounded multi-step agentic tool-calling loop.

Cycle:
    command -> context/selection check -> planner proposes tool call ->
    ToolDispatcher validates policy/role/schema & executes ->
    typed observation returned to planner -> repeat within step budget ->
    clarify / final review proposal (NEVER auto-approves or writes to CVAT).

Provider-neutral: swap ``RuleBasedPlannerBackend`` / ``GatewayPlannerBackend`` for
Amazon Bedrock / AgentCore later without rewriting the orchestration loop.
"""
from __future__ import annotations

from typing import Any, Literal, Optional, Protocol

from pydantic import BaseModel, ConfigDict, Field

from .auth import Principal
from .contracts import ModelRole
from .model_gateway import ModelGateway, ModelGatewayError
from .tool_dispatcher import SpecialistRole, ToolDispatcher, ToolExecutionContext, ToolObservation


class AgentDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["tool_call", "clarify", "final"]
    tool_name: Optional[str] = None
    specialist_role: Optional[SpecialistRole] = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    clarification_question: str = ""
    final_summary: str = ""
    provenance: str = "deterministic_rules"


class AgentTrace(BaseModel):
    goal: str
    status: Literal["completed", "clarification_required", "budget_exhausted", "failed"]
    steps_executed: int
    decisions: list[AgentDecision] = Field(default_factory=list)
    observations: list[ToolObservation] = Field(default_factory=list)
    clarification_question: str = ""
    final_summary: str = ""
    requires_human_approval: bool = True


class PlannerBackend(Protocol):
    def next_action(
        self,
        *,
        goal: str,
        ctx: ToolExecutionContext,
        observations: list[ToolObservation],
        available_tools: list[dict[str, Any]],
        step_index: int,
        max_steps: int,
    ) -> AgentDecision: ...


class RuleBasedPlannerBackend:
    """Deterministic multi-step fallback planner coordinating all 3 specialist roles.

    Used when no remote LLM endpoint is configured. Honestly reports ``deterministic_rules``.
    """

    def next_action(
        self,
        *,
        goal: str,
        ctx: ToolExecutionContext,
        observations: list[ToolObservation],
        available_tools: list[dict[str, Any]],
        step_index: int,
        max_steps: int,
    ) -> AgentDecision:
        seen = {o.tool_name: o for o in observations}

        # Step 1: validate active CVAT context via context/perception specialist.
        if "get_active_context" not in seen:
            return AgentDecision(
                kind="tool_call",
                tool_name="get_active_context",
                specialist_role=SpecialistRole.CONTEXT_PERCEPTION,
                arguments={},
                rationale="Verify active CVAT task/job/frame context before planning edits.",
            )

        ctx_obs = seen["get_active_context"]
        if ctx_obs.status != "ok" or ctx_obs.output.get("task_id") is None:
            return AgentDecision(
                kind="clarify",
                clarification_question="Open or select an authorized CVAT task/job before running inspection.",
                rationale="Active CVAT context is missing or unauthorized.",
            )

        # Ambiguous goal check: ask clarification rather than guessing.
        goal_norm = goal.strip().lower()
        if len(goal_norm) < 4 or goal_norm in ("help", "do it", "fix", "annotate"):
            return AgentDecision(
                kind="clarify",
                clarification_question="Which object or frame range should I inspect?",
                rationale="Command lacks actionable target or scope.",
            )

        task_id = int(ctx_obs.output["task_id"])
        frame = int(ctx_obs.output.get("frame") or 0)

        # Step 2: run detector / annotation specialist.
        if "run_detector" not in seen:
            return AgentDecision(
                kind="tool_call",
                tool_name="run_detector",
                specialist_role=SpecialistRole.ANNOTATION,
                arguments={"task_id": task_id, "frame_start": frame, "frame_end": frame},
                rationale="Generate candidate detections on the active frame.",
            )

        det_obs = seen["run_detector"]
        if det_obs.status != "ok":
            return AgentDecision(
                kind="clarify",
                clarification_question=f"Detection failed ({det_obs.error}). Retry or adjust the selection?",
                rationale="Annotation specialist returned an error; never fabricate proposals.",
            )

        # Step 3: verify proposals via review/verification specialist.
        if "verify_proposal" not in seen:
            return AgentDecision(
                kind="tool_call",
                tool_name="verify_proposal",
                specialist_role=SpecialistRole.REVIEW_VERIFICATION,
                arguments={"task_id": task_id, "proposals": det_obs.output.get("candidates", [])},
                rationale="Check candidate quality, confidence, and unresolved intervals.",
            )

        ver_obs = seen["verify_proposal"]
        if ver_obs.status != "ok":
            return AgentDecision(
                kind="final",
                final_summary="Proposals generated but verification failed; manual review required before any write.",
                rationale="Verification specialist unavailable.",
            )

        return AgentDecision(
            kind="final",
            final_summary=(
                f"Prepared review proposal on task {task_id}: "
                f"{ver_obs.output.get('accepted', 0)} accepted, "
                f"{ver_obs.output.get('review_required', 0)} review required, "
                f"{ver_obs.output.get('rejected', 0)} rejected. "
                "Human approval is required before writing to CVAT."
            ),
            rationale="All three specialist stages finished within budget.",
        )


class GatewayPlannerBackend:
    """Remote LLM planner driving structured multi-step decisions through ModelGateway."""

    def __init__(self, gateway: ModelGateway, fallback: PlannerBackend | None = None):
        self.gateway = gateway
        self.fallback = fallback

    def next_action(
        self,
        *,
        goal: str,
        ctx: ToolExecutionContext,
        observations: list[ToolObservation],
        available_tools: list[dict[str, Any]],
        step_index: int,
        max_steps: int,
    ) -> AgentDecision:
        obs_summary = [
            {
                "tool": o.tool_name,
                "role": o.specialist_role.value,
                "status": o.status,
                "output": o.output,
                "error": o.error,
            }
            for o in observations[-6:]
        ]
        tool_list = [
            {"name": t["name"], "role_owner": t["role_owner"], "description": t["description"]}
            for t in available_tools
        ]
        messages = [
            {
                "role": "system",
                "content": (
                    "You are the planner for Project Vision Harness. Return ONE JSON object matching "
                    "{kind: 'tool_call'|'clarify'|'final', tool_name, specialist_role, arguments, "
                    "rationale, clarification_question, final_summary}. "
                    "Never invent tools or request human-only write/approval/undo tools. "
                    "If context is missing or ambiguous, return kind='clarify'."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Goal: {goal}\n"
                    f"Step: {step_index + 1}/{max_steps}\n"
                    f"Context: task_id={ctx.task_id}, job_id={ctx.job_id}, frame={ctx.frame}\n"
                    f"Available tools: {tool_list}\n"
                    f"Observations so far: {obs_summary}"
                ),
            },
        ]
        try:
            res = self.gateway.chat_json(
                ModelRole.PLANNER_LLM,
                ctx.organization_id,
                messages,
                trace_id=ctx.trace_id,
            )
            decision = AgentDecision.model_validate({**res.data, "provenance": res.provenance})
            return decision
        except (ModelGatewayError, ValueError) as exc:
            if self.fallback is not None:
                return self.fallback.next_action(
                    goal=goal,
                    ctx=ctx,
                    observations=observations,
                    available_tools=available_tools,
                    step_index=step_index,
                    max_steps=max_steps,
                )
            return AgentDecision(
                kind="clarify",
                clarification_question=f"Planner could not produce a valid step ({exc}). Please clarify or retry.",
                rationale="Fail-closed on malformed or unavailable planner output.",
            )


class AgentLoop:
    """Bounded orchestrator executing planner decisions through ``ToolDispatcher``."""

    def __init__(
        self,
        dispatcher: ToolDispatcher,
        planner: PlannerBackend,
        *,
        max_steps: int = 8,
    ):
        self.dispatcher = dispatcher
        self.planner = planner
        self.max_steps = max(1, min(max_steps, 20))

    def run(self, goal: str, ctx: ToolExecutionContext, principal: Principal) -> AgentTrace:
        decisions: list[AgentDecision] = []
        observations: list[ToolObservation] = []
        available = self.dispatcher.list_for_agent()

        for step_index in range(self.max_steps):
            decision = self.planner.next_action(
                goal=goal,
                ctx=ctx,
                observations=observations,
                available_tools=available,
                step_index=step_index,
                max_steps=self.max_steps,
            )
            decisions.append(decision)

            if decision.kind == "clarify":
                return AgentTrace(
                    goal=goal,
                    status="clarification_required",
                    steps_executed=step_index,
                    decisions=decisions,
                    observations=observations,
                    clarification_question=decision.clarification_question,
                    requires_human_approval=True,
                )

            if decision.kind == "final":
                return AgentTrace(
                    goal=goal,
                    status="completed",
                    steps_executed=len(observations),
                    decisions=decisions,
                    observations=observations,
                    final_summary=decision.final_summary,
                    requires_human_approval=True,
                )

            if not decision.tool_name or decision.specialist_role is None:
                observations.append(
                    ToolObservation(
                        call_id="invalid-decision",
                        tool_name=str(decision.tool_name or ""),
                        specialist_role=decision.specialist_role or SpecialistRole.CONTEXT_PERCEPTION,
                        status="invalid_input",
                        error="Planner returned tool_call without tool_name or specialist_role",
                    )
                )
                continue

            obs = self.dispatcher.dispatch(
                tool_name=decision.tool_name,
                raw_args=decision.arguments,
                caller_role=decision.specialist_role,
                ctx=ctx,
                principal=principal,
                from_agent=True,
            )
            observations.append(obs)

        return AgentTrace(
            goal=goal,
            status="budget_exhausted",
            steps_executed=len(observations),
            decisions=decisions,
            observations=observations,
            clarification_question="Agent reached its step budget before finishing. Review progress or narrow the request.",
            requires_human_approval=True,
        )
