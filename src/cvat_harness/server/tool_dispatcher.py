"""Schema-validated, policy-enforced tool dispatcher for agent and specialist execution.

The LLM NEVER executes tools directly or decides permissions. Every invocation passes:
1. Closed-registry lookup & ``agent_callable`` check (human-only tools are blocked from LLMs).
2. Specialist role allowlist check.
3. Organization / project / role authorization check.
4. Strict Pydantic input schema validation.
5. Per-call timeout and bounded idempotent retry semantics.
6. Strict Pydantic output schema validation.
7. Structured ToolObservation with evidence refs and audit record emission.
"""
from __future__ import annotations

import concurrent.futures
import enum
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .auth import Principal
from .contracts import Role, canonical_digest
from .tenancy import TenantAccessError, enforce_project_scope, enforce_role


class SpecialistRole(str, enum.Enum):
    CONTEXT_PERCEPTION = "context_perception"
    ANNOTATION = "annotation"
    REVIEW_VERIFICATION = "review_verification"
    HUMAN_ONLY = "human_only"


class ToolRisk(str, enum.Enum):
    READ = "read"
    COMPUTE = "compute"
    SPECIALIST_INFERENCE = "specialist_inference"
    MEMORY_READ = "memory_read"
    HUMAN_APPROVAL_ONLY = "human_approval_only"
    HUMAN_APPROVED_WRITE = "human_approved_write"
    EXPLICIT_HUMAN_UNDO = "explicit_human_undo"


class ToolExecutionContext(BaseModel):
    model_config = ConfigDict(frozen=True)
    organization_id: str
    project_id: str
    run_id: str
    trace_id: str
    task_id: Optional[int] = None
    job_id: Optional[int] = None
    frame: Optional[int] = None


class ToolObservation(BaseModel):
    call_id: str
    tool_name: str
    specialist_role: SpecialistRole
    status: Literal["ok", "denied", "invalid_input", "invalid_output", "timeout", "error", "clarification_required"]
    output: dict[str, Any] = Field(default_factory=dict)
    evidence_refs: list[str] = Field(default_factory=list)
    error: str = ""
    latency_ms: float = 0.0
    attempts: int = 1
    provenance: str = "deterministic_rules"
    output_digest: str = ""


ToolHandler = Callable[[BaseModel, ToolExecutionContext, Principal], dict[str, Any]]


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    role_owner: SpecialistRole
    risk: ToolRisk
    min_role: Role
    description: str
    input_schema: type[BaseModel]
    output_schema: type[BaseModel]
    agent_callable: bool = True
    timeout_seconds: float = 15.0
    max_retries: int = 0
    idempotent: bool = True
    preconditions: tuple[str, ...] = field(default_factory=tuple)
    postconditions: tuple[str, ...] = field(default_factory=tuple)
    handler: Optional[ToolHandler] = None

    def public_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role_owner": self.role_owner.value,
            "risk": self.risk.value,
            "agent_callable": self.agent_callable,
            "description": self.description,
            "idempotent": self.idempotent,
            "timeout_seconds": self.timeout_seconds,
            "input_schema": self.input_schema.model_json_schema(),
            "preconditions": list(self.preconditions),
            "postconditions": list(self.postconditions),
        }


class ToolDispatcher:
    """Executes bounded, typed, audited tool calls with strict role & tenant checks."""

    def __init__(
        self,
        audit_sink: Callable[[ToolObservation, ToolExecutionContext, Principal], None] | None = None,
    ):
        self._tools: dict[str, ToolDefinition] = {}
        self._audit_sink = audit_sink

    def register(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def list_for_agent(self) -> list[dict[str, Any]]:
        return [t.public_schema() for t in self._tools.values() if t.agent_callable]

    def list_all(self) -> list[dict[str, Any]]:
        return [t.public_schema() for t in self._tools.values()]

    def _finish(
        self, obs: ToolObservation, ctx: ToolExecutionContext, principal: Principal
    ) -> ToolObservation:
        if not obs.output_digest:
            obs = obs.model_copy(update={"output_digest": canonical_digest(obs.output)})
        if self._audit_sink is not None:
            self._audit_sink(obs, ctx, principal)
        return obs

    def dispatch(
        self,
        *,
        tool_name: str,
        raw_args: dict[str, Any],
        caller_role: SpecialistRole,
        ctx: ToolExecutionContext,
        principal: Principal,
        from_agent: bool = True,
    ) -> ToolObservation:
        call_id = uuid.uuid4().hex[:12]
        t0 = time.perf_counter()

        tool = self._tools.get(tool_name)
        if tool is None:
            return self._finish(
                ToolObservation(
                    call_id=call_id,
                    tool_name=tool_name,
                    specialist_role=caller_role,
                    status="denied",
                    error=f"Unknown tool {tool_name!r}; not in closed tool registry",
                ),
                ctx,
                principal,
            )

        # Hard security wall: LLMs/agents can NEVER approve, write, or undo directly.
        if from_agent and not tool.agent_callable:
            return self._finish(
                ToolObservation(
                    call_id=call_id,
                    tool_name=tool_name,
                    specialist_role=caller_role,
                    status="denied",
                    error=f"Tool {tool_name!r} is human-controlled ({tool.risk.value}); agents cannot invoke it directly",
                ),
                ctx,
                principal,
            )

        # Specialist role boundary check.
        if from_agent and caller_role != tool.role_owner:
            return self._finish(
                ToolObservation(
                    call_id=call_id,
                    tool_name=tool_name,
                    specialist_role=caller_role,
                    status="denied",
                    error=(
                        f"Role {caller_role.value} is not permitted to invoke {tool_name!r} "
                        f"(owned by {tool.role_owner.value})"
                    ),
                ),
                ctx,
                principal,
            )

        # Tenant, project, and RBAC enforcement.
        try:
            enforce_project_scope(principal, ctx.organization_id, ctx.project_id)
            enforce_role(principal, tool.min_role)
        except TenantAccessError as exc:
            return self._finish(
                ToolObservation(
                    call_id=call_id,
                    tool_name=tool_name,
                    specialist_role=caller_role,
                    status="denied",
                    error=str(exc),
                ),
                ctx,
                principal,
            )

        # Input schema validation.
        try:
            validated_args = tool.input_schema.model_validate(raw_args or {})
        except ValidationError as exc:
            return self._finish(
                ToolObservation(
                    call_id=call_id,
                    tool_name=tool_name,
                    specialist_role=caller_role,
                    status="invalid_input",
                    error=str(exc)[:500],
                ),
                ctx,
                principal,
            )

        if tool.handler is None:
            return self._finish(
                ToolObservation(
                    call_id=call_id,
                    tool_name=tool_name,
                    specialist_role=caller_role,
                    status="error",
                    error=f"Tool {tool_name!r} has no bound executor",
                ),
                ctx,
                principal,
            )

        # Bounded timeout + retry (only for idempotent tools).
        max_attempts = (tool.max_retries + 1) if tool.idempotent else 1
        last_err = ""
        last_status: Literal["timeout", "error", "invalid_output"] = "error"
        for attempt in range(1, max_attempts + 1):
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    fut = pool.submit(tool.handler, validated_args, ctx, principal)
                    raw_result = fut.result(timeout=tool.timeout_seconds)
            except concurrent.futures.TimeoutError:
                last_status = "timeout"
                last_err = f"Tool {tool_name!r} timed out after {tool.timeout_seconds}s"
                continue
            except Exception as exc:
                last_status = "error"
                last_err = f"{type(exc).__name__}: {exc}"
                continue

            try:
                validated_out = tool.output_schema.model_validate(raw_result)
            except ValidationError as exc:
                return self._finish(
                    ToolObservation(
                        call_id=call_id,
                        tool_name=tool_name,
                        specialist_role=caller_role,
                        status="invalid_output",
                        error=f"Malformed tool output: {str(exc)[:400]}",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        attempts=attempt,
                    ),
                    ctx,
                    principal,
                )

            out_dict = validated_out.model_dump()
            evidence = list(out_dict.get("evidence_refs", []))
            provenance = str(out_dict.get("provenance", "deterministic_rules"))
            return self._finish(
                ToolObservation(
                    call_id=call_id,
                    tool_name=tool_name,
                    specialist_role=caller_role,
                    status="ok",
                    output=out_dict,
                    evidence_refs=evidence,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    attempts=attempt,
                    provenance=provenance,
                ),
                ctx,
                principal,
            )

        return self._finish(
            ToolObservation(
                call_id=call_id,
                tool_name=tool_name,
                specialist_role=caller_role,
                status=last_status,
                error=last_err,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                attempts=max_attempts,
            ),
            ctx,
            principal,
        )
