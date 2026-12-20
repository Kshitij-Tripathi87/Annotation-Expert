"""Typed tool dispatch with policy checks and evidence capture."""

from __future__ import annotations

from typing import Callable

from .contracts import Evidence, TaskEnvelope, ToolCall, ToolResult
from .policy import PolicyEngine
from .registry import AgentRegistry, ToolHandler, ToolRegistry, RegistryError


class ToolDispatcher:
    def __init__(
        self,
        agent_registry: AgentRegistry,
        tool_registry: ToolRegistry,
        policy: PolicyEngine,
        evidence_sink: Callable[[Evidence], None] | None = None,
    ) -> None:
        self.agent_registry = agent_registry
        self.tool_registry = tool_registry
        self.policy = policy
        self._handlers: dict[str, ToolHandler] = {}
        self.evidence_sink = evidence_sink

    def register_handler(self, tool_name: str, handler: ToolHandler) -> None:
        self.tool_registry.get(tool_name)
        if tool_name in self._handlers:
            raise RegistryError(f"handler already registered: {tool_name}")
        self._handlers[tool_name] = handler

    def dispatch(
        self,
        agent_id: str,
        task: TaskEnvelope,
        call: ToolCall,
        *,
        explicit_approval: bool = False,
    ) -> ToolResult:
        try:
            agent = self.agent_registry.get(agent_id)
            definition = self.tool_registry.get(call.tool_name)
            self.tool_registry.validate_arguments(call.tool_name, call.arguments)
        except Exception as exc:
            return ToolResult(False, error=str(exc), tool_name=call.tool_name, call_id=call.call_id)

        decision = self.policy.evaluate(agent, definition, task, explicit_approval)
        if not decision.allowed:
            evidence = Evidence(
                "policy_decision",
                decision.reason,
                {"tool": call.tool_name, "allowed": False, "approval_required": decision.approval_required},
            )
            self._record(task, evidence)
            return ToolResult(
                False,
                error=decision.reason,
                evidence=[evidence],
                tool_name=call.tool_name,
                call_id=call.call_id,
                approval_required=decision.approval_required,
            )

        handler = self._handlers.get(call.tool_name)
        if handler is None:
            return ToolResult(False, error=f"no handler registered: {call.tool_name}", tool_name=call.tool_name, call_id=call.call_id)
        try:
            output = handler(call.arguments)
        except Exception as exc:  # handlers are a trust boundary
            evidence = Evidence("tool_error", f"{call.tool_name} raised {type(exc).__name__}", {"error": str(exc)})
            self._record(task, evidence)
            return ToolResult(False, error=str(exc), evidence=[evidence], tool_name=call.tool_name, call_id=call.call_id)

        evidence = Evidence(
            "tool_result",
            f"{call.tool_name} completed",
            {"tool": call.tool_name, "call_id": call.call_id, "output": output},
        )
        self._record(task, evidence)
        return ToolResult(True, output=output, evidence=[evidence], tool_name=call.tool_name, call_id=call.call_id)

    def _record(self, task: TaskEnvelope, evidence: Evidence) -> None:
        task.record_evidence(evidence)
        if self.evidence_sink:
            self.evidence_sink(evidence)
