"""Policy and approval enforcement for tool execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .contracts import TaskEnvelope
    from .registry import AgentManifest, ToolDefinition


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    allowed: bool
    approval_required: bool = False
    reason: str = ""
    risk: str = "low"


class PolicyEngine:
    """Central policy gate; handlers are never called before this check."""

    def __init__(self, denied_permissions: set[str] | None = None) -> None:
        self.denied_permissions = set(denied_permissions or {"shell", "arbitrary_network"})
        self._stopped = False
        self._approvals: set[tuple[str, str]] = set()

    @property
    def stopped(self) -> bool:
        return self._stopped

    def emergency_stop(self) -> None:
        self._stopped = True

    def reset(self) -> None:
        self._stopped = False
        self._approvals.clear()

    def grant(self, task_id: str, tool_name: str) -> None:
        self._approvals.add((task_id, tool_name))

    def is_approved(self, task_id: str, tool_name: str) -> bool:
        return (task_id, tool_name) in self._approvals

    def evaluate(
        self,
        agent: "AgentManifest",
        tool: "ToolDefinition",
        task: "TaskEnvelope",
        explicit_approval: bool = False,
    ) -> PolicyDecision:
        if self._stopped:
            return PolicyDecision(False, reason="emergency stop is active", risk=tool.risk)
        if tool.permission in self.denied_permissions:
            return PolicyDecision(False, reason=f"permission denied: {tool.permission}", risk=tool.risk)
        if agent.permissions:
            permission_level = agent.permissions.get(tool.permission)
            if permission_level in {None, "deny", "denied"}:
                return PolicyDecision(False, reason=f"agent permission is missing: {tool.permission}", risk=tool.risk)
        if not agent.allows_tool(tool.name):
            return PolicyDecision(False, reason=f"agent is not allowed to use {tool.name}", risk=tool.risk)
        if task.allowed_tools and tool.name not in task.allowed_tools:
            return PolicyDecision(False, reason=f"tool is outside task scope: {tool.name}", risk=tool.risk)
        approved = explicit_approval or self.is_approved(task.task_id, tool.name)
        requires = task.approval_required or tool.approval_required or tool.risk in {"high", "critical"}
        if requires and not approved:
            return PolicyDecision(False, approval_required=True, reason="human approval is required", risk=tool.risk)
        return PolicyDecision(True, reason="allowed", risk=tool.risk)
