"""Stable, serializable contracts shared by the runtime and agents.

The runtime deliberately uses plain dataclasses instead of model-specific
objects.  A planner or model gateway can be replaced without changing task
execution or policy enforcement.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping
from uuid import uuid4


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TaskState(str, Enum):
    CREATED = "CREATED"
    UNDERSTANDING = "UNDERSTANDING"
    PLANNED = "PLANNED"
    WAITING_APPROVAL = "WAITING_APPROVAL"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    VERIFYING = "VERIFYING"
    SUCCEEDED = "SUCCEEDED"
    NEEDS_USER_INPUT = "NEEDS_USER_INPUT"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    ROLLED_BACK = "ROLLED_BACK"


_TRANSITIONS: dict[TaskState, set[TaskState]] = {
    TaskState.CREATED: {TaskState.UNDERSTANDING, TaskState.CANCELLED},
    TaskState.UNDERSTANDING: {TaskState.PLANNED, TaskState.FAILED, TaskState.CANCELLED},
    TaskState.PLANNED: {
        TaskState.WAITING_APPROVAL,
        TaskState.QUEUED,
        TaskState.NEEDS_USER_INPUT,
        TaskState.FAILED,
        TaskState.CANCELLED,
    },
    TaskState.WAITING_APPROVAL: {TaskState.QUEUED, TaskState.CANCELLED, TaskState.FAILED},
    TaskState.QUEUED: {TaskState.RUNNING, TaskState.CANCELLED},
    TaskState.RUNNING: {
        TaskState.VERIFYING,
        TaskState.NEEDS_USER_INPUT,
        TaskState.FAILED,
        TaskState.CANCELLED,
    },
    TaskState.VERIFYING: {TaskState.SUCCEEDED, TaskState.FAILED, TaskState.ROLLED_BACK},
    TaskState.SUCCEEDED: set(),
    TaskState.NEEDS_USER_INPUT: {TaskState.QUEUED, TaskState.CANCELLED, TaskState.FAILED},
    TaskState.FAILED: set(),
    TaskState.CANCELLED: set(),
    TaskState.ROLLED_BACK: set(),
}


class InvalidTaskTransition(ValueError):
    """Raised when a task attempts to skip a lifecycle state."""


@dataclass(slots=True)
class TaskBudget:
    max_steps: int = 20
    max_runtime_seconds: float = 120.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Evidence:
    evidence_type: str
    summary: str
    data: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now)
    evidence_id: str = field(default_factory=lambda: f"evidence-{uuid4().hex[:12]}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ToolCall:
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = field(default_factory=lambda: f"call-{uuid4().hex[:12]}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ToolResult:
    success: bool
    output: Any = None
    error: str | None = None
    evidence: list[Evidence] = field(default_factory=list)
    tool_name: str | None = None
    call_id: str | None = None
    approval_required: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["evidence"] = [item.to_dict() for item in self.evidence]
        return payload


@dataclass(slots=True)
class AgentResult:
    status: str
    output: Any = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)


@dataclass(slots=True)
class TaskEnvelope:
    task_type: str
    objective: str
    required_capabilities: list[str] = field(default_factory=list)
    input_refs: list[str] = field(default_factory=list)
    constraints: dict[str, Any] = field(default_factory=dict)
    allowed_tools: list[str] = field(default_factory=list)
    approval_required: bool = False
    budget: TaskBudget = field(default_factory=TaskBudget)
    output_schema: str = "agent_result_v1"
    task_id: str = field(default_factory=lambda: f"task-{uuid4().hex[:12]}")
    session_id: str = field(default_factory=lambda: f"session-{uuid4().hex[:12]}")
    state: TaskState = TaskState.CREATED
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    last_error: str | None = None
    result: Any = None
    evidence: list[Evidence] = field(default_factory=list)

    def transition(self, new_state: TaskState) -> None:
        if new_state not in _TRANSITIONS[self.state]:
            raise InvalidTaskTransition(f"{self.state.value} -> {new_state.value} is not allowed")
        self.state = new_state
        self.updated_at = utc_now()

    def record_evidence(self, evidence: Evidence) -> None:
        self.evidence.append(evidence)
        self.updated_at = utc_now()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["state"] = self.state.value
        payload["budget"] = self.budget.to_dict()
        payload["evidence"] = [item.to_dict() for item in self.evidence]
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TaskEnvelope":
        data = dict(payload)
        data["state"] = TaskState(data.get("state", TaskState.CREATED))
        budget = data.get("budget", {})
        data["budget"] = budget if isinstance(budget, TaskBudget) else TaskBudget(**budget)
        data["evidence"] = [
            item if isinstance(item, Evidence) else Evidence(**item)
            for item in data.get("evidence", [])
        ]
        return cls(**data)
