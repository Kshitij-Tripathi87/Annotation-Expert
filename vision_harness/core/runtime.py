"""Bounded supervisor loop for deterministic or model-backed plans."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Iterable

from .contracts import Evidence, TaskEnvelope, TaskState, ToolCall
from .dispatcher import ToolDispatcher
from .verification import Postcondition, VerificationEngine


@dataclass(frozen=True, slots=True)
class PlanStep:
    call: ToolCall
    description: str = ""


@dataclass(slots=True)
class _Execution:
    steps: list[PlanStep] = field(default_factory=list)
    outputs: list[Any] = field(default_factory=list)
    postconditions: list[Postcondition] = field(default_factory=list)


class Supervisor:
    def __init__(self, dispatcher: ToolDispatcher, verifier: VerificationEngine | None = None) -> None:
        self.dispatcher = dispatcher
        self.verifier = verifier or VerificationEngine()
        self._plans: dict[str, _Execution] = {}
        self._tasks: dict[str, TaskEnvelope] = {}

    def create_task(self, **kwargs: Any) -> TaskEnvelope:
        task = TaskEnvelope(**kwargs)
        self._tasks[task.task_id] = task
        return task

    def get_task(self, task_id: str) -> TaskEnvelope:
        return self._tasks[task_id]

    def route(self, task: TaskEnvelope) -> str:
        """Select the first manifest that satisfies the task's capabilities and scope.

        Routing is deterministic today; a model-backed planner can recommend a
        richer choice later, but it still has to pass this registry check.
        """
        eligible = self.dispatcher.agent_registry.eligible(task.required_capabilities)
        if task.allowed_tools:
            eligible = [agent for agent in eligible if set(task.allowed_tools) <= set(agent.tools)]
        if not eligible:
            raise ValueError("no registered agent satisfies the task requirements")
        return eligible[0].agent_id

    def plan(
        self,
        task: TaskEnvelope,
        steps: Iterable[PlanStep],
        postconditions: Iterable[Postcondition] = (),
    ) -> TaskEnvelope:
        if task.state == TaskState.CREATED:
            task.transition(TaskState.UNDERSTANDING)
        if task.state != TaskState.UNDERSTANDING:
            raise ValueError(f"cannot plan task in state {task.state.value}")
        execution = _Execution(list(steps), [], list(postconditions))
        if len(execution.steps) > task.budget.max_steps:
            task.transition(TaskState.FAILED)
            task.last_error = "plan exceeds max_steps budget"
            return task
        task.transition(TaskState.PLANNED)
        self._plans[task.task_id] = execution
        if task.approval_required:
            task.transition(TaskState.WAITING_APPROVAL)
        return task

    def approve(self, task_id: str) -> TaskEnvelope:
        task = self.get_task(task_id)
        if task.state not in {TaskState.WAITING_APPROVAL, TaskState.NEEDS_USER_INPUT}:
            raise ValueError(f"task is not waiting for approval: {task.state.value}")
        plan = self._plans.get(task_id)
        if plan:
            for step in plan.steps:
                self.dispatcher.policy.grant(task.task_id, step.call.tool_name)
        task.transition(TaskState.QUEUED)
        return task

    def cancel(self, task_id: str) -> TaskEnvelope:
        task = self.get_task(task_id)
        if task.state in {TaskState.SUCCEEDED, TaskState.FAILED, TaskState.CANCELLED, TaskState.ROLLED_BACK}:
            return task
        task.transition(TaskState.CANCELLED)
        task.record_evidence(Evidence("task_lifecycle", "task cancelled", {"state": task.state.value}))
        return task

    def execute(self, task_id: str, agent_id: str, *, explicit_approval: bool = False) -> TaskEnvelope:
        task = self.get_task(task_id)
        execution = self._plans.get(task_id)
        if execution is None:
            raise ValueError("task has no plan")
        if task.state == TaskState.WAITING_APPROVAL:
            if not explicit_approval:
                return task
            for step in execution.steps:
                self.dispatcher.policy.grant(task.task_id, step.call.tool_name)
            task.transition(TaskState.QUEUED)
        if task.state == TaskState.PLANNED:
            task.transition(TaskState.QUEUED)
        if task.state != TaskState.QUEUED:
            raise ValueError(f"cannot execute task in state {task.state.value}")
        task.transition(TaskState.RUNNING)
        started = time.monotonic()
        for index, step in enumerate(execution.steps, start=1):
            if index > task.budget.max_steps:
                task.last_error = "step budget exhausted"
                task.transition(TaskState.FAILED)
                return task
            if time.monotonic() - started > task.budget.max_runtime_seconds:
                task.last_error = "runtime budget exhausted"
                task.transition(TaskState.FAILED)
                return task
            result = self.dispatcher.dispatch(
                agent_id,
                task,
                step.call,
                explicit_approval=explicit_approval,
            )
            execution.outputs.append(result.output)
            if not result.success:
                task.last_error = result.error
                if result.approval_required:
                    task.transition(TaskState.NEEDS_USER_INPUT)
                else:
                    task.transition(TaskState.FAILED)
                return task
        task.transition(TaskState.VERIFYING)
        verification = self.verifier.verify(task, execution.outputs, execution.postconditions)
        if self.dispatcher.evidence_sink:
            for item in verification.evidence:
                self.dispatcher.evidence_sink(item)
        task.result = {"outputs": execution.outputs, "checks": verification.checks}
        if verification.success:
            task.transition(TaskState.SUCCEEDED)
        else:
            task.last_error = "postcondition verification failed"
            task.transition(TaskState.FAILED)
        return task


TaskRuntime = Supervisor
