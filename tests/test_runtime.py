import unittest
import tempfile
from pathlib import Path

from vision_harness.core import JsonTaskStore, PlanStep, Postcondition, TaskState, ToolCall
from vision_harness.demo import build_demo_runtime


class RuntimeTests(unittest.TestCase):
    def test_demo_task_is_verified(self) -> None:
        supervisor, evidence, values = build_demo_runtime()
        task = supervisor.create_task(
            task_type="annotation_proposal",
            objective="write marker",
            required_capabilities=["state_write"],
            allowed_tools=["write_workspace_value"],
        )
        supervisor.plan(
            task,
            [PlanStep(ToolCall("write_workspace_value", {"key": "status", "value": "ready"}))],
            [Postcondition("written", "value is persisted", lambda ctx: values.get("status") == "ready")],
        )
        completed = supervisor.execute(task.task_id, "demo_agent")
        self.assertEqual(completed.state, TaskState.SUCCEEDED)
        self.assertEqual(completed.result["outputs"][0]["value"], "ready")
        self.assertGreaterEqual(len(evidence.list()), 2)

    def test_route_uses_capabilities_and_tool_scope(self) -> None:
        supervisor, _evidence, _values = build_demo_runtime()
        task = supervisor.create_task(
            task_type="demo",
            objective="route",
            required_capabilities=["state_write"],
            allowed_tools=["write_workspace_value"],
        )
        self.assertEqual(supervisor.route(task), "demo_agent")

    def test_approval_gate_stops_before_tool_execution(self) -> None:
        supervisor, _evidence, values = build_demo_runtime()
        task = supervisor.create_task(
            task_type="annotation_write",
            objective="write marker",
            allowed_tools=["write_workspace_value"],
            approval_required=True,
        )
        supervisor.plan(task, [PlanStep(ToolCall("write_workspace_value", {"key": "status", "value": "ready"}))])
        self.assertEqual(task.state, TaskState.WAITING_APPROVAL)
        waiting = supervisor.execute(task.task_id, "demo_agent")
        self.assertEqual(waiting.state, TaskState.WAITING_APPROVAL)
        self.assertNotIn("status", values)
        completed = supervisor.execute(task.task_id, "demo_agent", explicit_approval=True)
        self.assertEqual(completed.state, TaskState.SUCCEEDED)

    def test_approval_method_grants_planned_tools(self) -> None:
        supervisor, _evidence, values = build_demo_runtime()
        task = supervisor.create_task(
            task_type="annotation_write",
            objective="write marker",
            allowed_tools=["write_workspace_value"],
            approval_required=True,
        )
        supervisor.plan(task, [PlanStep(ToolCall("write_workspace_value", {"key": "status", "value": "ready"}))])
        supervisor.approve(task.task_id)
        completed = supervisor.execute(task.task_id, "demo_agent")
        self.assertEqual(completed.state, TaskState.SUCCEEDED)
        self.assertEqual(values["status"], "ready")

    def test_cancellation_is_terminal(self) -> None:
        supervisor, _evidence, _values = build_demo_runtime()
        task = supervisor.create_task(task_type="demo", objective="cancel")
        supervisor.plan(task, [])
        supervisor.cancel(task.task_id)
        self.assertEqual(task.state, TaskState.CANCELLED)
        supervisor.cancel(task.task_id)
        self.assertEqual(task.state, TaskState.CANCELLED)

    def test_failed_postcondition_is_reported(self) -> None:
        supervisor, _evidence, _values = build_demo_runtime()
        task = supervisor.create_task(
            task_type="demo",
            objective="fail verification",
            allowed_tools=["write_workspace_value"],
        )
        supervisor.plan(
            task,
            [PlanStep(ToolCall("write_workspace_value", {"key": "status", "value": "ready"}))],
            [Postcondition("wrong", "must fail", lambda _ctx: False)],
        )
        completed = supervisor.execute(task.task_id, "demo_agent")
        self.assertEqual(completed.state, TaskState.FAILED)
        self.assertEqual(completed.last_error, "postcondition verification failed")

    def test_task_store_round_trips_evidence_and_state(self) -> None:
        supervisor, _evidence, _values = build_demo_runtime()
        task = supervisor.create_task(task_type="demo", objective="persist")
        with tempfile.TemporaryDirectory() as directory:
            store = JsonTaskStore(Path(directory))
            store.save(task)
            loaded = store.get(task.task_id)
            self.assertEqual(loaded.task_id, task.task_id)
            self.assertEqual(loaded.state, TaskState.CREATED)

