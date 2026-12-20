import unittest

from vision_harness.core import (
    AgentManifest,
    AgentRegistry,
    PolicyEngine,
    TaskEnvelope,
    TaskState,
    ToolCall,
    ToolDefinition,
    ToolDispatcher,
    ToolRegistry,
)


class CoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.agents = AgentRegistry()
        self.tools = ToolRegistry()
        self.policy = PolicyEngine()
        self.tools.register(
            ToolDefinition(
                "safe_tool",
                "safe",
                input_schema={
                    "type": "object",
                    "required": ["value"],
                    "properties": {"value": {"type": "string"}},
                    "additionalProperties": False,
                },
            )
        )
        self.agents.register(
            AgentManifest(
                "agent",
                "1",
                "test agent",
                capabilities=frozenset({"test"}),
                tools=frozenset({"safe_tool"}),
                permissions={"local_state": "read"},
            )
        )

    def test_task_transition_rejects_skipping_lifecycle(self) -> None:
        task = TaskEnvelope("test", "objective")
        with self.assertRaises(ValueError):
            task.transition(TaskState.RUNNING)

    def test_dispatch_is_scoped_and_validates_schema(self) -> None:
        dispatcher = ToolDispatcher(self.agents, self.tools, self.policy)
        dispatcher.register_handler("safe_tool", lambda args: {"echo": args["value"]})
        task = TaskEnvelope("test", "objective", allowed_tools=["safe_tool"])
        result = dispatcher.dispatch("agent", task, ToolCall("safe_tool", {"value": "ok"}))
        self.assertTrue(result.success)
        self.assertEqual(result.output, {"echo": "ok"})
        bad = dispatcher.dispatch("agent", task, ToolCall("safe_tool", {"value": 1}))
        self.assertFalse(bad.success)
        self.assertIn("must be string", bad.error)

    def test_policy_denies_shell_by_default_and_honors_kill_switch(self) -> None:
        self.tools.register(ToolDefinition("shell_tool", "shell", permission="shell"))
        self.agents.register(
            AgentManifest("shell-agent", "1", "shell", tools=frozenset({"shell_tool"}))
        )
        dispatcher = ToolDispatcher(self.agents, self.tools, self.policy)
        called = []
        dispatcher.register_handler("shell_tool", lambda _: called.append(True))
        task = TaskEnvelope("test", "objective", allowed_tools=["shell_tool"])
        result = dispatcher.dispatch("shell-agent", task, ToolCall("shell_tool"))
        self.assertFalse(result.success)
        self.assertEqual(called, [])
        self.policy.emergency_stop()
        self.assertTrue(self.policy.stopped)

