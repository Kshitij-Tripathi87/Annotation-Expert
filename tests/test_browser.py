import unittest

from vision_harness.browser import (
    BrowserConfig,
    BrowserElement,
    BrowserObservation,
    BrowserToolset,
    InMemoryBrowserSession,
)
from vision_harness.cvat import CVATBrowserWorkflow, CVATSelectors
from vision_harness.core import AgentManifest, AgentRegistry, PolicyEngine, TaskEnvelope, ToolCall, ToolDispatcher, ToolRegistry


class BrowserTests(unittest.TestCase):
    def setUp(self) -> None:
        self.url = "http://cvat.local/tasks/1/jobs/2"
        page = BrowserObservation(
            url=self.url,
            title="CVAT Job",
            text="Task 1 Cars Save",
            elements=(
                BrowserElement("#save", role="button", name="Save", text="Save"),
                BrowserElement("#label", role="combobox", name="Label", text="car"),
            ),
        )
        self.session = InMemoryBrowserSession(
            BrowserConfig(browser="edge", allowed_origins=("http://cvat.local",)),
            pages={self.url: page},
        )
        self.agents = AgentRegistry()
        self.tools = ToolRegistry()
        self.policy = PolicyEngine()
        self.agents.register(
            AgentManifest(
                "computer_use_agent",
                "0.1",
                "Browser computer-use agent",
                capabilities=frozenset({"browser"}),
                tools=frozenset(
                    {
                        "browser_navigate",
                        "browser_inspect",
                        "browser_click",
                        "browser_type",
                        "browser_press",
                        "browser_wait_for_text",
                    }
                ),
                permissions={"browser_navigation": "read", "browser_read": "read", "browser_input": "write"},
            )
        )
        self.dispatcher = ToolDispatcher(self.agents, self.tools, self.policy)
        BrowserToolset(self.session).register(self.tools, self.dispatcher)

    def test_origin_scope_and_page_inspection(self) -> None:
        task = TaskEnvelope("cvat_browser", "inspect job", required_capabilities=["browser"], allowed_tools=["browser_navigate", "browser_inspect"])
        result = self.dispatcher.dispatch("computer_use_agent", task, ToolCall("browser_navigate", {"url": self.url}))
        self.assertTrue(result.success)
        inspected = self.dispatcher.dispatch("computer_use_agent", task, ToolCall("browser_inspect", {"selector": "#save"}))
        self.assertTrue(inspected.success)
        self.assertEqual(inspected.output["output"]["text"], "Save")
        blocked = self.session.navigate("https://outside.example")
        self.assertFalse(blocked.success)

    def test_click_requires_approval_before_handler_runs(self) -> None:
        task = TaskEnvelope("cvat_browser", "click save", required_capabilities=["browser"], allowed_tools=["browser_click"])
        blocked = self.dispatcher.dispatch("computer_use_agent", task, ToolCall("browser_click", {"selector": "#save"}))
        self.assertFalse(blocked.success)
        self.assertTrue(blocked.approval_required)
        self.policy.grant(task.task_id, "browser_click")
        allowed = self.dispatcher.dispatch("computer_use_agent", task, ToolCall("browser_click", {"selector": "#save"}))
        self.assertTrue(allowed.success)

    def test_browser_backend_can_be_used_by_the_same_dispatcher(self) -> None:
        task = TaskEnvelope("cvat_browser", "wait", required_capabilities=["browser"], allowed_tools=["browser_navigate", "browser_wait_for_text"])
        self.dispatcher.dispatch("computer_use_agent", task, ToolCall("browser_navigate", {"url": self.url}))
        result = self.dispatcher.dispatch("computer_use_agent", task, ToolCall("browser_wait_for_text", {"text": "Task 1"}))
        self.assertTrue(result.success)

    def test_cvat_workflow_keeps_apply_and_save_approval_gated(self) -> None:
        selectors = CVATSelectors(labels="#label", preview="#preview", apply="#apply", save="#save", readback="#count")
        workflow = CVATBrowserWorkflow(self.session, selectors)
        opened = workflow.open_task("http://cvat.local", "/tasks/1/jobs/2")
        self.assertTrue(opened.success)
        self.assertFalse(workflow.apply_proposal().success)
        self.assertFalse(workflow.save_and_verify().success)
