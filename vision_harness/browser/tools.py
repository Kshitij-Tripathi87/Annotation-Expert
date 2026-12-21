"""Typed browser tools that can be registered with the core dispatcher."""

from __future__ import annotations

from typing import Any

from vision_harness.core.contracts import TaskEnvelope
from vision_harness.core.dispatcher import ToolDispatcher
from vision_harness.core.registry import ToolDefinition, ToolRegistry

from .session import BrowserSession


class BrowserToolset:
    """Expose a browser session through the same tool registry as CVAT tools.

    Navigation and inspection are read-only.  Input actions are marked as
    approval-required so the supervisor can keep browser qualification
    supervised until a real CVAT workflow has passed its evidence checks.
    """

    def __init__(self, session: BrowserSession) -> None:
        self.session = session

    def register(self, registry: ToolRegistry, dispatcher: ToolDispatcher) -> None:
        definitions = (
            ToolDefinition(
                "browser_navigate",
                "Navigate the approved browser session to a CVAT page.",
                input_schema={
                    "type": "object",
                    "required": ["url"],
                    "properties": {"url": {"type": "string"}},
                    "additionalProperties": False,
                },
                permission="browser_navigation",
            ),
            ToolDefinition(
                "browser_inspect",
                "Inspect the current browser page or one CSS/accessibility selector.",
                input_schema={
                    "type": "object",
                    "properties": {"selector": {"type": "string"}},
                    "additionalProperties": False,
                },
                permission="browser_read",
            ),
            ToolDefinition(
                "browser_click",
                "Click a browser element after approval.",
                input_schema={
                    "type": "object",
                    "required": ["selector"],
                    "properties": {"selector": {"type": "string"}},
                    "additionalProperties": False,
                },
                permission="browser_input",
                risk="medium",
                approval_required=True,
            ),
            ToolDefinition(
                "browser_type",
                "Type into a browser element after approval.",
                input_schema={
                    "type": "object",
                    "required": ["selector", "text"],
                    "properties": {
                        "selector": {"type": "string"},
                        "text": {"type": "string"},
                        "clear": {"type": "boolean"},
                    },
                    "additionalProperties": False,
                },
                permission="browser_input",
                risk="medium",
                approval_required=True,
            ),
            ToolDefinition(
                "browser_press",
                "Press a keyboard key in the browser after approval.",
                input_schema={
                    "type": "object",
                    "required": ["key"],
                    "properties": {"key": {"type": "string"}},
                    "additionalProperties": False,
                },
                permission="browser_input",
                risk="medium",
                approval_required=True,
            ),
            ToolDefinition(
                "browser_wait_for_text",
                "Wait for expected text in the current browser page.",
                input_schema={
                    "type": "object",
                    "required": ["text"],
                    "properties": {
                        "text": {"type": "string"},
                        "timeout_seconds": {"type": "number"},
                    },
                    "additionalProperties": False,
                },
                permission="browser_read",
            ),
        )
        for definition in definitions:
            registry.register(definition)
        dispatcher.register_handler("browser_navigate", lambda args: self.session.navigate(args["url"]).to_dict())
        dispatcher.register_handler(
            "browser_inspect", lambda args: self.session.inspect(args.get("selector")).to_dict()
        )
        dispatcher.register_handler("browser_click", lambda args: self.session.click(args["selector"]).to_dict())
        dispatcher.register_handler(
            "browser_type",
            lambda args: self.session.type_text(args["selector"], args["text"], args.get("clear", True)).to_dict(),
        )
        dispatcher.register_handler("browser_press", lambda args: self.session.press(args["key"]).to_dict())
        dispatcher.register_handler(
            "browser_wait_for_text",
            lambda args: self.session.wait_for_text(args["text"], args.get("timeout_seconds", 10.0)).to_dict(),
        )
