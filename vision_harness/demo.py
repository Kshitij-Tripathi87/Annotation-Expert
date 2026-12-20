"""Deterministic local demo used by the CLI and smoke tests.

The demo has no model or desktop dependency.  It proves the execution seams:
an agent manifest, a scoped tool, a policy decision, evidence capture and an
independent postcondition check.
"""

from __future__ import annotations

from typing import Any

from .core import (
    AgentManifest,
    AgentRegistry,
    PlanStep,
    PolicyEngine,
    Postcondition,
    Supervisor,
    TaskEnvelope,
    ToolCall,
    ToolDefinition,
    ToolDispatcher,
    ToolRegistry,
)
from .core.evidence import InMemoryEvidenceStore


def build_demo_runtime() -> tuple[Supervisor, InMemoryEvidenceStore, dict[str, Any]]:
    values: dict[str, Any] = {}
    evidence = InMemoryEvidenceStore()
    agents = AgentRegistry()
    tools = ToolRegistry()
    policy = PolicyEngine()

    tools.register(
        ToolDefinition(
            name="write_workspace_value",
            description="Write a value to the in-memory demo workspace.",
            permission="local_state",
            input_schema={
                "type": "object",
                "required": ["key", "value"],
                "properties": {"key": {"type": "string"}, "value": {}},
                "additionalProperties": False,
            },
        )
    )
    agents.register(
        AgentManifest(
            agent_id="demo_agent",
            version="0.1",
            purpose="Exercise the local execution runtime without external services.",
            capabilities=frozenset({"state_write"}),
            tools=frozenset({"write_workspace_value"}),
            permissions={"local_state": "write"},
            limits={"max_steps": 5, "max_runtime_seconds": 10},
        )
    )
    dispatcher = ToolDispatcher(agents, tools, policy, evidence_sink=evidence.append)

    def write_value(arguments: dict[str, Any]) -> dict[str, Any]:
        values[arguments["key"]] = arguments["value"]
        return {"key": arguments["key"], "value": arguments["value"]}

    dispatcher.register_handler("write_workspace_value", write_value)
    return Supervisor(dispatcher), evidence, values


def run_demo() -> TaskEnvelope:
    supervisor, _evidence, values = build_demo_runtime()
    task = supervisor.create_task(
        task_type="demo",
        objective="Write a verified local proposal marker.",
        required_capabilities=["state_write"],
        allowed_tools=["write_workspace_value"],
        constraints={"key": "proposal_status"},
    )
    supervisor.plan(
        task,
        [PlanStep(ToolCall("write_workspace_value", {"key": "proposal_status", "value": "ready"}))],
        [
            Postcondition(
                "workspace_value_written",
                "The proposal marker must be present in the local workspace.",
                lambda context: values.get("proposal_status") == context["last_output"]["value"],
            )
        ],
    )
    return supervisor.execute(task.task_id, "demo_agent")
