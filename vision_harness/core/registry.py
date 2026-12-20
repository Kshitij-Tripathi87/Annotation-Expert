"""Agent and tool registries with strict capability boundaries."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable


class RegistryError(ValueError):
    pass


class UnknownAgentError(RegistryError):
    pass


class UnknownToolError(RegistryError):
    pass


class SchemaValidationError(RegistryError):
    pass


@dataclass(frozen=True, slots=True)
class AgentManifest:
    agent_id: str
    version: str
    purpose: str
    capabilities: frozenset[str] = frozenset()
    tools: frozenset[str] = frozenset()
    model_requirements: dict[str, Any] = field(default_factory=dict)
    permissions: dict[str, str] = field(default_factory=dict)
    limits: dict[str, int | float] = field(default_factory=dict)
    verification_required: bool = True

    def allows_tool(self, tool_name: str) -> bool:
        return tool_name in self.tools


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)
    output_schema: dict[str, Any] = field(default_factory=dict)
    permission: str = "local_state"
    risk: str = "low"
    approval_required: bool = False
    timeout_seconds: float = 30.0


class AgentRegistry:
    def __init__(self) -> None:
        self._agents: dict[str, AgentManifest] = {}

    def register(self, manifest: AgentManifest) -> None:
        if manifest.agent_id in self._agents:
            raise RegistryError(f"agent already registered: {manifest.agent_id}")
        self._agents[manifest.agent_id] = manifest

    def get(self, agent_id: str) -> AgentManifest:
        try:
            return self._agents[agent_id]
        except KeyError as exc:
            raise UnknownAgentError(agent_id) from exc

    def list(self) -> list[AgentManifest]:
        return list(self._agents.values())

    def eligible(self, required_capabilities: Iterable[str]) -> list[AgentManifest]:
        required = set(required_capabilities)
        return [agent for agent in self._agents.values() if required <= set(agent.capabilities)]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, definition: ToolDefinition) -> None:
        if definition.name in self._tools:
            raise RegistryError(f"tool already registered: {definition.name}")
        self._tools[definition.name] = definition

    def get(self, tool_name: str) -> ToolDefinition:
        try:
            return self._tools[tool_name]
        except KeyError as exc:
            raise UnknownToolError(tool_name) from exc

    def list(self) -> list[ToolDefinition]:
        return list(self._tools.values())

    def validate_arguments(self, tool_name: str, arguments: dict[str, Any]) -> None:
        schema = self.get(tool_name).input_schema
        if not schema:
            return
        if schema.get("type", "object") != "object" or not isinstance(arguments, dict):
            raise SchemaValidationError(f"{tool_name}: arguments must be an object")
        required = schema.get("required", [])
        missing = [name for name in required if name not in arguments]
        if missing:
            raise SchemaValidationError(f"{tool_name}: missing required arguments: {', '.join(missing)}")
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            unexpected = sorted(set(arguments) - set(properties))
            if unexpected:
                raise SchemaValidationError(f"{tool_name}: unexpected arguments: {', '.join(unexpected)}")
        for name, value in arguments.items():
            expected = properties.get(name, {}).get("type")
            if expected is None:
                continue
            type_map: dict[str, tuple[type, ...]] = {
                "string": (str,),
                "integer": (int,),
                "number": (int, float),
                "boolean": (bool,),
                "object": (dict,),
                "array": (list, tuple),
            }
            if expected in type_map and not isinstance(value, type_map[expected]):
                raise SchemaValidationError(f"{tool_name}: argument '{name}' must be {expected}")


ToolHandler = Callable[[dict[str, Any]], Any]
