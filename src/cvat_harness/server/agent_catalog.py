"""Declarative, environment-aware catalogue for portable CVAT-HARNESS agents.

Agent definitions describe capabilities, model dependencies, and allowed compute/read tools.
They do not grant CVAT mutation authority. Approval, writeback and undo remain separate human
services and are rejected at catalogue registration time.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable

from .contracts import CLOSED_TOOL_REGISTRY, ModelRole, ToolCategory


class ExecutionEnvironment(str, Enum):
    CLOUD = "cloud"
    LOCAL_RUNNER = "local_runner"
    ON_PREM = "on_prem"
    DISCONNECTED = "disconnected"


class AgentAvailability(str, Enum):
    READY = "ready"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class RuntimeProfile:
    """A verified runtime inventory, not a claim based on model-generated text."""

    environment: ExecutionEnvironment
    installed_capabilities: frozenset[str] = field(default_factory=frozenset)
    installed_model_roles: frozenset[ModelRole] = field(default_factory=frozenset)
    installed_backends: frozenset[str] = field(default_factory=frozenset)
    available_vram_mb: int = 0
    available_ram_mb: int = 0
    cpu_cores: int = 1
    gpu_available: bool = False
    vlm_enabled: bool = False
    network_available: bool = True
    policy_bundle_verified: bool = False
    agent_bundle_verified: bool = False


@dataclass(frozen=True)
class AgentDefinition:
    agent_id: str
    version: str
    display_name: str
    purpose: str
    required_capabilities: frozenset[str] = field(default_factory=frozenset)
    optional_capabilities: frozenset[str] = field(default_factory=frozenset)
    required_model_roles: frozenset[ModelRole] = field(default_factory=frozenset)
    optional_model_roles: frozenset[ModelRole] = field(default_factory=frozenset)
    allowed_tools: tuple[str, ...] = ()
    requires_vlm: bool = False
    vlm_enhances: bool = False
    requires_network: bool = False
    enabled: bool = True


@dataclass(frozen=True)
class AgentResolution:
    agent_id: str
    version: str
    availability: AgentAvailability
    enabled_capabilities: tuple[str, ...]
    missing_capabilities: tuple[str, ...]
    missing_model_roles: tuple[str, ...]
    degraded_reasons: tuple[str, ...]
    allowed_tools: tuple[str, ...]
    execution_environment: ExecutionEnvironment


class AgentCatalogError(ValueError):
    """Invalid, unsafe or duplicate agent definition."""


# Only compute/read functions may be delegated to specialists.
# Human approvals, writes and undo are deliberately not agent capabilities.
_FORBIDDEN_TOOL_CATEGORIES = {
    ToolCategory.APPROVE,
    ToolCategory.WRITE,
    ToolCategory.UNDO,
}


def _agent(
    agent_id: str,
    display_name: str,
    purpose: str,
    *,
    required: Iterable[str] = (),
    optional: Iterable[str] = (),
    required_models: Iterable[ModelRole] = (),
    optional_models: Iterable[ModelRole] = (),
    tools: Iterable[str] = (),
    requires_vlm: bool = False,
    vlm_enhances: bool = False,
    requires_network: bool = False,
) -> AgentDefinition:
    return AgentDefinition(
        agent_id=agent_id,
        version="1.0.0",
        display_name=display_name,
        purpose=purpose,
        required_capabilities=frozenset(required),
        optional_capabilities=frozenset(optional),
        required_model_roles=frozenset(required_models),
        optional_model_roles=frozenset(optional_models),
        allowed_tools=tuple(tools),
        requires_vlm=requires_vlm,
        vlm_enhances=vlm_enhances,
        requires_network=requires_network,
    )


DEFAULT_AGENTS: tuple[AgentDefinition, ...] = (
    _agent(
        "mission_orchestrator",
        "Mission Orchestrator",
        "Plan bounded workflows, route work to specialists and recover from failure.",
        required=("workflow.plan", "workflow.checkpoint", "workflow.policy"),
        optional=("voice.intent", "scene.grounding"),
        optional_models=(ModelRole.PLANNER_LLM,),
        tools=("get_active_context", "list_authorized_jobs", "get_run_status", "resolve_command", "plan_inspection"),
    ),
    _agent(
        "voice_intent",
        "Voice and Intent",
        "Transcribe multilingual speech and convert confirmed instructions into typed intent.",
        required=("voice.capture", "voice.transcription"),
        optional=("voice.synthesis", "voice.streaming", "voice.intent"),
        optional_models=(ModelRole.SPEECH_ASR, ModelRole.SPEECH_TTS, ModelRole.PLANNER_LLM),
        tools=("resolve_command", "get_active_context", "list_authorized_jobs"),
    ),
    _agent(
        "cvat_context",
        "CVAT Context",
        "Resolve authorized tasks, jobs, frame bounds, labels and existing annotations.",
        required=("cvat.read_context", "cvat.read_frames", "cvat.read_labels"),
        optional=("cvat.read_tracks",),
        tools=("get_active_context", "list_authorized_jobs", "get_frame", "get_project_guidelines", "get_run_status"),
    ),
    _agent(
        "scene_grounding",
        "Scene and Visual Grounding",
        "Ground natural visual references against a frame and return candidate regions with evidence.",
        required=("vision.frame_context",),
        optional=("vision.vlm_grounding",),
        optional_models=(ModelRole.CONTEXT_VLM,),
        tools=("get_frame", "get_active_context"),
        vlm_enhances=True,
    ),
    _agent(
        "vision_segmenter",
        "Vision Segmentation",
        "Generate promptable instance masks for images or video frames.",
        required=("vision.segment_image", "geometry.mask"),
        optional=("vision.sam3.1_image", "vision.lightweight_segmenter", "vision.prompt_refinement"),
        optional_models=(ModelRole.SEGMENTER, ModelRole.DETECTOR),
        tools=("get_frame", "run_detector", "run_segmenter"),
    ),
    _agent(
        "video_tracker",
        "Video Tracking",
        "Propagate object identities and masks across frames with explicit occlusion gaps.",
        required=("tracking.propagate", "tracking.checkpoint"),
        optional=("tracking.sam3.1_multiplex", "tracking.pixel", "tracking.optical_flow"),
        optional_models=(ModelRole.SEGMENTER, ModelRole.EMBEDDER),
        tools=("get_frame", "track_sequence", "run_segmenter"),
    ),
    _agent(
        "geometry_composer",
        "Geometry and Annotation Composer",
        "Convert masks to CVAT-ready masks, polygons and boxes without losing topology.",
        required=("geometry.mask", "geometry.polygon", "geometry.validate"),
        optional=("geometry.simplify",),
        tools=("get_frame",),
    ),
    _agent(
        "annotation_verifier",
        "Annotation Verification",
        "Check geometry, label membership, temporal continuity and uncertainty.",
        required=("qa.geometry", "qa.temporal", "qa.label_schema"),
        optional=("qa.vlm_review",),
        optional_models=(ModelRole.VERIFIER_VLM,),
        tools=("verify_proposal", "get_project_guidelines", "get_frame"),
        vlm_enhances=True,
    ),
    _agent(
        "project_memory",
        "Project Memory",
        "Retrieve only approved project-scoped exemplars and guidelines.",
        required=("memory.project_scope", "memory.approved_only"),
        optional=("memory.vector_search",),
        optional_models=(ModelRole.EMBEDDER,),
        tools=("get_project_guidelines",),
    ),
    _agent(
        "review_evidence",
        "Review and Evidence",
        "Prepare review chunks, evidence manifests and uncertainty explanations.",
        required=("review.preview", "evidence.digest", "evidence.publish"),
        optional=("review.multimodal_summary",),
        optional_models=(ModelRole.VERIFIER_VLM,),
        tools=("preview_chunk", "get_run_status", "readback_write"),
        vlm_enhances=True,
    ),
)


class AgentCatalog:
    """Immutable-version registry with environment-aware capability resolution."""

    def __init__(self, definitions: Iterable[AgentDefinition] = DEFAULT_AGENTS):
        self._definitions: dict[tuple[str, str], AgentDefinition] = {}
        for definition in definitions:
            self.register(definition)

    @staticmethod
    def _validate(definition: AgentDefinition) -> None:
        if not definition.agent_id or not definition.version:
            raise AgentCatalogError("agent_id and version are required")
        if not definition.required_capabilities:
            raise AgentCatalogError(f"{definition.agent_id} must declare required capabilities")
        if definition.requires_vlm and definition.vlm_enhances:
            raise AgentCatalogError("an agent cannot both require VLM and mark VLM as optional")
        for tool_name in definition.allowed_tools:
            tool = CLOSED_TOOL_REGISTRY.get(tool_name)
            if tool is None:
                raise AgentCatalogError(
                    f"{definition.agent_id} references unknown internal tool {tool_name!r}"
                )
            if tool.category in _FORBIDDEN_TOOL_CATEGORIES or tool.requires_approval:
                raise AgentCatalogError(
                    f"{definition.agent_id} cannot own human-only tool {tool_name!r}"
                )

    def register(self, definition: AgentDefinition) -> None:
        self._validate(definition)
        key = (definition.agent_id, definition.version)
        if key in self._definitions:
            raise AgentCatalogError(
                f"Agent {definition.agent_id}:{definition.version} is already registered"
            )
        self._definitions[key] = definition

    def get(self, agent_id: str, version: str | None = None) -> AgentDefinition:
        matches = [
            value for (candidate_id, _), value in self._definitions.items()
            if candidate_id == agent_id and (version is None or value.version == version)
        ]
        if not matches:
            raise KeyError(f"Unknown agent {agent_id!r}")
        if version is None:
            matches.sort(key=lambda item: item.version, reverse=True)
        return matches[0]

    def list(self) -> tuple[AgentDefinition, ...]:
        return tuple(sorted(self._definitions.values(), key=lambda item: item.agent_id))

    def verify_bundle_catalog(self, path: str | Path) -> None:
        """Ensure the signed catalogue asset describes this exact agent-capability code build."""
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise AgentCatalogError("Signed agent catalogue asset is missing or malformed") from None
        expected_ids = sorted({agent.agent_id for agent in self._definitions.values()})
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != 1
            or payload.get("catalog_version") != "1.0.0"
            or payload.get("agent_ids") != expected_ids
        ):
            raise AgentCatalogError(
                "Signed agent catalogue does not match the installed agent capability definitions"
            )

    def resolve(self, agent_id: str, profile: RuntimeProfile, *, version: str | None = None) -> AgentResolution:
        definition = self.get(agent_id, version)
        missing_capabilities = sorted(
            definition.required_capabilities - profile.installed_capabilities
        )
        missing_models = sorted(
            role.value for role in definition.required_model_roles - profile.installed_model_roles
        )
        reasons: list[str] = []

        if not profile.agent_bundle_verified:
            reasons.append("Agent bundle signature/manifest has not been verified.")
        if not profile.policy_bundle_verified:
            reasons.append("Local policy bundle is missing or not verified.")
        if definition.requires_network and not profile.network_available:
            reasons.append("This agent requires a network connection.")
        if definition.requires_vlm and not profile.vlm_enabled:
            reasons.append("This agent requires a VLM, but VLM execution is disabled.")
        if definition.vlm_enhances and not profile.vlm_enabled:
            reasons.append("VLM is unavailable; visual-language grounding/review is disabled.")
        if profile.available_vram_mb < 0 or profile.available_ram_mb < 0 or profile.cpu_cores < 1:
            reasons.append("Hardware inventory is invalid.")

        optional_missing = sorted(
            definition.optional_capabilities - profile.installed_capabilities
        )
        optional_models_missing = sorted(
            role.value for role in definition.optional_model_roles - profile.installed_model_roles
        )
        if optional_missing:
            reasons.append("Optional capabilities unavailable: " + ", ".join(optional_missing))
        if optional_models_missing:
            reasons.append("Optional model roles unavailable: " + ", ".join(optional_models_missing))

        security_gate_failed = not profile.agent_bundle_verified or not profile.policy_bundle_verified
        hard_requirements_missing = bool(
            missing_capabilities
            or missing_models
            or (definition.requires_vlm and not profile.vlm_enabled)
            or (definition.requires_network and not profile.network_available)
            or profile.available_vram_mb < 0
            or profile.available_ram_mb < 0
            or profile.cpu_cores < 1
        )
        if security_gate_failed or hard_requirements_missing:
            availability = AgentAvailability.UNAVAILABLE
        elif reasons:
            availability = AgentAvailability.DEGRADED
        else:
            availability = AgentAvailability.READY

        # Do not publish tool access for an agent whose required capabilities or signed
        # runtime/policy have not passed admission. Optional degradation remains usable.
        installed_tools = (
            tuple(name for name in definition.allowed_tools if name in CLOSED_TOOL_REGISTRY)
            if availability != AgentAvailability.UNAVAILABLE
            else ()
        )
        return AgentResolution(
            agent_id=definition.agent_id,
            version=definition.version,
            availability=availability,
            enabled_capabilities=tuple(sorted(definition.required_capabilities & profile.installed_capabilities))
                + tuple(sorted(definition.optional_capabilities & profile.installed_capabilities)),
            missing_capabilities=tuple(missing_capabilities),
            missing_model_roles=tuple(missing_models),
            degraded_reasons=tuple(reasons),
            allowed_tools=installed_tools,
            execution_environment=profile.environment,
        )

    def resolve_all(self, profile: RuntimeProfile) -> tuple[AgentResolution, ...]:
        return tuple(self.resolve(agent.agent_id, profile, version=agent.version) for agent in self.list())
