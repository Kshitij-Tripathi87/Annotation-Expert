from __future__ import annotations

import pytest

from cvat_harness.server.agent_catalog import (
    AgentAvailability,
    AgentCatalog,
    AgentCatalogError,
    AgentDefinition,
    ExecutionEnvironment,
    RuntimeProfile,
)
from cvat_harness.server.contracts import ModelRole


def verified_profile(**updates):
    values = {
        "environment": ExecutionEnvironment.LOCAL_RUNNER,
        "installed_capabilities": frozenset({
            "vision.frame_context",
            "vision.segment_image",
            "geometry.mask",
            "geometry.polygon",
            "geometry.validate",
            "tracking.propagate",
            "tracking.checkpoint",
            "qa.geometry",
            "qa.temporal",
            "qa.label_schema",
            "workflow.plan",
            "workflow.checkpoint",
            "workflow.policy",
            "vision.lightweight_segmenter",
            "tracking.pixel",
            "voice.capture",
            "voice.transcription",
            "cvat.read_context",
            "cvat.read_frames",
            "cvat.read_labels",
            "memory.project_scope",
            "memory.approved_only",
            "review.preview",
            "evidence.digest",
            "evidence.publish",
        }),
        "installed_model_roles": frozenset({ModelRole.SEGMENTER}),
        "installed_backends": frozenset({"pixel_tracker", "lightweight_segmenter"}),
        "available_vram_mb": 0,
        "available_ram_mb": 16_000,
        "cpu_cores": 8,
        "gpu_available": False,
        "vlm_enabled": False,
        "network_available": False,
        "policy_bundle_verified": True,
        "agent_bundle_verified": True,
    }
    values.update(updates)
    return RuntimeProfile(**values)


def test_default_catalogue_declares_all_specialist_agents():
    catalog = AgentCatalog()
    ids = {agent.agent_id for agent in catalog.list()}
    assert ids == {
        "mission_orchestrator",
        "voice_intent",
        "cvat_context",
        "scene_grounding",
        "vision_segmenter",
        "video_tracker",
        "geometry_composer",
        "annotation_verifier",
        "project_memory",
        "review_evidence",
    }


def test_local_no_vlm_profile_keeps_deterministic_vision_agents_available():
    catalog = AgentCatalog()
    profile = verified_profile()

    segmenter = catalog.resolve("vision_segmenter", profile)
    tracker = catalog.resolve("video_tracker", profile)
    geometry = catalog.resolve("geometry_composer", profile)
    verifier = catalog.resolve("annotation_verifier", profile)
    grounding = catalog.resolve("scene_grounding", profile)

    assert segmenter.availability == AgentAvailability.DEGRADED
    assert tracker.availability == AgentAvailability.DEGRADED
    assert geometry.availability == AgentAvailability.DEGRADED
    assert verifier.availability == AgentAvailability.DEGRADED
    assert segmenter.allowed_tools
    assert tracker.allowed_tools
    assert geometry.allowed_tools
    assert verifier.allowed_tools
    assert grounding.availability == AgentAvailability.DEGRADED
    assert "vision.vlm_grounding" in " ".join(grounding.degraded_reasons)
    assert "vision_segmenter" not in {tool for tool in grounding.allowed_tools}


def test_missing_optional_planner_does_not_disable_orchestrator():
    resolution = AgentCatalog().resolve("mission_orchestrator", verified_profile())
    assert resolution.availability == AgentAvailability.DEGRADED
    assert resolution.allowed_tools
    assert "planner_llm" in " ".join(resolution.degraded_reasons)


def test_missing_required_capability_disables_agent_and_hides_tools():
    profile = verified_profile(
        installed_capabilities=frozenset({"geometry.mask"}),
    )
    resolution = AgentCatalog().resolve("video_tracker", profile)
    assert resolution.availability == AgentAvailability.UNAVAILABLE
    assert resolution.missing_capabilities
    assert resolution.allowed_tools == ()


@pytest.mark.parametrize("field", ["agent_bundle_verified", "policy_bundle_verified"])
def test_unverified_agent_or_policy_bundle_blocks_tool_access(field):
    resolution = AgentCatalog().resolve(
        "vision_segmenter",
        verified_profile(**{field: False}),
    )
    assert resolution.availability == AgentAvailability.UNAVAILABLE
    assert resolution.allowed_tools == ()


def test_vlm_required_agent_is_unavailable_when_vlm_is_disabled():
    definition = AgentDefinition(
        agent_id="required-vlm",
        version="1.0.0",
        display_name="Required VLM",
        purpose="Test VLM hard dependency",
        required_capabilities=frozenset({"vision.frame_context"}),
        allowed_tools=("get_frame",),
        requires_vlm=True,
    )
    catalog = AgentCatalog([definition])
    result = catalog.resolve("required-vlm", verified_profile())
    assert result.availability == AgentAvailability.UNAVAILABLE
    assert any("requires a VLM" in item for item in result.degraded_reasons)


@pytest.mark.parametrize("tool_name", ["approve_chunk", "write_approved_chunk", "undo_verified_run"])
def test_catalogue_rejects_human_mutation_tools(tool_name):
    definition = AgentDefinition(
        agent_id="unsafe-agent",
        version="1.0.0",
        display_name="Unsafe",
        purpose="Must not own human operations",
        required_capabilities=frozenset({"workflow.plan"}),
        allowed_tools=(tool_name,),
    )
    with pytest.raises(AgentCatalogError, match="human-only"):
        AgentCatalog([definition])


def test_catalogue_rejects_unknown_tool_and_duplicate_version():
    definition = AgentDefinition(
        agent_id="test-agent",
        version="1.0.0",
        display_name="Test",
        purpose="Catalogue validation",
        required_capabilities=frozenset({"workflow.plan"}),
        allowed_tools=("tool_not_registered",),
    )
    with pytest.raises(AgentCatalogError, match="unknown internal tool"):
        AgentCatalog([definition])

    safe = AgentDefinition(
        agent_id="safe-agent",
        version="1.0.0",
        display_name="Safe",
        purpose="Duplicate validation",
        required_capabilities=frozenset({"workflow.plan"}),
        allowed_tools=("get_active_context",),
    )
    with pytest.raises(AgentCatalogError, match="already registered"):
        AgentCatalog([safe, safe])


def test_model_roles_are_declared_as_optional_or_required_not_implicit():
    definition = AgentCatalog().get("voice_intent")
    assert ModelRole.SPEECH_ASR in definition.optional_model_roles
    assert ModelRole.SPEECH_TTS in definition.optional_model_roles
    assert not definition.required_model_roles


def test_signed_catalogue_asset_matches_installed_agent_definitions():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    AgentCatalog().verify_bundle_catalog(root / "bundles" / "agent-catalogue.v1.json")
