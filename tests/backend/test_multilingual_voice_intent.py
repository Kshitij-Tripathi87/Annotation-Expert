from __future__ import annotations

from types import SimpleNamespace

import pytest

from cvat_harness.server.contracts import ModelRole, RunCreateRequest
from cvat_harness.server.db import CvatJobRecord, SaaSDatabase
from cvat_harness.server.orchestrator import Orchestrator


class FakePlannerGateway:
    def __init__(self, data):
        self.data = data
        self.last_messages = None

    def chat_json(self, role, organization_id, messages, *, trace_id):
        assert role == ModelRole.PLANNER_LLM
        assert organization_id == "org-1"
        self.last_messages = messages
        return SimpleNamespace(
            data=self.data,
            model_id="multilingual-planner",
            model_version="test-version",
            provenance="real_remote",
        )


def make_orchestrator(tmp_path, planner):
    db = SaaSDatabase(f"sqlite:///{tmp_path / 'voice-intent.db'}")
    db.create_all()
    with db.Session.begin() as session:
        session.add(CvatJobRecord(
            organization_id="org-1",
            project_id="project-1",
            task_id=10,
            job_id=20,
            display_name="QA job",
            frame_start=0,
            frame_end=120,
            enabled=True,
        ))
    orchestrator = Orchestrator.__new__(Orchestrator)
    orchestrator.db = db
    orchestrator.model_gateway = planner
    return orchestrator


def make_request(command):
    return RunCreateRequest(
        project_id="project-1",
        task_id=10,
        job_id=20,
        frame_start=4,
        frame_end=4,
        command_text=command,
        idempotency_key="voice-intent-test-0001",
    )


def test_multilingual_planner_extracts_frame_range_without_english_translation(tmp_path):
    planner = FakePlannerGateway({
        "action": "annotate_range",
        "summary": "இந்த வாகனத்தை 10 முதல் 50 வரை annotate செய்கிறேன்.",
        "scope_kind": "frame_range",
        "frame_start": 10,
        "frame_end": 50,
    })
    orchestrator = make_orchestrator(tmp_path, planner)

    plan = orchestrator.build_plan(
        organization_id="org-1",
        req=make_request("இந்த வாகனத்தை frame 10 முதல் 50 வரை annotate செய்"),
        trace_id="trace-1",
    )

    assert plan.frame_start == 10
    assert plan.frame_end == 50
    assert plan.scope_kind == "frame_range"
    assert plan.summary.startswith("இந்த வாகனத்தை")
    assert plan.provenance == "real_remote"
    assert "Authorized job range: (0, 120)" in planner.last_messages[1]["content"]


def test_multilingual_planner_cannot_expand_outside_authorized_job(tmp_path):
    planner = FakePlannerGateway({
        "action": "annotate_range",
        "summary": "Out of range",
        "scope_kind": "frame_range",
        "frame_start": 10,
        "frame_end": 500,
    })
    orchestrator = make_orchestrator(tmp_path, planner)

    with pytest.raises(ValueError, match="outside authorized job range"):
        orchestrator.build_plan(
            organization_id="org-1",
            req=make_request("frame 10 to 500 annotate"),
            trace_id="trace-2",
        )


def test_deterministic_fallback_refuses_unconfigured_multilingual_intent(tmp_path):
    orchestrator = make_orchestrator(tmp_path, None)

    with pytest.raises(ValueError, match="No approved multilingual planner"):
        orchestrator.build_plan(
            organization_id="org-1",
            req=make_request("இந்த வாகனத்தை track செய்"),
            trace_id="trace-3",
        )
