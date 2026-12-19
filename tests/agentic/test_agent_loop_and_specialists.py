"""Agentic core tests: multi-step tool loop, observations, clarification, specialist walls, and budgets."""
from __future__ import annotations

import json
import secrets
import time
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from cvat_harness.cvat_adapter import MockCVAT
from cvat_harness.server.agent_loop import (
    AgentDecision,
    AgentLoop,
    GatewayPlannerBackend,
    RuleBasedPlannerBackend,
)
from cvat_harness.server.app import create_hosted_app
from cvat_harness.server.auth import Principal, TokenAuthenticator
from cvat_harness.server.contracts import ModelRole, Role
from cvat_harness.server.db import Organization, Project, SaaSDatabase
from cvat_harness.server.model_gateway import ModelGateway
from cvat_harness.server.model_registry import ModelArtifact, ModelRegistry
from cvat_harness.server.object_store import LocalObjectStore
from cvat_harness.server.queue import InMemoryWorkQueue
from cvat_harness.server.run_service import build_hosted_service
from cvat_harness.server.secrets import EnvSecretProvider
from cvat_harness.server.specialists import build_default_dispatcher
from cvat_harness.server.tool_dispatcher import SpecialistRole, ToolExecutionContext


def _principal(role: Role = Role.ANNOTATOR, org: str = "org-1", proj: str = "proj-1") -> Principal:
    return Principal("u-1", org, role, frozenset({proj}))


def _ctx(task_id: int | None = 10, job_id: int | None = 20, frame: int | None = 0) -> ToolExecutionContext:
    return ToolExecutionContext(
        organization_id="org-1", project_id="proj-1", run_id="r-1", trace_id="t-1",
        task_id=task_id, job_id=job_id, frame=frame,
    )


def _handlers(task_id: int | None = 10):
    return {
        "get_active_context": lambda _a, c, _p: {"task_id": task_id, "job_id": c.job_id, "frame": c.frame, "source": "api_confirmed"},
        "run_detector": lambda _a, _c, _p: {
            "candidates": [{"label": "crate", "box": [10, 10, 50, 50], "score": 0.9}],
            "unresolved_frames": [],
            "evidence_refs": ["frame:0"],
        },
        "verify_proposal": lambda a, _c, _p: {
            "accepted": len(a.proposals), "review_required": 0, "rejected": 0, "issues": [],
        },
    }


def test_multistep_loop_coordinates_all_three_specialists_with_audit():
    audited = []
    dispatcher = build_default_dispatcher(
        handlers=_handlers(),
        audit_sink=lambda obs, _c, _p: audited.append((obs.tool_name, obs.specialist_role.value, obs.status)),
    )
    loop = AgentLoop(dispatcher, RuleBasedPlannerBackend(), max_steps=6)
    trace = loop.run("Track the crate in frame 0", _ctx(), _principal())
    assert trace.status == "completed"
    assert trace.requires_human_approval is True
    assert [o.tool_name for o in trace.observations] == [
        "get_active_context", "run_detector", "verify_proposal"
    ]
    assert [o.specialist_role for o in trace.observations] == [
        SpecialistRole.CONTEXT_PERCEPTION,
        SpecialistRole.ANNOTATION,
        SpecialistRole.REVIEW_VERIFICATION,
    ]
    assert len(audited) == 3
    assert "Human approval is required" in trace.final_summary


def test_agent_asks_clarification_when_context_missing_or_command_ambiguous():
    dispatcher = build_default_dispatcher(handlers=_handlers(task_id=None))
    loop = AgentLoop(dispatcher, RuleBasedPlannerBackend())
    t1 = loop.run("Track the crate", _ctx(task_id=None), _principal())
    assert t1.status == "clarification_required"
    assert "task/job" in t1.clarification_question

    dispatcher2 = build_default_dispatcher(handlers=_handlers(task_id=10))
    loop2 = AgentLoop(dispatcher2, RuleBasedPlannerBackend())
    t2 = loop2.run("fix", _ctx(task_id=10), _principal())
    assert t2.status == "clarification_required"


def test_llm_cannot_self_approve_write_undo_or_cross_specialist_boundaries():
    dispatcher = build_default_dispatcher(handlers=_handlers())
    ctx = _ctx()
    p = _principal()

    # Human-only tools are strictly blocked for agent callers.
    for forbidden in ("approve_chunk", "write_approved_chunk", "undo_verified_run"):
        obs = dispatcher.dispatch(
            tool_name=forbidden, raw_args={"chunk_index": 0},
            caller_role=SpecialistRole.HUMAN_ONLY, ctx=ctx, principal=p, from_agent=True,
        )
        assert obs.status == "denied"
        assert "human-controlled" in obs.error

    # Cross-specialist invocation denied.
    wrong_role = dispatcher.dispatch(
        tool_name="run_detector",
        raw_args={"task_id": 10, "frame_start": 0, "frame_end": 0},
        caller_role=SpecialistRole.CONTEXT_PERCEPTION,
        ctx=ctx, principal=p, from_agent=True,
    )
    assert wrong_role.status == "denied"
    assert "not permitted" in wrong_role.error

    # Cross-tenant denied.
    cross_org = dispatcher.dispatch(
        tool_name="get_active_context", raw_args={},
        caller_role=SpecialistRole.CONTEXT_PERCEPTION,
        ctx=ctx, principal=_principal(org="org-other"), from_agent=True,
    )
    assert cross_org.status == "denied"


def test_tool_timeout_malformed_output_and_step_budget_handled():
    def slow_handler(_a, _c, _p):
        time.sleep(1.5)
        return {"candidates": []}

    handlers = _handlers()
    handlers["run_detector"] = slow_handler
    dispatcher = build_default_dispatcher(handlers=handlers)
    # Shorten timeout on run_detector for fast test.
    td = dispatcher.get("run_detector")
    from dataclasses import replace
    dispatcher.register(replace(td, timeout_seconds=0.05, max_retries=0))

    timeout_obs = dispatcher.dispatch(
        tool_name="run_detector",
        raw_args={"task_id": 10, "frame_start": 0, "frame_end": 0},
        caller_role=SpecialistRole.ANNOTATION,
        ctx=_ctx(), principal=_principal(),
    )
    assert timeout_obs.status == "timeout"

    # Malformed output caught cleanly.
    handlers["run_detector"] = lambda _a, _c, _p: {"candidates": "not-a-list"}
    dispatcher.register(replace(td, handler=handlers["run_detector"]))
    bad_obs = dispatcher.dispatch(
        tool_name="run_detector",
        raw_args={"task_id": 10, "frame_start": 0, "frame_end": 0},
        caller_role=SpecialistRole.ANNOTATION,
        ctx=_ctx(), principal=_principal(),
    )
    assert bad_obs.status == "invalid_output"

    # Budget exhaustion stops runaway planner.
    class _LoopForever:
        def next_action(self, **kw):
            return AgentDecision(
                kind="tool_call", tool_name="get_active_context",
                specialist_role=SpecialistRole.CONTEXT_PERCEPTION, arguments={},
            )

    bounded = AgentLoop(build_default_dispatcher(handlers=_handlers()), _LoopForever(), max_steps=3)
    res = bounded.run("keep checking", _ctx(), _principal())
    assert res.status == "budget_exhausted"
    assert res.steps_executed == 3


def test_gateway_planner_receives_observations_and_agent_api_endpoint(tmp_path: Path):
    seen_prompts: list[str] = []

    def mock_llm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        seen_prompts.append(body["messages"][1]["content"])
        if len(seen_prompts) == 1:
            decision = {
                "kind": "tool_call",
                "tool_name": "get_active_context",
                "specialist_role": "context_perception",
                "arguments": {},
                "rationale": "check context first",
            }
        else:
            assert "get_active_context" in seen_prompts[-1]
            decision = {
                "kind": "final",
                "final_summary": "Context confirmed; ready for review.",
            }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(decision)}}]})

    mreg = ModelRegistry()
    mreg.register(
        ModelArtifact(
            model_id="planner-llm", version="v1", role=ModelRole.PLANNER_LLM,
            sha256_digest="c" * 64, architecture="llm", modality="text",
            license="Apache-2.0", provenance="mock", endpoint_url="https://internal.example/llm/v1",
        )
    )
    gw = ModelGateway(mreg, transport=httpx.MockTransport(mock_llm))
    dispatcher = build_default_dispatcher(handlers=_handlers())
    loop = AgentLoop(dispatcher, GatewayPlannerBackend(gw))

    db = SaaSDatabase(f"sqlite:///{tmp_path / 'agent_api.db'}")
    db.create_all()
    with db.Session.begin() as s:
        s.add(Organization(id="org-1", name="Org 1"))
        s.add(Project(id="proj-1", organization_id="org-1", name="Proj 1"))
    tok = secrets.token_urlsafe(32)
    auth = TokenAuthenticator()
    auth.register(tok, _principal())
    svc = build_hosted_service(
        db=db, auth=auth, queue=InMemoryWorkQueue(), object_store=LocalObjectStore(tmp_path / "obj"),
        model_registry=mreg, secrets=EnvSecretProvider({}), adapter=MockCVAT(),
        model_gateway=gw, dispatcher=dispatcher, agent_loop=loop,
    )
    client = TestClient(create_hosted_app(svc))
    h = {"Authorization": f"Bearer {tok}"}

    tools = client.get("/v1/agent/tools", headers=h).json()["tools"]
    tool_names = {t["name"] for t in tools}
    assert "run_detector" in tool_names
    assert "write_approved_chunk" not in tool_names  # hidden from LLM!

    res = client.post(
        "/v1/agent/run",
        headers=h,
        json={"project_id": "proj-1", "goal": "Inspect frame 0", "task_id": 10, "job_id": 20, "frame": 0},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "completed"
    assert len(seen_prompts) == 2
    assert body["observations"][0]["tool_name"] == "get_active_context"
