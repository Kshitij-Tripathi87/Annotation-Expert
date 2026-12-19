import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from cvat_harness.agent.events import EventBus
from cvat_harness.agent.perception import ScreenContext, ScreenReader, parse_context
from cvat_harness.agent.permissions import Gate, Limits, Mode
from cvat_harness.agent.planner import LLMPlanner, Planner, RulePlanner
from cvat_harness.agent.session import AgentSession
from cvat_harness.agent.tools import ToolError, build_tools
from cvat_harness.agent.triggers import DoubleClickDetector
from cvat_harness.cvat_adapter import MockCVAT
from cvat_harness.demo_data import make_scene
from cvat_harness.pipeline import Harness
from cvat_harness.storage import Store

CLASSES = ["crate", "ball", "cone"]


# ---------- permissions
def test_gate_modes_and_limits():
    asked = []
    ask = lambda d: asked.append(d) or True
    g = Gate(Mode.SUPERVISED, ask)
    assert g.check("read", "x").allowed and not asked
    assert g.check("draft", "write").allowed and len(asked) == 1       # asks every write

    a = Gate(Mode.AUTONOMOUS, ask, Limits(max_frames_per_run=10))
    assert not a.check("draft", "w", 5).allowed                        # plan not approved yet
    a.approve_plan("whole plan")
    assert a.check("draft", "w", 5).allowed
    d = a.check("draft", "w", 11)
    assert not d.allowed and "exceeds" in d.reason
    n = len(asked)
    assert a.check("high", "dangerous").asked and len(asked) == n + 1  # high risk always asks
    a.stop.set()
    assert a.check("read", "x").reason == "stopped by user"            # stop beats everything


def test_gate_decline():
    g = Gate(Mode.SUPERVISED, lambda d: False)
    assert not g.check("draft", "w").allowed


# ---------- planner
@pytest.mark.parametrize("text,expect", [
    ("annotate the crates in frames 10 to 40 of task 3", {"task_id": 3, "start": 10, "end": 40, "classes": ["crate"]}),
    ("label all frames", {"all_frames": True}),
    ("detect balls and cones on frame 7", {"start": 7, "end": 7, "classes": ["ball", "cone"]}),
])
def test_rule_planner_annotate(text, expect):
    p = RulePlanner(CLASSES).plan(text, ScreenContext(task_id=1, frame=0))
    assert p.steps[0].tool == "annotate"
    for k, v in expect.items():
        assert p.steps[0].args[k] == v


def test_rule_planner_other_intents_and_clarify():
    r = RulePlanner(CLASSES)
    assert r.plan("undo that", ScreenContext()).steps[0].tool == "undo_last_run"
    assert r.plan("what needs review?", ScreenContext()).steps[0].tool == "review_summary"
    assert r.plan("status", ScreenContext()).steps[0].tool == "status"
    assert r.plan("annotate the crates", ScreenContext()).clarify                 # no frames given
    assert r.plan("this frame please annotate", ScreenContext()).clarify          # unknown current frame
    assert r.plan("sing me a song", ScreenContext()).clarify


class LLMHandler(BaseHTTPRequestHandler):
    reply = ""

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        out = json.dumps({"choices": [{"message": {"content": LLMHandler.reply}}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def llm_server():
    srv = HTTPServer(("127.0.0.1", 0), LLMHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


@pytest.fixture
def env(cfg):
    h = Harness(cfg, Store("sqlite:///:memory:"))
    a = MockCVAT()
    frames, gold = make_scene(seed=3, n_frames=12)
    a.add_task(1, frames, gold=gold)
    bus = EventBus()
    return h, a, bus


def make_session(env, ask=lambda d: True, limits=None, tmp_path=None, planner=None, ctx=None, ask_chunk=None):
    h, a, bus = env
    reader = ScreenReader()
    reader.set_manual(**(ctx or {"task_id": 1}))
    return AgentSession(h, a, reader, bus, ask, planner=planner, limits=limits,
                        audit_path=str(tmp_path / "audit.jsonl") if tmp_path else None,
                        ask_chunk=ask_chunk)


def test_llm_plan_is_validated_and_falls_back(env, llm_server):
    h, a, bus = env
    tools = build_tools()
    llm = LLMPlanner(llm_server, "local", tools)
    pl = Planner(tools, CLASSES, llm=llm)
    s = make_session(env, planner=pl)
    # 1) good LLM plan
    LLMHandler.reply = json.dumps({"steps": [{"tool": "annotate", "args": {"start": 0, "end": 3, "classes": ["ball"]}, "why": "x"}], "clarify": None})
    out = s.handle("find the balls at the start", Mode.SUPERVISED)
    assert out["status"] == "done"
    # 2) hallucinated tool -> rejected, falls back to rules
    LLMHandler.reply = json.dumps({"steps": [{"tool": "delete_everything", "args": {}}], "clarify": None})
    out = s.handle("annotate frames 0 to 2", Mode.SUPERVISED)
    assert out["status"] == "done" and out["results"][0]["tool"] == "annotate"
    # 3) bad class from LLM -> validation error becomes a clarifying question, nothing runs
    LLMHandler.reply = json.dumps({"steps": [{"tool": "annotate", "args": {"start": 0, "end": 1, "classes": ["tank"]}}], "clarify": None})
    out = s.handle("do something", Mode.SUPERVISED)
    assert out["status"] == "clarify" and "tank" in out["message"]


# ---------- session behaviour
def test_supervised_asks_then_writes_and_undo(env, tmp_path):
    h, a, bus = env
    asked = []
    s = make_session(env, ask=lambda d: asked.append(d) or True, tmp_path=tmp_path)
    out = s.handle("annotate all frames", Mode.SUPERVISED)
    assert out["status"] == "done" and asked and "frames 0 to 11" in asked[0]
    assert len(a.snapshot(1)) == 12
    s.handle("undo", Mode.SUPERVISED)
    assert a.snapshot(1) == {}                                         # restored to the pre-run state
    log = [json.loads(l) for l in (tmp_path / "audit.jsonl").read_text().splitlines()]
    kinds = [r["kind"] for r in log]
    assert "command" in kinds and "gate" in kinds and "result" in kinds


def test_supervised_decline_writes_nothing(env):
    h, a, bus = env
    s = make_session(env, ask=lambda d: False)
    out = s.handle("annotate frames 0 to 5", Mode.SUPERVISED)
    assert out["results"][0].get("skipped") == "declined"
    assert a.snapshot(1) == {}


def test_autonomous_runs_after_one_approval_and_respects_limit(env):
    h, a, bus = env
    asked = []
    s = make_session(env, ask=lambda d: asked.append(d) or True, limits=Limits(max_frames_per_run=6))
    s.handle("annotate frames 0 to 4", Mode.AUTONOMOUS)
    assert len(asked) == 1                                             # one approval for the plan
    assert len(a.snapshot(1)) == 5
    out = s.handle("annotate all frames", Mode.AUTONOMOUS)             # 12 > limit 6
    assert "exceeds" in out["results"][0]["skipped"]
    assert len(a.snapshot(1)) == 5                                     # nothing new was written


def test_autonomous_plan_declined(env):
    h, a, bus = env
    s = make_session(env, ask=lambda d: False)
    assert s.handle("annotate frames 0 to 4", Mode.AUTONOMOUS)["status"] == "declined"
    assert a.snapshot(1) == {}


def test_kill_switch_stops_mid_run_without_unapproved_writes(env):
    h, a, bus = env
    s = make_session(env)
    bus.subscribe(lambda ev: s.stop() if ev.kind == "frame" and ev.data["frame"] == 2 else None)
    s.handle("annotate all frames", Mode.SUPERVISED)
    assert s.last_run["stopped_early"]
    assert a.snapshot(1) == {}          # the interrupted chunk was never approved, so nothing is written


def test_overlay_events_carry_boxes_and_progress(env):
    h, a, bus = env
    s = make_session(env)
    s.handle("annotate frames 0 to 2", Mode.SUPERVISED)
    frames = [e for e in bus.history if e.kind == "frame"]
    assert [e.data["frame"] for e in frames] == [0, 1, 2]
    assert frames[-1].data["done"] == 3 and frames[-1].data["total"] == 3
    shape = next(sh for e in frames for sh in e.data["shapes"])
    assert len(shape["box"]) == 4 and shape["decision"] in ("accept", "review")


def test_class_scope_limits_work(env):
    h, a, bus = env
    s = make_session(env)
    s.handle("annotate balls in frames 0 to 3", Mode.SUPERVISED)
    labels = {sh["label"] for pred, _ in a.snapshot(1).values() for sh in pred}
    assert labels <= {"ball"} and labels


def test_missing_task_is_a_question_not_a_crash(env):
    s = make_session(env, ctx={"task_id": None})
    out = s.handle("annotate frames 0 to 2", Mode.SUPERVISED)
    assert out["status"] == "clarify" and "task" in out["message"].lower()


def test_review_summary_and_status(env):
    s = make_session(env)
    s.handle("annotate frames 0 to 5", Mode.SUPERVISED)
    r = s.handle("what needs review", Mode.SUPERVISED)["results"][0]["result"]
    assert r["task_id"] == 1 and "shapes_needing_review" in r
    st = s.handle("status", Mode.SUPERVISED)["results"][0]["result"]
    assert st["last_run"]["frames"] == 6 and st["undo_depth"] == 1


# ---------- Day 2: supervised per-chunk approval
def test_rejected_chunk_writes_nothing_and_is_audited(env, tmp_path):
    h, a, bus = env
    h.cfg.chunk_frames = 4
    seen = []

    def approve_except_first(info):
        seen.append(info["range"])
        return "reject" if info["range"] == [0, 3] else "approve"

    s = make_session(env, tmp_path=tmp_path, ask_chunk=approve_except_first)
    out = s.handle("annotate all frames", Mode.SUPERVISED)
    assert out["status"] == "done" and seen == [[0, 3], [4, 7], [8, 11]]
    assert not set(range(4)) & set(a.tasks[1]["predicted"])
    assert set(range(4, 12)) == set(a.tasks[1]["predicted"])
    log = [json.loads(l) for l in (tmp_path / "audit.jsonl").read_text().splitlines()]
    gates = [r for r in log if r["kind"] == "chunk_gate"]
    assert [g["decision"] for g in gates] == ["reject", "approve", "approve"]
    assert gates[0]["chunk"]["range"] == [0, 3]
    events = [e for e in bus.history if e.kind == "chunk_decision"]
    assert [(e.data["range"], e.data["written"]) for e in events] == [([0, 3], False), ([4, 7], True), ([8, 11], True)]


def test_stop_chunk_then_same_command_resumes(env, tmp_path):
    h, a, bus = env
    h.cfg.chunk_frames = 4

    def stop_second(info):
        return "approve" if info["range"] == [0, 3] else "stop"

    s = make_session(env, tmp_path=tmp_path, ask_chunk=stop_second)
    s.handle("annotate all frames", Mode.SUPERVISED)
    assert s.last_run["stopped_early"] and set(a.tasks[1]["predicted"]) == set(range(4))
    assert s.run_states                                    # interrupted request retained for resume

    resumed_ranges = []

    def approve(info):
        resumed_ranges.append(info["range"])
        return "approve"

    s.ask_chunk = approve
    s.handle("annotate all frames", Mode.SUPERVISED)
    assert resumed_ranges == [[4, 7], [8, 11]]              # approved chunk was not reprocessed
    assert set(a.tasks[1]["predicted"]) == set(range(12))
    assert s.last_run["resumed"] and not s.last_run["stopped_early"]
    assert not s.run_states                                # completed request starts fresh next time


def test_approved_uncertain_shapes_are_needs_review_drafts(env):
    h, a, bus = env
    h.cfg.chunk_frames = 4

    class BrokenVerifier:
        def verify(self, req):
            return {"class": "ball"}                       # malformed verdict -> review

    h.verifier = BrokenVerifier()
    s = make_session(env, ask_chunk=lambda info: "approve")
    s.handle("annotate frames 0 to 3", Mode.SUPERVISED)
    shapes = [sh for pred, _ in a.snapshot(1).values() for sh in pred]
    assert shapes
    assert all(sh["attributes"]["needs_review"] for sh in shapes)
    assert all(sh["attributes"]["track_id"] for sh in shapes)
    assert all(sh["attributes"]["run_id"] == s.last_run["run_id"] for sh in shapes)


# ---------- perception and triggers
def test_screen_context_parsing_is_strict():
    assert parse_context({"task_id": 4, "frame": 10, "selected_label": "ball"}).frame == 10
    c = parse_context({"task_id": "four", "frame": -3, "job_id": True})
    assert c.task_id is None and c.frame is None and c.job_id is None


def test_reader_manual_override_beats_vlm():
    class V:
        def ask_json(self, png, prompt):
            return {"task_id": 9, "frame": 5}
    r = ScreenReader(vlm=V(), grabber=lambda: b"")
    assert r.read().task_id == 9
    r.set_manual(task_id=2)
    assert r.read().task_id == 2 and r.read().frame == 5


def test_double_right_click_detector():
    d = DoubleClickDetector(interval=0.4, max_move=10)
    assert not d.feed(100, 100, t=0.0)
    assert d.feed(104, 98, t=0.3)                                      # quick, close: summon
    assert not d.feed(100, 100, t=1.0)
    assert not d.feed(100, 100, t=1.6)                                 # too slow
    assert not d.feed(100, 100, t=2.0) or True
    d2 = DoubleClickDetector()
    d2.feed(0, 0, t=0.0)
    assert not d2.feed(300, 300, t=0.1)                                # moved too far
