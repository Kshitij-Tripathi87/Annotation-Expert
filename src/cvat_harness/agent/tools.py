"""The agent's whole toolbox. The model can only call these; it cannot do anything else."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .events import EventBus
from .perception import ScreenContext


class ToolError(ValueError):
    pass


@dataclass
class ToolContext:
    harness: Any
    adapter: Any
    bus: EventBus
    screen: ScreenContext
    stop: Any                                   # threading.Event
    undo_stack: list = field(default_factory=list)
    last_run: dict = field(default_factory=dict)
    chunk_gate: Optional[Callable[[dict], str]] = None       # supervised per-chunk approve/reject/stop
    run_states: dict = field(default_factory=dict)           # interrupted annotate runs, keyed by request


@dataclass
class Tool:
    name: str
    risk: str                                   # read | draft | high
    doc: str
    schema: dict
    validate: Callable[[dict, ToolContext], dict]
    run: Callable[[ToolContext, dict], dict]
    frames: Callable[[dict], int] = lambda a: 0
    describe: Callable[[dict], str] = lambda a: ""


def _int(v, name, lo=0):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or v < lo:
        raise ToolError(f"{name} must be an integer >= {lo}")
    return int(v)


# ---- annotate
def _v_annotate(a: dict, ctx: ToolContext) -> dict:
    task = a.get("task_id", ctx.screen.task_id)
    if task is None:
        raise ToolError("which task? say 'task 12' or open one in CVAT")
    n = len(ctx.adapter.get_frames(_int(task, "task_id")))
    if n == 0:
        raise ToolError("that task has no frames")
    if a.get("all_frames"):
        start, end = 0, n - 1
    else:
        s = a.get("start", ctx.screen.frame)
        e = a.get("end", s)
        if s is None:
            raise ToolError("which frames? say 'frames 10 to 40' or 'all frames'")
        start, end = _int(s, "start"), _int(e, "end")
    if end < start:
        start, end = end, start
    start, end = min(start, n - 1), min(end, n - 1)
    classes = a.get("classes") or None
    if classes:
        known = set(ctx.harness.cfg.class_names())
        bad = [c for c in classes if c not in known]
        if bad:
            raise ToolError(f"unknown class {bad[0]!r}; known: {sorted(known)}")
    return {"task_id": int(task), "start": start, "end": end, "classes": classes}


def _r_annotate(ctx: ToolContext, a: dict) -> dict:
    state = ctx.adapter.save_state(a["task_id"])                  # snapshot first, always
    ctx.undo_stack.append((a["task_id"], state))
    ctx.bus.emit("run_started", **a)

    def on_frame(fi, cands):
        ctx.bus.emit("frame", frame=fi, task_id=a["task_id"],
                     shapes=[{"label": c.final_class or c.label, "box": list(c.box), "decision": c.decision,
                              "track": c.track_id, "confidence": round(c.verdict.confidence, 2) if c.verdict else None}
                             for c in cands if c.decision != "reject"],
                     done=fi - a["start"] + 1, total=a["end"] - a["start"] + 1)

    def on_chunk(info):
        ctx.bus.emit("chunk_preview", task_id=a["task_id"], **info)
        return ctx.chunk_gate(info) if ctx.chunk_gate else "approve"

    key = (a["task_id"], a["start"], a["end"], tuple(a["classes"] or []))
    state = ctx.run_states.get(key, {})                      # present only after an interrupted run
    resumed = bool(state.get("done"))
    out = ctx.harness.run_task_chunked(ctx.adapter, a["task_id"], frame_range=(a["start"], a["end"]),
                                       classes=a["classes"], chunk_frames=ctx.harness.cfg.chunk_frames,
                                       on_chunk=on_chunk, on_frame=on_frame, should_stop=ctx.stop.is_set,
                                       state=state)
    if out["metrics"]["stopped_early"]:
        ctx.run_states[key] = state                          # same command resumes at the first unfinished chunk
    else:
        ctx.run_states.pop(key, None)                        # a fresh explicit run starts fresh after completion
    ctx.last_run = {"task_id": a["task_id"], **out["metrics"], "run_id": out["run_id"], "resumed": resumed}
    return ctx.last_run


# ---- review summary
def _v_task(a: dict, ctx: ToolContext) -> dict:
    t = a.get("task_id", ctx.screen.task_id)
    if t is None:
        raise ToolError("which task?")
    return {"task_id": _int(t, "task_id")}


def _r_review(ctx: ToolContext, a: dict) -> dict:
    snap = ctx.adapter.snapshot(a["task_id"])
    flagged = {}
    for fi, (pred, _final) in snap.items():
        n = sum(1 for s in pred if s.get("attributes", {}).get("needs_review"))
        if n:
            flagged[fi] = n
    top = sorted(flagged.items(), key=lambda kv: -kv[1])[:10]
    return {"task_id": a["task_id"], "frames_needing_review": len(flagged),
            "shapes_needing_review": sum(flagged.values()), "worst_frames": top}


# ---- undo
def _v_none(a, ctx):
    return {}


def _r_undo(ctx: ToolContext, a: dict) -> dict:
    if not ctx.undo_stack:
        raise ToolError("nothing to undo in this session")
    task, state = ctx.undo_stack.pop()
    ctx.adapter.restore_state(task, state)
    ctx.bus.emit("undone", task_id=task)
    return {"restored_task": task}


# ---- status / classes
def _r_status(ctx: ToolContext, a: dict) -> dict:
    return {"screen": ctx.screen.to_dict(), "last_run": ctx.last_run or None,
            "undo_depth": len(ctx.undo_stack)}


def _r_classes(ctx: ToolContext, a: dict) -> dict:
    return {"classes": [{"name": c.name, "definition": c.prompt} for c in ctx.harness.cfg.classes]}


def build_tools() -> dict[str, Tool]:
    T = [
        Tool("annotate", "draft",
             "Detect, segment, verify and track objects in a frame range and write DRAFT annotations flagged for review when unsure.",
             {"task_id": "int (optional, defaults to the task on screen)", "start": "int", "end": "int",
              "all_frames": "bool", "classes": "list[str] (optional)"},
             _v_annotate, _r_annotate, frames=lambda a: a["end"] - a["start"] + 1,
             describe=lambda a: f"Annotate task {a['task_id']}, frames {a['start']} to {a['end']}"
                                + (f", classes {a['classes']}" if a.get("classes") else ", all classes")),
        Tool("review_summary", "read", "Count shapes still flagged needs_review.", {"task_id": "int (optional)"},
             _v_task, _r_review),
        Tool("undo_last_run", "draft", "Restore the annotations to how they were before the last run.", {},
             _v_none, _r_undo, describe=lambda a: "Undo the last annotation run"),
        Tool("status", "read", "Say what is on screen and what the last run did.", {}, _v_none, _r_status),
        Tool("list_classes", "read", "List the classes the agent can annotate.", {}, _v_none, _r_classes),
    ]
    return {t.name: t for t in T}
