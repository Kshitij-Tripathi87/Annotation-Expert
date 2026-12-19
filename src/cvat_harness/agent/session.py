"""One agent session: perceive, plan, gate, act, report. Everything is logged and undoable."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from .events import EventBus
from .permissions import Gate, Limits, Mode
from .perception import ScreenReader
from .planner import Planner
from .tools import ToolContext, ToolError, build_tools


class AgentSession:
    def __init__(self, harness, adapter, reader: ScreenReader, bus: EventBus, ask: Callable[[str], bool],
                 planner: Optional[Planner] = None, limits: Limits | None = None,
                 audit_path: str | None = None, mode: Mode = Mode.SUPERVISED,
                 ask_chunk: Optional[Callable[[dict], str]] = None):
        self.harness, self.adapter, self.reader, self.bus, self.ask = harness, adapter, reader, bus, ask
        self.ask_chunk = ask_chunk
        self.tools = build_tools()
        self.limits = limits or Limits()
        self.planner = planner or Planner(self.tools, harness.cfg.class_names(), max_steps=self.limits.max_steps)
        self.stop_event = threading.Event()
        self.mode = mode
        self.audit_path = Path(audit_path) if audit_path else None
        self.undo_stack: list = []
        self.last_run: dict = {}
        self.run_states: dict = {}                          # interrupted runs resumable by the same command
        self._lock = threading.Lock()

    # ---- controls
    def stop(self) -> None:
        self.stop_event.set()
        self.bus.emit("stopping")

    def set_mode(self, mode: Mode) -> None:
        self.mode = mode
        self.bus.emit("mode", mode=mode.value)

    def _audit(self, **rec) -> None:
        rec["ts"] = time.time()
        if self.audit_path:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_path.open("a") as f:
                f.write(json.dumps(rec, default=str) + "\n")

    # ---- per-chunk write approval
    @staticmethod
    def _chunk_question(info: dict) -> str:
        a, b = info["range"]
        review = info["decisions"].get("review", 0)
        return (f"Write draft box tracks for frames {a} to {b}? {info['frames']} frames, "
                f"{len(info['tracks'])} tracks, {review} candidates need review. Reject writes nothing.")

    def _chunk_gate(self, info: dict, mode: Mode) -> str:
        if self.stop_event.is_set():
            decision = "stop"                              # an unapproved partial chunk writes nothing
        elif mode is Mode.AUTONOMOUS:
            decision = "approve"                           # the whole bounded plan was approved already
        elif self.ask_chunk:
            decision = str(self.ask_chunk(info))
        else:
            decision = "approve" if self.ask(self._chunk_question(info)) else "reject"
        if self.stop_event.is_set():
            decision = "stop"                              # Stop clicked while the approval was open
        if decision not in {"approve", "reject", "stop"}:
            raise ValueError(f"chunk approval must return approve/reject/stop, got {decision!r}")
        self._audit(kind="chunk_gate", mode=mode.value, decision=decision, chunk=info)
        self.bus.emit("chunk_decision", range=info["range"], decision=decision,
                      written=decision == "approve")
        return decision

    # ---- main entry: one command in, one result out
    def handle(self, text: str, mode: Optional[Mode] = None) -> dict:
        with self._lock:                                   # one command at a time
            self.stop_event.clear()
            mode = mode or self.mode
            self.bus.emit("heard", text=text, mode=mode.value)
            screen = self.reader.read()
            self.bus.emit("context", **screen.to_dict())
            tctx = ToolContext(self.harness, self.adapter, self.bus, screen, self.stop_event,
                               self.undo_stack, self.last_run,
                               chunk_gate=lambda info: self._chunk_gate(info, mode),
                               run_states=self.run_states)
            plan = self.planner.plan(text, screen, tctx)
            self._audit(kind="command", text=text, mode=mode.value, screen=screen.to_dict(),
                        planner=plan.planner, clarify=plan.clarify,
                        steps=[{"tool": s.tool, "args": s.args} for s in plan.steps])
            if plan.clarify or not plan.steps:
                self.bus.emit("say", text=plan.clarify or "I did not understand that.")
                return {"status": "clarify", "message": plan.clarify}
            self.bus.emit("plan", steps=[{"tool": s.tool, "args": s.args, "why": s.why,
                                          "describe": self.tools[s.tool].describe(s.args) or s.tool}
                                         for s in plan.steps])
            gate = Gate(mode, self.ask, self.limits, self.stop_event)
            writes = [s for s in plan.steps if self.tools[s.tool].risk != "read"]
            if mode is Mode.AUTONOMOUS and writes:
                desc = "Run on my own, within limits: " + "; ".join(
                    self.tools[s.tool].describe(s.args) for s in writes)
                if not gate.approve_plan(desc):
                    self.bus.emit("say", text="Okay, I will not run autonomously.")
                    self._audit(kind="plan_declined")
                    return {"status": "declined"}
            results = []
            for s in plan.steps:
                tool = self.tools[s.tool]
                d = gate.check(tool.risk, tool.describe(s.args) or tool.name, tool.frames(s.args))
                self._audit(kind="gate", tool=s.tool, args=s.args, allowed=d.allowed, reason=d.reason, asked=d.asked)
                self.bus.emit("gate", tool=s.tool, allowed=d.allowed, reason=d.reason)
                if not d.allowed:
                    self.bus.emit("say", text=f"Skipped {s.tool}: {d.reason}.")
                    results.append({"tool": s.tool, "skipped": d.reason})
                    if d.reason == "stopped by user":
                        break
                    continue
                try:
                    out = tool.run(tctx, s.args)
                except Exception as e:
                    self._audit(kind="error", tool=s.tool, error=repr(e))
                    self.bus.emit("error", tool=s.tool, message=str(e))
                    results.append({"tool": s.tool, "error": str(e)})
                    break
                self.last_run = tctx.last_run
                self._audit(kind="result", tool=s.tool, result=out)
                self.bus.emit("result", tool=s.tool, result=out)
                results.append({"tool": s.tool, "result": out})
            self.bus.emit("done", results=results)
            return {"status": "done", "results": results}
