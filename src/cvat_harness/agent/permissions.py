"""Two ways to run, plus guardrails that hold in both.

SUPERVISED: the agent asks before every step that writes, and you can pause or stop at any time.
AUTONOMOUS: you approve once; the agent runs the plan without asking again, but only inside the limits.
Reads are always allowed. 'high' risk steps always ask, in any mode. Stop always wins.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


class Mode(str, Enum):
    SUPERVISED = "supervised"
    AUTONOMOUS = "autonomous"


@dataclass
class Limits:
    max_frames_per_run: int = 300
    max_steps: int = 6
    autonomous_risks: frozenset = field(default_factory=lambda: frozenset({"read", "draft"}))


@dataclass
class Decision:
    allowed: bool
    reason: str
    asked: bool = False


class Gate:
    def __init__(self, mode: Mode, ask: Callable[[str], bool], limits: Limits | None = None,
                 stop_event: threading.Event | None = None):
        self.mode, self.ask = mode, ask
        self.limits = limits or Limits()
        self.stop = stop_event or threading.Event()
        self.plan_approved = False

    def approve_plan(self, description: str) -> bool:
        """Autonomous mode: one up-front approval for the whole plan."""
        self.plan_approved = bool(self.ask(description))
        return self.plan_approved

    def check(self, tool_risk: str, description: str, n_frames: int = 0) -> Decision:
        if self.stop.is_set():
            return Decision(False, "stopped by user")
        if tool_risk == "read":
            return Decision(True, "read-only")
        if tool_risk == "high":
            ok = bool(self.ask("HIGH RISK: " + description))
            return Decision(ok, "approved" if ok else "declined", asked=True)
        # draft-level writes
        if self.mode is Mode.SUPERVISED:
            ok = bool(self.ask(description))
            return Decision(ok, "approved" if ok else "declined", asked=True)
        if not self.plan_approved:
            return Decision(False, "autonomous plan was not approved")
        if tool_risk not in self.limits.autonomous_risks:
            return Decision(False, f"risk '{tool_risk}' not allowed autonomously")
        if n_frames > self.limits.max_frames_per_run:
            return Decision(False, f"{n_frames} frames exceeds the autonomous limit of "
                                   f"{self.limits.max_frames_per_run}; narrow the range or switch to supervised")
        return Decision(True, "within autonomous limits")
