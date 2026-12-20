"""Multi-step local Vision + Tool-Calling + Computer-Use Supervisor (ReAct loop).

Cycle per step:
    capture screenshot + windows -> LocalVisionBrain.decide() ->
    classify risk -> gate sensitive/unapproved actions ->
    execute real tool via ComputerUseEngine / screen_proposer ->
    verify pixel/UIA change -> record receipt in SQLite memory -> repeat or finish.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from ..agent.screen_proposer import propose_salient_regions
from ..datasets.validators import inspect_and_normalize_thermal
from .computer_use import ActionResult, ComputerUseEngine, UiElement, classify_action_risk
from .memory_store import LocalMemoryStore
from .vision_brain import LocalBrainDecision, LocalBrainUnavailableError, LocalVisionBrain


@dataclass(frozen=True)
class LocalAgentStep:
    step_index: int
    decision: dict[str, Any]
    result: dict[str, Any] | None = None
    receipt_id: str | None = None


@dataclass
class LocalAgentTrace:
    goal: str
    status: str  # completed | clarify | awaiting_confirmation | aborted | budget_exhausted | unavailable | failed
    spoken_reply: str
    steps: list[LocalAgentStep] = field(default_factory=list)
    pending_confirmation: dict[str, Any] | None = None
    provenance: str = "local_vlm"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LocalCapableSupervisor:
    """Coordinates local VLM reasoning, computer-use actuation, verification, and SQLite memory."""

    def __init__(
        self,
        brain: LocalVisionBrain,
        computer: ComputerUseEngine,
        memory: LocalMemoryStore,
        *,
        on_overlay: Callable[[int, int, list[dict[str, Any]]], None] | None = None,
    ) -> None:
        self.brain = brain
        self.computer = computer
        self.memory = memory
        self.on_overlay = on_overlay

    def abort(self) -> None:
        self.computer.abort()

    def execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> ActionResult:
        t = (tool_name or "").strip().lower()
        if t == "list_windows":
            wins = self.computer.list_windows()
            return ActionResult(
                t, True, "ok", f"Found {len(wins)} visible windows.", "read_only",
                verified=True, data={"windows": [w.to_dict() for w in wins[:20]]},
            )
        if t == "focus_window":
            return self.computer.focus_window(str(arguments.get("title_query", "")))
        if t == "inspect_ui_tree":
            els = self.computer.inspect_ui_tree(
                window_title=str(arguments.get("window_title", "")),
                max_items=int(arguments.get("max_items", 35) or 35),
            )
            return ActionResult(
                t, True, "ok", f"Found {len(els)} interactive UI elements.", "read_only",
                verified=True, data={"elements": [e.to_dict() for e in els]},
            )
        if t == "click_element":
            return self.computer.click_element(
                str(arguments.get("element_id", "")),
                button=str(arguments.get("button", "left")),
                double=bool(arguments.get("double", False)),
            )
        if t == "click_at":
            return self.computer.click_at(
                int(arguments["x"]),
                int(arguments["y"]),
                button=str(arguments.get("button", "left")),
                double=bool(arguments.get("double", False)),
                label=str(arguments.get("label", "")),
            )
        if t == "type_text":
            return self.computer.type_text(str(arguments.get("text", "")))
        if t == "press_keys":
            return self.computer.press_keys(str(arguments.get("combo", "")))
        if t == "scroll":
            return self.computer.scroll(
                int(arguments.get("clicks", -3)),
                x=int(arguments["x"]) if arguments.get("x") is not None else None,
                y=int(arguments["y"]) if arguments.get("y") is not None else None,
            )
        if t == "drag_box":
            return self.computer.drag_box(
                int(arguments["x1"]), int(arguments["y1"]),
                int(arguments["x2"]), int(arguments["y2"]),
            )
        if t == "launch_app":
            return self.computer.launch_app(str(arguments.get("app_name", "")))
        if t == "segment_screen":
            rgb = self.computer.capture_screen_rgb()
            h, w = int(rgb.shape[0]), int(rgb.shape[1])
            regions, stats = propose_salient_regions(rgb)
            if self.on_overlay is not None:
                self.on_overlay(w, h, regions)
            return ActionResult(
                t, True, "ok",
                f"Highlighted {stats['count']} rough {stats['modality']} candidate regions (deterministic preview).",
                "read_only",
                verified=True,
                data={"count": stats["count"], "modality": stats["modality"], "provenance": "deterministic_salience"},
            )
        if t == "describe_screen":
            rgb = self.computer.capture_screen_rgb()
            info = inspect_and_normalize_thermal(rgb)
            title = self.computer.active_window_title()
            return ActionResult(
                t, True, "ok",
                f"Screen {rgb.shape[1]}x{rgb.shape[0]}, window={title!r}, thermal_like={info.is_thermal_like}, bit_depth={info.bit_depth}.",
                "read_only",
                verified=True,
                data={"width": int(rgb.shape[1]), "height": int(rgb.shape[0]), "window": title, "bit_depth": info.bit_depth, "thermal_like": info.is_thermal_like},
            )
        return ActionResult(t, False, "blocked", f"Unknown or disallowed tool: {tool_name!r}", "blocked")

    def run_goal(
        self,
        goal: str,
        *,
        session_id: str = "local-default",
        max_steps: int = 6,
        auto_execute_reversible: bool = True,
        confirmed_pending: dict[str, Any] | None = None,
        on_step: Callable[[LocalAgentStep], None] | None = None,
    ) -> LocalAgentTrace:
        """Execute a bounded local vision + tool-calling loop with real verification."""
        self.computer.reset_abort()
        clean_goal = (goal or "").strip()
        if not clean_goal:
            return LocalAgentTrace(goal="", status="clarify", spoken_reply="Tell me what you'd like me to look at or do.")

        self.memory.append_turn(session_id, "user", clean_goal)
        history = self.memory.recent_turns(session_id, limit=10)
        steps: list[LocalAgentStep] = []
        observations: list[dict[str, Any]] = []
        ui_elements: list[UiElement] = []

        # If resuming right after user confirmed a pending sensitive action, run that exact step first.
        if confirmed_pending is not None:
            tname = str(confirmed_pending["tool_name"])
            targs = dict(confirmed_pending.get("arguments") or {})
            try:
                res = self.execute_tool(tname, targs)
            except Exception as exc:
                return LocalAgentTrace(clean_goal, "aborted" if self.computer.is_aborted else "failed", str(exc), steps)
            rid = self.memory.record_receipt(
                session_id=session_id, goal=clean_goal, tool_name=tname, args=targs,
                risk_level=res.risk_level, status=res.status, detail=res.detail,
                change_score=res.change_score, verified=res.verified, provenance="confirmed_user_action",
            )
            st = LocalAgentStep(0, {"kind": "tool_call", "tool_name": tname, "arguments": targs, "confirmed": True}, res.to_dict(), rid)
            steps.append(st)
            observations.append({"tool": tname, "status": res.status, "detail": res.detail, "verified": res.verified, "change_score": res.change_score, "data": res.data})
            if on_step is not None:
                on_step(st)

        for idx in range(len(steps), max(1, int(max_steps))):
            if self.computer.is_aborted:
                return LocalAgentTrace(clean_goal, "aborted", "Stopped right away.", steps)
            try:
                rgb = self.computer.capture_screen_rgb()
                windows = self.computer.list_windows()
                active_win = self.computer.active_window_title()
                decision: LocalBrainDecision = self.brain.decide(
                    goal=clean_goal,
                    screenshot_rgb=rgb,
                    active_window=active_win,
                    windows=windows,
                    ui_elements=ui_elements,
                    observations=observations,
                    history=history,
                    step_index=idx,
                    max_steps=max_steps,
                )
            except LocalBrainUnavailableError as exc:
                return LocalAgentTrace(clean_goal, "unavailable", str(exc), steps, provenance="unavailable")
            except Exception as exc:
                return LocalAgentTrace(clean_goal, "failed", f"Local agent step failed: {exc}", steps)

            dec_dict = asdict(decision)
            if decision.kind == "final":
                reply = decision.spoken_reply or "All done."
                self.memory.append_turn(session_id, "assistant", reply)
                st = LocalAgentStep(idx, dec_dict)
                steps.append(st)
                if on_step is not None:
                    on_step(st)
                return LocalAgentTrace(clean_goal, "completed", reply, steps, provenance=decision.provenance)

            if decision.kind == "clarify":
                q = decision.spoken_reply or "Could you clarify what you'd like me to click or do?"
                self.memory.append_turn(session_id, "assistant", q)
                st = LocalAgentStep(idx, dec_dict)
                steps.append(st)
                if on_step is not None:
                    on_step(st)
                return LocalAgentTrace(clean_goal, "clarify", q, steps, provenance=decision.provenance)

            tname = decision.tool_name or ""
            targs = decision.arguments or {}
            el = self.computer.get_element(str(targs.get("element_id", ""))) if tname == "click_element" else None
            risk = classify_action_risk(
                tname, targs,
                active_window_title=active_win,
                target_element_name=el.name if el else "",
            )
            if risk == "blocked":
                res = ActionResult(tname, False, "blocked", f"Action {tname!r} blocked by local safety policy.", "blocked")
                rid = self.memory.record_receipt(
                    session_id=session_id, goal=clean_goal, tool_name=tname, args=targs,
                    risk_level=risk, status="blocked", detail=res.detail,
                    change_score=0.0, verified=False, provenance=decision.provenance,
                )
                observations.append({"tool": tname, "status": "blocked", "detail": res.detail})
                steps.append(LocalAgentStep(idx, dec_dict, res.to_dict(), rid))
                continue

            needs_confirm = risk == "sensitive_side_effect" or (risk == "reversible_ui" and not auto_execute_reversible)
            if needs_confirm:
                pending = {"tool_name": tname, "arguments": targs, "risk_level": risk, "rationale": decision.rationale}
                msg = decision.spoken_reply or f"Hold on — I need your okay on screen before running {tname}."
                steps.append(LocalAgentStep(idx, dec_dict))
                return LocalAgentTrace(clean_goal, "awaiting_confirmation", msg, steps, pending_confirmation=pending, provenance=decision.provenance)

            try:
                res = self.execute_tool(tname, targs)
            except Exception as exc:
                if self.computer.is_aborted:
                    return LocalAgentTrace(clean_goal, "aborted", "Stopped right away.", steps)
                res = ActionResult(tname, False, "error", str(exc), risk)

            if tname == "inspect_ui_tree" and res.data and isinstance(res.data.get("elements"), list):
                ui_elements = [
                    UiElement(
                        element_id=e["element_id"],
                        control_type=e["control_type"],
                        name=e["name"],
                        rect=tuple(e["rect"]),
                    )
                    for e in res.data["elements"]
                ]

            rid = self.memory.record_receipt(
                session_id=session_id, goal=clean_goal, tool_name=tname, args=targs,
                risk_level=res.risk_level, status=res.status, detail=res.detail,
                change_score=res.change_score, verified=res.verified, provenance=decision.provenance,
            )
            st = LocalAgentStep(idx, dec_dict, res.to_dict(), rid)
            steps.append(st)
            observations.append({
                "tool": tname,
                "status": res.status,
                "detail": res.detail,
                "verified": res.verified,
                "change_score": res.change_score,
                "data": res.data if tname in {"list_windows", "describe_screen", "segment_screen"} else None,
            })
            if on_step is not None:
                on_step(st)

        reply = "I hit my step limit before finishing. Want me to keep going?"
        self.memory.append_turn(session_id, "assistant", reply)
        return LocalAgentTrace(clean_goal, "budget_exhausted", reply, steps)
