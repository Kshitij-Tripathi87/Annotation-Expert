"""Turns a spoken or typed command into a short plan of tool calls.

Two planners: a local LLM (any OpenAI-compatible server) and an offline rule parser used as the
fallback and as a safety net. Whatever the LLM returns is validated against the tool schemas; the
model can never invent a tool or an argument that does not pass validation.
"""
from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

from .perception import ScreenContext
from .tools import Tool, ToolError


@dataclass
class Step:
    tool: str
    args: dict
    why: str = ""


@dataclass
class Plan:
    steps: list[Step] = field(default_factory=list)
    clarify: Optional[str] = None
    planner: str = "rules"


NUM = r"(\d+)"


class RulePlanner:
    def __init__(self, class_names: list[str]):
        self.classes = class_names

    def _classes_in(self, t: str) -> list[str]:
        found = []
        for c in self.classes:
            if re.search(rf"\b{re.escape(c.lower())}(?:s|es)?\b", t):
                found.append(c)
        return found

    def plan(self, text: str, ctx: ScreenContext) -> Plan:
        t = text.lower().strip()
        if re.search(r"\b(undo|revert|roll ?back|take (that|it) back)\b", t):
            return Plan([Step("undo_last_run", {}, "you asked to undo")])
        if re.search(r"\bwhat (classes|can you)\b|\blist classes\b", t):
            return Plan([Step("list_classes", {}, "you asked what I can annotate")])
        if re.search(r"\b(review|uncertain|needs? (a )?look|flagged)\b", t):
            return Plan([Step("review_summary", {}, "you asked what needs review")])
        if re.search(r"\b(status|progress|what (are you|did you|is happening)|where are we)\b", t):
            return Plan([Step("status", {}, "you asked for status")])
        if re.search(r"\b(annotate|label|detect|find|mark|segment|track|outline)\b", t):
            args: dict = {}
            m = re.search(rf"task\s*#?\s*{NUM}", t)
            if m:
                args["task_id"] = int(m.group(1))
            m = re.search(rf"frames?\s*{NUM}\s*(?:to|-|through|until|and)\s*{NUM}", t)
            if m:
                args["start"], args["end"] = int(m.group(1)), int(m.group(2))
            elif re.search(r"\b(all|every|whole|entire)\b.*\b(frames?|video|task|sequence)\b|\bwhole (video|task)\b", t):
                args["all_frames"] = True
            else:
                m = re.search(rf"\bframe\s*{NUM}\b", t)
                if m:
                    args["start"] = args["end"] = int(m.group(1))
                elif re.search(r"\b(this|current) frame\b", t):
                    if ctx.frame is None:
                        return Plan(clarify="I can't tell which frame you are on. Say the frame number.")
                    args["start"] = args["end"] = ctx.frame
                else:
                    m = re.search(rf"next\s*{NUM}\s*frames?", t)
                    if m and ctx.frame is not None:
                        args["start"], args["end"] = ctx.frame, ctx.frame + int(m.group(1)) - 1
                    else:
                        return Plan(clarify="Which frames? For example 'frames 10 to 40' or 'all frames'.")
            cls = self._classes_in(t)
            if cls:
                args["classes"] = cls
            return Plan([Step("annotate", args, "you asked me to annotate")])
        return Plan(clarify="I can annotate frames, show what needs review, undo my last run, "
                            "or report status. What would you like?")


class LLMPlanner:
    """Local LLM planner. Output is JSON only and is validated by the caller."""

    def __init__(self, base_url: str, model: str, tools: dict[str, Tool], timeout: float = 60.0,
                 api_key: Optional[str] = None):
        self.url, self.model, self.timeout = base_url.rstrip("/") + "/chat/completions", model, timeout
        self.tools = tools
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = "Bearer " + api_key

    def _system(self) -> str:
        spec = {n: {"what": t.doc, "args": t.schema} for n, t in self.tools.items()}
        return ("You plan actions for an annotation assistant. You may use ONLY these tools:\n"
                + json.dumps(spec) + "\nReply with ONE JSON object and nothing else: "
                '{"steps":[{"tool":"<name>","args":{...},"why":"<short reason>"}],"clarify":null} '
                'or {"steps":[],"clarify":"<one short question>"} when the request is ambiguous. '
                "At most 5 steps. Never invent tools or arguments. Never promise anything outside the tools.")

    def plan(self, text: str, ctx: ScreenContext) -> Plan:
        from ..backends.openai_compat import extract_json
        body = {"model": self.model, "temperature": 0.0, "messages": [
            {"role": "system", "content": self._system()},
            {"role": "user", "content": f"Screen context: {json.dumps(ctx.to_dict())}\nRequest: {text}"}]}
        req = urllib.request.Request(self.url, json.dumps(body).encode(), self.headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            d = extract_json(json.loads(r.read())["choices"][0]["message"]["content"])
        steps = [Step(s["tool"], s.get("args") or {}, str(s.get("why", ""))[:200]) for s in d.get("steps", [])]
        return Plan(steps, d.get("clarify"), planner="llm")


class Planner:
    """LLM first, rules as fallback. Every step is validated before anything runs."""

    def __init__(self, tools: dict[str, Tool], class_names: list[str], llm: Optional[LLMPlanner] = None,
                 max_steps: int = 6):
        self.tools, self.llm, self.rules, self.max_steps = tools, llm, RulePlanner(class_names), max_steps

    def validate(self, plan: Plan, tool_ctx) -> Plan:
        if len(plan.steps) > self.max_steps:
            return Plan(clarify=f"That is more than {self.max_steps} steps. Let's do it in parts.")
        for s in plan.steps:
            tool = self.tools.get(s.tool)
            if tool is None:
                raise ToolError(f"unknown tool {s.tool!r}")
            s.args = tool.validate(s.args, tool_ctx)
        return plan

    def plan(self, text: str, ctx: ScreenContext, tool_ctx) -> Plan:
        if self.llm is not None:
            try:
                return self.validate(self.llm.plan(text, ctx), tool_ctx)
            except ToolError as e:
                msg = str(e)
                fallback = self.rules.plan(text, ctx)
                if fallback.steps:
                    try:
                        return self.validate(fallback, tool_ctx)
                    except ToolError as e2:
                        return Plan(clarify=str(e2))
                return Plan(clarify=msg)
            except Exception:
                pass                                  # LLM down or malformed: fall through to rules
        p = self.rules.plan(text, ctx)
        if p.steps:
            try:
                return self.validate(p, tool_ctx)
            except ToolError as e:
                return Plan(clarify=str(e), planner="rules")
        return p
