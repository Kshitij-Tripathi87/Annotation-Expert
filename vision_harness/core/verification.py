"""Postcondition verification independent from model claims."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

from .contracts import Evidence, TaskEnvelope


@dataclass(frozen=True, slots=True)
class Postcondition:
    name: str
    description: str
    check: Callable[[dict[str, Any]], bool]


@dataclass(slots=True)
class VerificationResult:
    success: bool
    checks: list[dict[str, Any]]
    evidence: list[Evidence]


class VerificationEngine:
    def verify(
        self,
        task: TaskEnvelope,
        outputs: list[Any],
        postconditions: Iterable[Postcondition] = (),
    ) -> VerificationResult:
        context = {"task": task, "outputs": outputs, "last_output": outputs[-1] if outputs else None}
        checks: list[dict[str, Any]] = []
        evidence: list[Evidence] = []
        success = True
        for postcondition in postconditions:
            try:
                passed = bool(postcondition.check(context))
                error = None
            except Exception as exc:
                passed = False
                error = str(exc)
            success = success and passed
            checks.append({"name": postcondition.name, "passed": passed, "error": error})
            item = Evidence(
                "postcondition",
                f"{postcondition.name}: {'passed' if passed else 'failed'}",
                {"description": postcondition.description, "passed": passed, "error": error},
            )
            evidence.append(item)
            task.record_evidence(item)
        if not postconditions:
            success = all(bool(output) for output in outputs)
            checks.append({"name": "tool_results_present", "passed": success, "error": None})
            item = Evidence("postcondition", f"tool results present: {success}", {"passed": success})
            evidence.append(item)
            task.record_evidence(item)
        return VerificationResult(success, checks, evidence)
