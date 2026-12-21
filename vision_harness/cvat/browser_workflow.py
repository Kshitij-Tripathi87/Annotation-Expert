"""Small, browser-backend-neutral CVAT workflow seam.

The workflow deliberately does not assume Chrome, Edge, Firefox, Playwright,
or Selenium.  It receives a ``BrowserSession`` and configurable selectors so a
real CVAT deployment can adapt its DOM without changing the supervisor or
policy layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urljoin

from vision_harness.browser.session import BrowserActionResult, BrowserSession
from vision_harness.core.contracts import Evidence


@dataclass(frozen=True, slots=True)
class CVATSelectors:
    labels: str = "[data-testid='label-list']"
    preview: str = "[data-testid='annotation-preview']"
    apply: str = "[data-testid='annotation-apply']"
    save: str = "[data-testid='save-job']"
    readback: str = "[data-testid='annotation-count']"


@dataclass(slots=True)
class CVATWorkflowResult:
    success: bool
    step: str
    output: Any = None
    error: str | None = None
    evidence: list[Evidence] = field(default_factory=list)

    @classmethod
    def from_action(cls, step: str, result: BrowserActionResult) -> "CVATWorkflowResult":
        return cls(result.success, step, result.output, result.error, list(result.evidence))


class CVATBrowserWorkflow:
    def __init__(self, session: BrowserSession, selectors: CVATSelectors | None = None) -> None:
        self.session = session
        self.selectors = selectors or CVATSelectors()

    def open_task(self, cvat_origin: str, task_path: str) -> CVATWorkflowResult:
        url = urljoin(cvat_origin.rstrip("/") + "/", task_path.lstrip("/"))
        return CVATWorkflowResult.from_action("open_task", self.session.navigate(url))

    def inspect_labels(self) -> CVATWorkflowResult:
        return CVATWorkflowResult.from_action("inspect_labels", self.session.inspect(self.selectors.labels))

    def preview_proposal(self) -> CVATWorkflowResult:
        return CVATWorkflowResult.from_action("preview_proposal", self.session.inspect(self.selectors.preview))

    def apply_proposal(self, *, approved: bool = False) -> CVATWorkflowResult:
        if not approved:
            return CVATWorkflowResult(
                False,
                "apply_proposal",
                error="applying a CVAT proposal requires explicit approval",
                evidence=[
                    Evidence(
                        "cvat_policy",
                        "proposal application blocked pending approval",
                        {"selector": self.selectors.apply},
                    )
                ],
            )
        result = self.session.click(self.selectors.apply)
        return CVATWorkflowResult.from_action("apply_proposal", result)

    def save_and_verify(self, *, approved: bool = False, expected_text: str = "") -> CVATWorkflowResult:
        if not approved:
            return CVATWorkflowResult(
                False,
                "save_and_verify",
                error="saving CVAT annotations requires explicit approval",
                evidence=[
                    Evidence(
                        "cvat_policy",
                        "CVAT save blocked pending approval",
                        {"selector": self.selectors.save},
                    )
                ],
            )
        saved = self.session.click(self.selectors.save)
        if not saved.success:
            return CVATWorkflowResult.from_action("save_and_verify", saved)
        verification = self.session.wait_for_text(expected_text) if expected_text else self.session.inspect(self.selectors.readback)
        evidence = list(saved.evidence) + list(verification.evidence)
        return CVATWorkflowResult(
            saved.success and verification.success,
            "save_and_verify",
            {"save": saved.output, "verification": verification.output},
            verification.error if not verification.success else None,
            evidence,
        )
