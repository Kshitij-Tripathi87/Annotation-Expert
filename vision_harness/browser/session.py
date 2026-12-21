"""Typed browser session interfaces and a deterministic test backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence
from urllib.parse import urlparse

from vision_harness.core.contracts import Evidence


class BrowserError(RuntimeError):
    """Base error raised by a browser adapter."""


class BrowserPolicyError(BrowserError):
    """Raised before a browser action leaves the approved scope."""


@dataclass(frozen=True, slots=True)
class BrowserConfig:
    """Browser selection and safety scope for a local session."""

    browser: str = "chrome"
    headless: bool = False
    allowed_origins: tuple[str, ...] = ()
    start_url: str | None = None
    profile_name: str | None = None
    channel: str | None = None
    user_data_dir: str | None = None
    evidence_dir: str | None = None

    def origin_allowed(self, url: str) -> bool:
        if not self.allowed_origins:
            return True
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}".lower().rstrip("/")
        return any(origin == value.lower().rstrip("/") for value in self.allowed_origins)


@dataclass(frozen=True, slots=True)
class BrowserTab:
    tab_id: str
    url: str
    title: str = ""
    active: bool = False


@dataclass(frozen=True, slots=True)
class BrowserElement:
    selector: str
    role: str | None = None
    name: str | None = None
    text: str | None = None
    attributes: Mapping[str, str] = field(default_factory=dict)
    visible: bool = True
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class BrowserObservation:
    url: str
    title: str
    text: str = ""
    elements: tuple[BrowserElement, ...] = ()
    screenshot_ref: str | None = None


@dataclass(slots=True)
class BrowserActionResult:
    success: bool
    action: str
    output: Any = None
    error: str | None = None
    evidence: list[Evidence] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "action": self.action,
            "output": _jsonable(self.output),
            "error": self.error,
            "evidence": [item.to_dict() for item in self.evidence],
        }


class BrowserSession(Protocol):
    """The minimum contract a Chrome, Edge, Firefox, or WebDriver adapter needs."""

    config: BrowserConfig

    def close(self) -> None: ...

    def list_tabs(self) -> Sequence[BrowserTab]: ...

    def navigate(self, url: str) -> BrowserActionResult: ...

    def inspect(self, selector: str | None = None) -> BrowserActionResult: ...

    def click(self, selector: str) -> BrowserActionResult: ...

    def type_text(self, selector: str, text: str, clear: bool = True) -> BrowserActionResult: ...

    def press(self, key: str) -> BrowserActionResult: ...

    def wait_for_text(self, text: str, timeout_seconds: float = 10.0) -> BrowserActionResult: ...


class BrowserBackend(Protocol):
    """Factory seam for optional automation libraries."""

    def create_session(
        self,
        config: BrowserConfig,
        evidence_sink: Callable[[Evidence], None] | None = None,
    ) -> BrowserSession: ...


class InMemoryBrowserSession:
    """Deterministic browser session for policy and workflow tests.

    It models tabs and a small DOM-like element map.  A real browser adapter can
    replace it without changing the CVAT-facing tool contracts.
    """

    def __init__(
        self,
        config: BrowserConfig | None = None,
        *,
        pages: Mapping[str, BrowserObservation] | None = None,
        evidence_sink: Callable[[Evidence], None] | None = None,
    ) -> None:
        self.config = config or BrowserConfig()
        self._pages = dict(pages or {})
        self._tabs: list[BrowserTab] = []
        self._active_url = "about:blank"
        self._closed = False
        self._evidence_sink = evidence_sink
        if self.config.start_url:
            result = self.navigate(self.config.start_url)
            if not result.success:
                raise BrowserError(result.error or "failed to open start_url")

    def close(self) -> None:
        self._closed = True
        self._record("browser_close", "browser session closed", {"browser": self.config.browser})

    def list_tabs(self) -> Sequence[BrowserTab]:
        self._ensure_open()
        return tuple(self._tabs)

    def navigate(self, url: str) -> BrowserActionResult:
        self._ensure_open()
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            return self._failure("browser_navigate", f"unsupported URL scheme: {parsed.scheme or 'missing'}")
        if not self.config.origin_allowed(url):
            return self._failure("browser_navigate", f"origin is outside browser scope: {url}")
        self._active_url = url
        self._tabs = [BrowserTab("tab-1", url, self._page(url).title, True)]
        return self._success("browser_navigate", {"url": url, "browser": self.config.browser})

    def inspect(self, selector: str | None = None) -> BrowserActionResult:
        self._ensure_open()
        page = self._page(self._active_url)
        if selector is None:
            return self._success("browser_inspect", page)
        matching = tuple(element for element in page.elements if element.selector == selector)
        if not matching:
            return self._failure("browser_inspect", f"element not found: {selector}")
        return self._success("browser_inspect", matching[0])

    def click(self, selector: str) -> BrowserActionResult:
        self._ensure_open()
        element = self._find(selector)
        if element is None:
            return self._failure("browser_click", f"element not found: {selector}")
        if not element.visible or not element.enabled:
            return self._failure("browser_click", f"element is not actionable: {selector}")
        return self._success("browser_click", {"selector": selector, "text": element.text})

    def type_text(self, selector: str, text: str, clear: bool = True) -> BrowserActionResult:
        self._ensure_open()
        element = self._find(selector)
        if element is None:
            return self._failure("browser_type", f"element not found: {selector}")
        if not element.visible or not element.enabled:
            return self._failure("browser_type", f"element is not actionable: {selector}")
        return self._success(
            "browser_type",
            {"selector": selector, "text_length": len(text), "cleared_first": clear},
        )

    def press(self, key: str) -> BrowserActionResult:
        self._ensure_open()
        if not key.strip():
            return self._failure("browser_press", "key cannot be empty")
        return self._success("browser_press", {"key": key})

    def wait_for_text(self, text: str, timeout_seconds: float = 10.0) -> BrowserActionResult:
        self._ensure_open()
        if timeout_seconds <= 0:
            return self._failure("browser_wait_for_text", "timeout_seconds must be positive")
        page = self._page(self._active_url)
        found = text in page.text or any(text in (element.text or "") for element in page.elements)
        if not found:
            return self._failure("browser_wait_for_text", f"text not found: {text}")
        return self._success("browser_wait_for_text", {"text": text, "timeout_seconds": timeout_seconds})

    def _page(self, url: str) -> BrowserObservation:
        return self._pages.get(url, BrowserObservation(url=url, title=""))

    def _find(self, selector: str) -> BrowserElement | None:
        return next((element for element in self._page(self._active_url).elements if element.selector == selector), None)

    def _ensure_open(self) -> None:
        if self._closed:
            raise BrowserError("browser session is closed")

    def _success(self, action: str, output: Any) -> BrowserActionResult:
        evidence = self._record(action, f"{action} completed", {"url": self._active_url, "output": _jsonable(output)})
        return BrowserActionResult(True, action, output=output, evidence=[evidence])

    def _failure(self, action: str, error: str) -> BrowserActionResult:
        evidence = self._record(action, f"{action} failed", {"url": self._active_url, "error": error})
        return BrowserActionResult(False, action, error=error, evidence=[evidence])

    def _record(self, action: str, summary: str, data: dict[str, Any]) -> Evidence:
        evidence = Evidence("browser_action", summary, data)
        if self._evidence_sink:
            self._evidence_sink(evidence)
        return evidence


def _jsonable(value: Any) -> Any:
    if isinstance(value, BrowserObservation):
        return {
            "url": value.url,
            "title": value.title,
            "text": value.text,
            "elements": [_jsonable(item) for item in value.elements],
            "screenshot_ref": value.screenshot_ref,
        }
    if isinstance(value, BrowserElement):
        return {
            "selector": value.selector,
            "role": value.role,
            "name": value.name,
            "text": value.text,
            "attributes": dict(value.attributes),
            "visible": value.visible,
            "enabled": value.enabled,
        }
    if isinstance(value, BrowserTab):
        return {"tab_id": value.tab_id, "url": value.url, "title": value.title, "active": value.active}
    return value
