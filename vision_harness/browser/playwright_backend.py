"""Optional Playwright browser backend.

Playwright is imported only when ``create_session`` is called.  The rest of
Vision Harness remains usable in environments that do not install browser
automation packages or browser binaries.
"""

from __future__ import annotations

import importlib
import time
from pathlib import Path
from typing import Any, Callable

from vision_harness.core.contracts import Evidence

from .session import (
    BrowserActionResult,
    BrowserBackend,
    BrowserConfig,
    BrowserElement,
    BrowserError,
    BrowserObservation,
    BrowserSession,
    BrowserTab,
)


_ENGINE_ALIASES = {
    "chrome": ("chromium", "chrome"),
    "edge": ("chromium", "msedge"),
    "msedge": ("chromium", "msedge"),
    "chromium": ("chromium", None),
    "firefox": ("firefox", None),
    "webkit": ("webkit", None),
}


class PlaywrightBrowserBackend:
    """Create a synchronous Playwright session behind ``BrowserSession``."""

    def __init__(
        self,
        *,
        playwright_module: Any | None = None,
        importer: Callable[[str], Any] = importlib.import_module,
    ) -> None:
        self._playwright_module = playwright_module
        self._importer = importer

    @staticmethod
    def resolve_browser_target(config: BrowserConfig) -> tuple[str, str | None]:
        try:
            engine, default_channel = _ENGINE_ALIASES[config.browser.lower()]
        except KeyError as exc:
            supported = ", ".join(sorted(_ENGINE_ALIASES))
            raise BrowserError(f"unsupported browser '{config.browser}'; choose one of {supported}") from exc
        return engine, config.channel or default_channel

    def create_session(
        self,
        config: BrowserConfig,
        evidence_sink: Callable[[Evidence], None] | None = None,
    ) -> BrowserSession:
        module = self._playwright_module
        if module is None:
            try:
                module = self._importer("playwright.sync_api")
            except (ImportError, ModuleNotFoundError) as exc:
                raise BrowserError(
                    "Playwright is not installed; install the optional browser dependency to use this backend"
                ) from exc

        engine_name, channel = self.resolve_browser_target(config)
        try:
            manager = module.sync_playwright().start()
            browser_type = getattr(manager, engine_name)
            launch_options: dict[str, Any] = {"headless": config.headless}
            if channel:
                launch_options["channel"] = channel
            if config.user_data_dir:
                context = browser_type.launch_persistent_context(config.user_data_dir, **launch_options)
                browser = None
            else:
                browser = browser_type.launch(**launch_options)
                context = browser.new_context()
            page = context.pages[0] if context.pages else context.new_page()
        except Exception as exc:
            try:
                manager.stop()
            except Exception:
                pass
            raise BrowserError(f"failed to start Playwright {engine_name} session: {exc}") from exc

        session = PlaywrightBrowserSession(
            config=config,
            manager=manager,
            browser=browser,
            context=context,
            page=page,
            evidence_sink=evidence_sink,
        )
        if config.start_url:
            result = session.navigate(config.start_url)
            if not result.success:
                session.close()
                raise BrowserError(result.error or "failed to open start_url")
        return session


class PlaywrightBrowserSession:
    """Synchronous Playwright implementation of the generic browser contract."""

    def __init__(
        self,
        *,
        config: BrowserConfig,
        manager: Any,
        browser: Any,
        context: Any,
        page: Any,
        evidence_sink: Callable[[Evidence], None] | None = None,
    ) -> None:
        self.config = config
        self._manager = manager
        self._browser = browser
        self._context = context
        self._page = page
        self._evidence_sink = evidence_sink
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._context.close()
        finally:
            try:
                if self._browser is not None:
                    self._browser.close()
            finally:
                self._manager.stop()

    def list_tabs(self) -> tuple[BrowserTab, ...]:
        self._ensure_open()
        tabs: list[BrowserTab] = []
        for index, page in enumerate(self._context.pages, start=1):
            tabs.append(BrowserTab(f"tab-{index}", page.url, self._safe_title(page), page is self._page))
        return tuple(tabs)

    def navigate(self, url: str) -> BrowserActionResult:
        self._ensure_open()
        if not self.config.origin_allowed(url):
            return self._failure("browser_navigate", f"origin is outside browser scope: {url}")
        try:
            self._page.goto(url, wait_until="domcontentloaded")
            return self._success("browser_navigate", {"url": self._page.url, "title": self._safe_title(self._page)})
        except Exception as exc:
            return self._failure("browser_navigate", str(exc))

    def inspect(self, selector: str | None = None) -> BrowserActionResult:
        self._ensure_open()
        try:
            if selector:
                locator = self._page.locator(selector).first
                if locator.count() == 0:
                    return self._failure("browser_inspect", f"element not found: {selector}")
                return self._success("browser_inspect", self._element(locator, selector))
            text = self._page.locator("body").inner_text()
            observation = BrowserObservation(
                url=self._page.url,
                title=self._safe_title(self._page),
                text=text,
                screenshot_ref=None,
            )
            return self._success("browser_inspect", observation)
        except Exception as exc:
            return self._failure("browser_inspect", str(exc))

    def click(self, selector: str) -> BrowserActionResult:
        self._ensure_open()
        try:
            locator = self._page.locator(selector).first
            if locator.count() == 0:
                return self._failure("browser_click", f"element not found: {selector}")
            locator.click()
            return self._success("browser_click", {"selector": selector})
        except Exception as exc:
            return self._failure("browser_click", str(exc))

    def type_text(self, selector: str, text: str, clear: bool = True) -> BrowserActionResult:
        self._ensure_open()
        try:
            locator = self._page.locator(selector).first
            if locator.count() == 0:
                return self._failure("browser_type", f"element not found: {selector}")
            if clear:
                locator.fill(text)
            else:
                locator.type(text)
            return self._success(
                "browser_type",
                {"selector": selector, "text_length": len(text), "cleared_first": clear},
            )
        except Exception as exc:
            return self._failure("browser_type", str(exc))

    def press(self, key: str) -> BrowserActionResult:
        self._ensure_open()
        if not key.strip():
            return self._failure("browser_press", "key cannot be empty")
        try:
            self._page.keyboard.press(key)
            return self._success("browser_press", {"key": key})
        except Exception as exc:
            return self._failure("browser_press", str(exc))

    def wait_for_text(self, text: str, timeout_seconds: float = 10.0) -> BrowserActionResult:
        self._ensure_open()
        if timeout_seconds <= 0:
            return self._failure("browser_wait_for_text", "timeout_seconds must be positive")
        try:
            locator = self._page.get_by_text(text, exact=False).first
            locator.wait_for(state="visible", timeout=int(timeout_seconds * 1000))
            return self._success("browser_wait_for_text", {"text": text, "timeout_seconds": timeout_seconds})
        except Exception as exc:
            return self._failure("browser_wait_for_text", str(exc))

    def _element(self, locator: Any, selector: str) -> BrowserElement:
        attributes: dict[str, str] = {}
        for name in ("id", "class", "data-testid", "aria-label"):
            value = locator.get_attribute(name)
            if value is not None:
                attributes[name] = value
        return BrowserElement(
            selector=selector,
            role=attributes.get("role") or locator.get_attribute("role"),
            name=attributes.get("aria-label"),
            text=locator.inner_text(),
            attributes=attributes,
            visible=locator.is_visible(),
            enabled=locator.is_enabled(),
        )

    def _safe_title(self, page: Any) -> str:
        try:
            return page.title()
        except Exception:
            return ""

    def _success(self, action: str, output: Any) -> BrowserActionResult:
        evidence = self._record(action, f"{action} completed", {"url": self._page.url, "output": output})
        return BrowserActionResult(True, action, output=output, evidence=[evidence])

    def _failure(self, action: str, error: str) -> BrowserActionResult:
        evidence = self._record(action, f"{action} failed", {"url": self._page.url, "error": error})
        return BrowserActionResult(False, action, error=error, evidence=[evidence])

    def _record(self, action: str, summary: str, data: dict[str, Any]) -> Evidence:
        screenshot_ref = self._capture_screenshot(action)
        if screenshot_ref:
            data["screenshot_ref"] = screenshot_ref
        evidence = Evidence("browser_action", summary, _json_safe(data))
        if self._evidence_sink:
            self._evidence_sink(evidence)
        return evidence

    def _capture_screenshot(self, action: str) -> str | None:
        if not self.config.evidence_dir:
            return None
        try:
            directory = Path(self.config.evidence_dir)
            directory.mkdir(parents=True, exist_ok=True)
            filename = f"{int(time.time() * 1000)}-{action}.png"
            path = directory / filename
            self._page.screenshot(path=str(path), full_page=True)
            return str(path)
        except Exception:
            return None

    def _ensure_open(self) -> None:
        if self._closed:
            raise BrowserError("browser session is closed")


def _json_safe(value: Any) -> Any:
    if isinstance(value, BrowserObservation):
        return {
            "url": value.url,
            "title": value.title,
            "text": value.text,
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
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value
