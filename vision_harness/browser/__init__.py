"""Browser control seams used by the CVAT workflow.

The package intentionally contains no browser automation dependency.  A
Playwright, Selenium, WebDriver, or native browser adapter can implement
``BrowserSession`` and plug into the same typed tools and policy checks.
"""

from .session import (
    BrowserActionResult,
    BrowserBackend,
    BrowserConfig,
    BrowserElement,
    BrowserObservation,
    BrowserSession,
    BrowserTab,
    InMemoryBrowserSession,
)
from .tools import BrowserToolset

__all__ = [
    "BrowserActionResult",
    "BrowserBackend",
    "BrowserConfig",
    "BrowserElement",
    "BrowserObservation",
    "BrowserSession",
    "BrowserTab",
    "BrowserToolset",
    "InMemoryBrowserSession",
]
