import unittest

from vision_harness.browser import BrowserConfig, BrowserError, PlaywrightBrowserBackend


class PlaywrightBackendTests(unittest.TestCase):
    def test_browser_aliases_select_playwright_engine_and_channel(self) -> None:
        backend = PlaywrightBrowserBackend()
        self.assertEqual(backend.resolve_browser_target(BrowserConfig(browser="chrome")), ("chromium", "chrome"))
        self.assertEqual(backend.resolve_browser_target(BrowserConfig(browser="edge")), ("chromium", "msedge"))
        self.assertEqual(backend.resolve_browser_target(BrowserConfig(browser="firefox")), ("firefox", None))
        self.assertEqual(
            backend.resolve_browser_target(BrowserConfig(browser="chromium", channel="chrome-beta")),
            ("chromium", "chrome-beta"),
        )

    def test_unsupported_browser_is_rejected_without_importing_playwright(self) -> None:
        backend = PlaywrightBrowserBackend()
        with self.assertRaises(BrowserError):
            backend.resolve_browser_target(BrowserConfig(browser="safari"))

    def test_missing_optional_dependency_has_actionable_error(self) -> None:
        def missing_import(_name: str):
            raise ModuleNotFoundError("playwright")

        backend = PlaywrightBrowserBackend(importer=missing_import)
        with self.assertRaisesRegex(BrowserError, "Playwright is not installed"):
            backend.create_session(BrowserConfig(browser="chrome"))
