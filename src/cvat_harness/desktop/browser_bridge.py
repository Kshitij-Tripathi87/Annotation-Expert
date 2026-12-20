"""Cookie-free Windows browser window & CVAT route discovery bridge.

Reads ONLY public Win32 window bounds, title text, and the visible browser address-bar
URL matching ``/tasks/{task_id}/jobs/{job_id}``. Never accesses browser cookies,
session storage, or page DOM internals.
"""
from __future__ import annotations

import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

CVAT_JOB_RE = re.compile(r"/tasks/(\d+)/jobs/(\d+)(?:[/?#]|$)")
CVAT_TASK_RE = re.compile(r"/tasks/(\d+)(?:[/?#]|$)")
_FRAME_QUERY_RE = re.compile(r"(?:^|[?&])frame=(\d+)")


@dataclass(frozen=True)
class BrowserWindowInfo:
    hwnd: int
    process_name: str
    title: str
    url: str
    rect: tuple[int, int, int, int]  # x, y, width, height


@dataclass(frozen=True)
class CvatBrowserContext:
    origin: str
    url: str
    window_title: str
    window_rect: tuple[int, int, int, int]
    task_id: Optional[int]
    job_id: Optional[int]
    frame: int = 0
    process_name: str = ""


def parse_cvat_url(url: str) -> tuple[str, Optional[int], Optional[int], int]:
    """Parse CVAT origin, task_id, job_id, and optional ?frame= without reading query tokens."""
    raw = (url or "").strip()
    if not raw:
        return "", None, None, 0
    if "://" not in raw:
        raw = "https://" + raw
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return "", None, None, 0
    origin = f"{parsed.scheme}://{parsed.netloc}"
    path = parsed.path or ""
    m_job = CVAT_JOB_RE.search(path)
    task_id: Optional[int] = None
    job_id: Optional[int] = None
    if m_job:
        task_id, job_id = int(m_job.group(1)), int(m_job.group(2))
    else:
        m_task = CVAT_TASK_RE.search(path)
        if m_task:
            task_id = int(m_task.group(1))
    frame = 0
    m_frame = _FRAME_QUERY_RE.search(parsed.query or "")
    if m_frame:
        frame = int(m_frame.group(1))
    return origin, task_id, job_id, frame


def _default_win32_enum() -> list[BrowserWindowInfo]:
    """Enumerate visible top-level Edge/Chrome windows via ctypes user32 (Windows only)."""
    if sys.platform != "win32":
        return []
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    results: list[BrowserWindowInfo] = []

    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _proc_name(hwnd: int) -> str:
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value:
            return ""
        handle = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(512)
            size = wintypes.DWORD(512)
            if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                return buf.value.replace("\\", "/").rsplit("/", 1)[-1].lower()
            return ""
        finally:
            kernel32.CloseHandle(handle)

    def _cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        title_buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, title_buf, length + 1)
        title = title_buf.value.strip()
        proc = _proc_name(hwnd)
        if proc not in {"msedge.exe", "chrome.exe", "brave.exe"}:
            return True
        if "cvat" not in title.lower():
            return True
        rect = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return True
        results.append(
            BrowserWindowInfo(
                hwnd=int(hwnd),
                process_name=proc,
                title=title,
                url="",
                rect=(int(rect.left), int(rect.top), int(rect.right - rect.left), int(rect.bottom - rect.top)),
            )
        )
        return True

    user32.EnumWindows(EnumWindowsProc(_cb), 0)
    return results


def enum_cvat_browser_windows(
    provider: Callable[[], list[BrowserWindowInfo]] | None = None,
) -> list[CvatBrowserContext]:
    """Return parsed CVAT contexts from visible browser windows (cookie-free)."""
    raw_windows = (provider or _default_win32_enum)()
    contexts: list[CvatBrowserContext] = []
    for win in raw_windows:
        origin, task_id, job_id, frame = parse_cvat_url(win.url)
        if not origin and "cvat" not in win.title.lower():
            continue
        contexts.append(
            CvatBrowserContext(
                origin=origin,
                url=win.url,
                window_title=win.title,
                window_rect=win.rect,
                task_id=task_id,
                job_id=job_id,
                frame=frame,
                process_name=win.process_name,
            )
        )
    return contexts


def detect_active_cvat_window(
    provider: Callable[[], list[BrowserWindowInfo]] | None = None,
) -> Optional[CvatBrowserContext]:
    """Return the most specific open CVAT browser window (preferring /tasks/.../jobs/...)."""
    found = enum_cvat_browser_windows(provider)
    if not found:
        return None
    found.sort(key=lambda c: (c.job_id is not None, c.task_id is not None), reverse=True)
    return found[0]
