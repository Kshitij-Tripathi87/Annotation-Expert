"""DPI-aware Windows computer-use engine using Win32 SendInput + UI Automation.

Safety design:
- Action risk classification: ``read_only`` | ``reversible_ui`` | ``sensitive_side_effect`` | ``blocked``.
- Global thread-safe abort/kill switch checked before every action and inside drags/typing.
- Real before/after screenshot pixel diff verification (never reports blind success).
- Strict app launch allow-list (zero arbitrary shell/cmd/powershell launch).
- Never reads browser cookies, credentials, or .env files.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from PIL import Image

ALLOWED_APPS: dict[str, str] = {
    "notepad": "notepad.exe",
    "calc": "calc.exe",
    "calculator": "calc.exe",
    "explorer": "explorer.exe",
    "mspaint": "mspaint.exe",
    "paint": "mspaint.exe",
    "brave": r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
    "edge": r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "chrome": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
}

_SENSITIVE_WINDOW_HINTS = ("powershell", "cmd.exe", "command prompt", "windows terminal", "git bash", "registry editor", "regedit")
_SENSITIVE_ELEMENT_HINTS = (
    "delete", "remove", "erase", "format", "shutdown", "restart",
    "send", "submit", "pay", "purchase", "buy", "checkout",
    "approve", "overwrite", "uninstall", "sign out", "log out",
)
_BLOCKED_TEXT_HINTS = ("sarvam_api_key", "aws_secret_access_key", "begin private key", "password=")

_KEY_VK: dict[str, int] = {
    "enter": 0x0D, "return": 0x0D, "tab": 0x09, "esc": 0x1B, "escape": 0x1B,
    "space": 0x20, "backspace": 0x08, "delete": 0x2E, "home": 0x24, "end": 0x23,
    "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27, "pgup": 0x21, "pgdn": 0x22,
    "ctrl": 0x11, "control": 0x11, "alt": 0x12, "shift": 0x10, "win": 0x5B,
    "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73, "f5": 0x74, "f6": 0x75,
    "f11": 0x7A, "f12": 0x7B,
}


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    process_name: str
    rect: tuple[int, int, int, int]  # x, y, width, height

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class UiElement:
    element_id: str
    control_type: str
    name: str
    rect: tuple[int, int, int, int]  # x, y, w, h

    @property
    def center(self) -> tuple[int, int]:
        return (self.rect[0] + self.rect[2] // 2, self.rect[1] + self.rect[3] // 2)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "center": list(self.center)}


@dataclass(frozen=True)
class ActionResult:
    tool_name: str
    ok: bool
    status: str
    detail: str
    risk_level: str
    change_score: float = 0.0
    verified: bool = False
    data: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_action_risk(
    tool_name: str,
    args: dict[str, Any] | None = None,
    *,
    active_window_title: str = "",
    target_element_name: str = "",
) -> str:
    """Return ``read_only``, ``reversible_ui``, ``sensitive_side_effect``, or ``blocked``."""
    a = args or {}
    t = (tool_name or "").strip().lower()
    if t in {"describe_screen", "list_windows", "inspect_ui_tree", "screenshot", "segment_screen"}:
        return "read_only"
    if t == "type_text":
        low_txt = str(a.get("text", "")).lower()
        if any(h in low_txt for h in _BLOCKED_TEXT_HINTS):
            return "blocked"
        win_low = active_window_title.lower()
        if any(h in win_low for h in _SENSITIVE_WINDOW_HINTS):
            return "sensitive_side_effect"
        return "reversible_ui"
    if t == "press_keys":
        combo = str(a.get("combo", "")).lower()
        win_low = active_window_title.lower()
        if any(h in win_low for h in _SENSITIVE_WINDOW_HINTS) and "enter" in combo:
            return "sensitive_side_effect"
        if combo in {"alt+f4", "ctrl+w", "win+r", "ctrl+shift+delete"}:
            return "sensitive_side_effect"
        return "reversible_ui"
    if t == "launch_app":
        name = str(a.get("app_name", "")).strip().lower()
        if name not in ALLOWED_APPS:
            return "blocked"
        return "reversible_ui"
    if t in {"click_element", "click_at"}:
        lbl = f"{target_element_name} {a.get('label', '')}".lower()
        if any(h in lbl for h in _SENSITIVE_ELEMENT_HINTS):
            return "sensitive_side_effect"
        win_low = active_window_title.lower()
        if "cvat" in win_low and any(h in lbl for h in ("save", "delete", "finish", "accept", "approve")):
            return "sensitive_side_effect"
        return "reversible_ui"
    if t in {"focus_window", "scroll", "drag_box"}:
        return "reversible_ui"
    return "blocked"


def compute_change_score(before_rgb: np.ndarray, after_rgb: np.ndarray) -> float:
    """Normalized visual change score in [0.0, 1.0] between two RGB screenshots."""
    if before_rgb.size == 0 or after_rgb.size == 0:
        return 0.0
    if before_rgb.shape != after_rgb.shape:
        return 1.0
    # Downsample for fast, noise-tolerant diffing.
    b = before_rgb[::4, ::4].astype(np.int16)
    a = after_rgb[::4, ::4].astype(np.int16)
    diff = np.abs(a - b)
    changed_ratio = float(np.mean(np.max(diff, axis=-1) > 12))
    return round(changed_ratio, 4)


def _enable_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # PER_MONITOR_AWARE_V2
    except Exception:
        try:
            import ctypes

            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


class ComputerUseEngine:
    """Safe, DPI-aware Windows automation actuator with UIA + screenshot verification."""

    def __init__(
        self,
        *,
        screen_grabber: Callable[[], np.ndarray] | None = None,
        dry_run: bool = False,
    ) -> None:
        self._screen_grabber = screen_grabber
        self.dry_run = bool(dry_run)
        self._abort_event = threading.Event()
        self._last_elements: dict[str, UiElement] = {}
        _enable_dpi_awareness()

    def abort(self) -> None:
        """Global kill switch: halts pending actuation immediately."""
        self._abort_event.set()

    def reset_abort(self) -> None:
        self._abort_event.clear()

    @property
    def is_aborted(self) -> bool:
        return self._abort_event.is_set()

    def _check_abort(self) -> None:
        if self._abort_event.is_set():
            raise RuntimeError("Aborted by kill switch")

    def capture_screen_rgb(self) -> np.ndarray:
        if self._screen_grabber is not None:
            return self._screen_grabber()
        import mss

        with mss.mss() as sct:
            mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            shot = sct.grab(mon)
            return np.array(Image.frombytes("RGB", shot.size, shot.rgb))

    def list_windows(self) -> list[WindowInfo]:
        if sys.platform != "win32":
            return []
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        out: list[WindowInfo] = []
        EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _proc_name(hwnd: int) -> str:
            pid = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if not pid.value:
                return ""
            h = kernel32.OpenProcess(0x1000, False, pid.value)
            if not h:
                return ""
            try:
                buf = ctypes.create_unicode_buffer(512)
                sz = wintypes.DWORD(512)
                if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(sz)):
                    return buf.value.replace("\\", "/").rsplit("/", 1)[-1].lower()
                return ""
            finally:
                kernel32.CloseHandle(h)

        def _cb(hwnd, _lp):
            if not user32.IsWindowVisible(hwnd):
                return True
            ln = user32.GetWindowTextLengthW(hwnd)
            if ln <= 0:
                return True
            buf = ctypes.create_unicode_buffer(ln + 1)
            user32.GetWindowTextW(hwnd, buf, ln + 1)
            title = buf.value.strip()
            if not title:
                return True
            rect = wintypes.RECT()
            if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return True
            w, h = int(rect.right - rect.left), int(rect.bottom - rect.top)
            if w < 50 or h < 50:
                return True
            out.append(WindowInfo(int(hwnd), title, _proc_name(hwnd), (int(rect.left), int(rect.top), w, h)))
            return True

        user32.EnumWindows(EnumWindowsProc(_cb), 0)
        return out

    def active_window_title(self) -> str:
        if sys.platform != "win32":
            return ""
        import ctypes

        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        ln = user32.GetWindowTextLengthW(hwnd)
        if ln <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(ln + 1)
        user32.GetWindowTextW(hwnd, buf, ln + 1)
        return buf.value.strip()

    def get_element(self, element_id: str) -> UiElement | None:
        return self._last_elements.get(element_id)

    def inspect_ui_tree(self, *, window_title: str = "", max_items: int = 40) -> list[UiElement]:
        """Inspect interactive UIA elements in the active or matching window."""
        if sys.platform != "win32":
            return []
        try:
            import uiautomation as auto

            with auto.UIAutomationInitializerInThread():
                root = None
                if window_title:
                    q = window_title.lower()
                    for w in auto.GetRootControl().GetChildren():
                        if q in (w.Name or "").lower():
                            root = w
                            break
                if root is None:
                    root = auto.GetForegroundControl()
                if root is None:
                    return []

                interesting = {
                    "ButtonControl", "EditControl", "DocumentControl", "HyperlinkControl",
                    "TabItemControl", "MenuItemControl", "ComboBoxControl", "CheckBoxControl",
                    "ListItemControl", "RadioButtonControl",
                }
                elements: list[UiElement] = []
                stack = [(root, 0)]
                while stack and len(elements) < max_items:
                    node, depth = stack.pop(0)
                    if depth > 6:
                        continue
                    try:
                        ctype = node.ControlTypeName
                        name = (node.Name or "").strip()
                        r = node.BoundingRectangle
                        if ctype in interesting and r.width() >= 8 and r.height() >= 8 and (name or ctype in {"EditControl", "DocumentControl"}):
                            eid = f"el_{len(elements)}"
                            elements.append(
                                UiElement(
                                    element_id=eid,
                                    control_type=ctype.replace("Control", ""),
                                    name=name[:120],
                                    rect=(int(r.left), int(r.top), int(r.width()), int(r.height())),
                                )
                            )
                        for ch in node.GetChildren()[:30]:
                            stack.append((ch, depth + 1))
                    except Exception:
                        continue
                self._last_elements = {e.element_id: e for e in elements}
                return elements
        except Exception:
            return []

    def focus_window(self, title_query: str) -> ActionResult:
        self._check_abort()
        q = (title_query or "").strip().lower()
        wins = [w for w in self.list_windows() if q and (q in w.title.lower() or q in w.process_name.lower())]
        if not wins:
            return ActionResult("focus_window", False, "not_found", f"No visible window matching {title_query!r}", "reversible_ui")
        target = wins[0]
        if self.dry_run or sys.platform != "win32":
            return ActionResult("focus_window", True, "dry_run", f"Would focus {target.title}", "reversible_ui", data=target.to_dict())
        import ctypes

        user32 = ctypes.windll.user32
        user32.ShowWindow(target.hwnd, 9)  # SW_RESTORE
        user32.SetForegroundWindow(target.hwnd)
        time.sleep(0.25)
        now_title = self.active_window_title()
        verified = q in now_title.lower() or target.title.lower() in now_title.lower()
        return ActionResult(
            "focus_window",
            verified,
            "ok" if verified else "unverified",
            f"Active window is now {now_title!r}" if verified else f"Focus request sent; foreground is {now_title!r}",
            "reversible_ui",
            change_score=1.0 if verified else 0.0,
            verified=verified,
            data={"target": target.to_dict(), "active_title": now_title},
        )

    def _send_mouse(self, flags: int, wheel_delta: int = 0) -> None:
        import ctypes
        from ctypes import wintypes

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [
                ("dx", wintypes.LONG), ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
            ]

        class _U(ctypes.Union):
            _fields_ = [("mi", MOUSEINPUT)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("u", _U)]

        inp = INPUT(type=0, u=_U(mi=MOUSEINPUT(0, 0, wheel_delta & 0xFFFFFFFF, flags, 0, None)))
        ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

    def _send_key_vk(self, vk: int, *, key_up: bool = False) -> None:
        import ctypes
        from ctypes import wintypes

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
            ]

        class _U(ctypes.Union):
            _fields_ = [("ki", KEYBDINPUT)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("u", _U)]

        flags = 0x0002 if key_up else 0
        inp = INPUT(type=1, u=_U(ki=KEYBDINPUT(vk, 0, flags, 0, None)))
        ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

    def _send_unicode_char(self, ch: str) -> None:
        import ctypes
        from ctypes import wintypes

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
            ]

        class _U(ctypes.Union):
            _fields_ = [("ki", KEYBDINPUT)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("u", _U)]

        code = ord(ch)
        for flags in (0x0004, 0x0004 | 0x0002):  # KEYEVENTF_UNICODE (+ KEYUP)
            inp = INPUT(type=1, u=_U(ki=KEYBDINPUT(0, code, flags, 0, None)))
            ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

    def click_at(self, x: int, y: int, *, button: str = "left", double: bool = False, label: str = "") -> ActionResult:
        self._check_abort()
        risk = classify_action_risk("click_at", {"label": label}, active_window_title=self.active_window_title(), target_element_name=label)
        if self.dry_run or sys.platform != "win32":
            return ActionResult("click_at", True, "dry_run", f"Would click ({x},{y}) [{button}]", risk)
        import ctypes

        before = self.capture_screen_rgb()
        ctypes.windll.user32.SetCursorPos(int(x), int(y))
        time.sleep(0.06)
        down_flag, up_flag = (0x0008, 0x0010) if button == "right" else (0x0002, 0x0004)
        for _ in range(2 if double else 1):
            self._check_abort()
            self._send_mouse(down_flag)
            time.sleep(0.03)
            self._send_mouse(up_flag)
            time.sleep(0.05)
        time.sleep(0.25)
        after = self.capture_screen_rgb()
        score = compute_change_score(before, after)
        return ActionResult(
            "click_at", True, "ok", f"Clicked ({x}, {y})", risk,
            change_score=score, verified=score >= 0.002,
            data={"x": int(x), "y": int(y), "button": button, "double": double},
        )

    def click_element(self, element_id: str, *, button: str = "left", double: bool = False) -> ActionResult:
        el = self._last_elements.get(element_id)
        if el is None:
            return ActionResult("click_element", False, "not_found", f"Element {element_id!r} not in latest UI tree; run inspect_ui_tree first.", "reversible_ui")
        cx, cy = el.center
        res = self.click_at(cx, cy, button=button, double=double, label=el.name)
        return ActionResult(
            "click_element", res.ok, res.status, f"Clicked {el.control_type} {el.name!r} at ({cx}, {cy})",
            res.risk_level, change_score=res.change_score, verified=res.verified,
            data={"element": el.to_dict()},
        )

    def type_text(self, text: str, *, interval_ms: int = 8) -> ActionResult:
        self._check_abort()
        risk = classify_action_risk("type_text", {"text": text}, active_window_title=self.active_window_title())
        if risk == "blocked":
            return ActionResult("type_text", False, "blocked", "Blocked sensitive secret/credential text input.", risk)
        if self.dry_run or sys.platform != "win32":
            return ActionResult("type_text", True, "dry_run", f"Would type {len(text)} chars", risk)
        before = self.capture_screen_rgb()
        for ch in text:
            self._check_abort()
            if ch == "\n":
                self._send_key_vk(0x0D, key_up=False)
                self._send_key_vk(0x0D, key_up=True)
            else:
                self._send_unicode_char(ch)
            if interval_ms > 0:
                time.sleep(interval_ms / 1000.0)
        time.sleep(0.25)
        after = self.capture_screen_rgb()
        score = compute_change_score(before, after)
        return ActionResult("type_text", True, "ok", f"Typed {len(text)} characters", risk, change_score=score, verified=score >= 0.001)

    def press_keys(self, combo: str) -> ActionResult:
        self._check_abort()
        risk = classify_action_risk("press_keys", {"combo": combo}, active_window_title=self.active_window_title())
        parts = [p.strip().lower() for p in (combo or "").split("+") if p.strip()]
        vks: list[int] = []
        for p in parts:
            if p in _KEY_VK:
                vks.append(_KEY_VK[p])
            elif len(p) == 1 and p.isascii() and p.isalnum():
                vks.append(ord(p.upper()))
            else:
                return ActionResult("press_keys", False, "invalid", f"Unknown key token: {p!r}", risk)
        if self.dry_run or sys.platform != "win32":
            return ActionResult("press_keys", True, "dry_run", f"Would press {combo}", risk)
        before = self.capture_screen_rgb()
        pressed: list[int] = []
        try:
            for vk in vks:
                self._check_abort()
                self._send_key_vk(vk, key_up=False)
                pressed.append(vk)
                time.sleep(0.02)
        finally:
            for vk in reversed(pressed):
                self._send_key_vk(vk, key_up=True)
                time.sleep(0.01)
        time.sleep(0.25)
        after = self.capture_screen_rgb()
        score = compute_change_score(before, after)
        return ActionResult("press_keys", True, "ok", f"Pressed {combo}", risk, change_score=score, verified=score >= 0.002)

    def scroll(self, clicks: int = -3, *, x: int | None = None, y: int | None = None) -> ActionResult:
        self._check_abort()
        if self.dry_run or sys.platform != "win32":
            return ActionResult("scroll", True, "dry_run", f"Would scroll {clicks}", "reversible_ui")
        import ctypes

        before = self.capture_screen_rgb()
        if x is not None and y is not None:
            ctypes.windll.user32.SetCursorPos(int(x), int(y))
        self._send_mouse(0x0800, wheel_delta=int(clicks) * 120)
        time.sleep(0.2)
        after = self.capture_screen_rgb()
        score = compute_change_score(before, after)
        return ActionResult("scroll", True, "ok", f"Scrolled {clicks} notches", "reversible_ui", change_score=score, verified=score >= 0.002)

    def drag_box(self, x1: int, y1: int, x2: int, y2: int, *, steps: int = 12) -> ActionResult:
        self._check_abort()
        if self.dry_run or sys.platform != "win32":
            return ActionResult("drag_box", True, "dry_run", f"Would drag ({x1},{y1})->({x2},{y2})", "reversible_ui")
        import ctypes

        before = self.capture_screen_rgb()
        ctypes.windll.user32.SetCursorPos(int(x1), int(y1))
        time.sleep(0.05)
        self._send_mouse(0x0002)
        try:
            for i in range(1, max(1, steps) + 1):
                self._check_abort()
                nx = int(round(x1 + (x2 - x1) * (i / steps)))
                ny = int(round(y1 + (y2 - y1) * (i / steps)))
                ctypes.windll.user32.SetCursorPos(nx, ny)
                time.sleep(0.018)
        finally:
            self._send_mouse(0x0004)
        time.sleep(0.2)
        after = self.capture_screen_rgb()
        score = compute_change_score(before, after)
        return ActionResult(
            "drag_box", True, "ok", f"Dragged box ({x1},{y1}) -> ({x2},{y2})", "reversible_ui",
            change_score=score, verified=score >= 0.002,
        )

    def launch_app(self, app_name: str) -> ActionResult:
        self._check_abort()
        key = (app_name or "").strip().lower()
        target = ALLOWED_APPS.get(key)
        if target is None:
            return ActionResult(
                "launch_app", False, "blocked",
                f"App {app_name!r} is not in allow-list ({', '.join(sorted(ALLOWED_APPS))}).",
                "blocked",
            )
        if self.dry_run or sys.platform != "win32":
            return ActionResult("launch_app", True, "dry_run", f"Would launch {target}", "reversible_ui")
        before = self.capture_screen_rgb()
        if os.path.isabs(target) and not os.path.isfile(target):
            return ActionResult("launch_app", False, "not_found", f"Executable not found: {target}", "reversible_ui")
        subprocess.Popen([target], creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
        time.sleep(1.0)
        after = self.capture_screen_rgb()
        score = compute_change_score(before, after)
        return ActionResult(
            "launch_app", True, "ok", f"Launched {key}", "reversible_ui",
            change_score=score, verified=score >= 0.005, data={"app": key, "active_title": self.active_window_title()},
        )
