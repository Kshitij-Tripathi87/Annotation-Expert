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
import queue as stdlib_queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from PIL import Image


def _build_win32_input_types():
    """Return 64-bit-ABI-correct Win32 INPUT union (sizeof(INPUT) == 40 on x64)."""
    import ctypes
    from ctypes import wintypes

    ulong_ptr = ctypes.c_size_t

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ulong_ptr),
        ]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ulong_ptr),
        ]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("u", _INPUT_UNION)]

    return INPUT, MOUSEINPUT, KEYBDINPUT, _INPUT_UNION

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


_EXTENDED_VKS = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E}


class FocusLostError(RuntimeError):
    """Foreground window no longer matches the authorized target HWND."""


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
        self._pending_queue: stdlib_queue.Queue[tuple[str, Callable[[], ActionResult]]] = stdlib_queue.Queue()
        self._dropped_queued_count = 0
        _enable_dpi_awareness()

    def abort(self) -> int:
        """Global kill switch: halts active actuation and drains all queued inputs."""
        self._abort_event.set()
        dropped = 0
        while True:
            try:
                self._pending_queue.get_nowait()
                dropped += 1
            except stdlib_queue.Empty:
                break
        self._dropped_queued_count += dropped
        return dropped

    def reset_abort(self) -> None:
        self._abort_event.clear()
        self._dropped_queued_count = 0

    @property
    def dropped_queued_count(self) -> int:
        return self._dropped_queued_count

    @property
    def is_aborted(self) -> bool:
        return self._abort_event.is_set()

    def _check_abort(self) -> None:
        if self._abort_event.is_set():
            raise RuntimeError("Aborted by kill switch")

    def enqueue_action(self, label: str, fn: Callable[[], ActionResult]) -> None:
        """Queue a sequential input action; never runs if abort() fires before dispatch."""
        self._pending_queue.put((label, fn))

    def drain_queue(self) -> list[ActionResult]:
        """Execute queued actions in order, halting and dropping remainder on abort or focus loss."""
        results: list[ActionResult] = []
        while not self._pending_queue.empty():
            if self._abort_event.is_set():
                self.abort()
                break
            try:
                label, fn = self._pending_queue.get_nowait()
            except stdlib_queue.Empty:
                break
            try:
                res = fn()
                results.append(res)
                if res.status in {"aborted", "focus_lost"}:
                    dropped = 0
                    while True:
                        try:
                            self._pending_queue.get_nowait()
                            dropped += 1
                        except stdlib_queue.Empty:
                            break
                    self._dropped_queued_count += dropped
                    break
            except Exception as exc:
                if self._abort_event.is_set() or isinstance(exc, FocusLostError):
                    status = "aborted" if self._abort_event.is_set() else "focus_lost"
                    results.append(ActionResult(label, False, status, str(exc), "reversible_ui"))
                    dropped = 0
                    while True:
                        try:
                            self._pending_queue.get_nowait()
                            dropped += 1
                        except stdlib_queue.Empty:
                            break
                    self._dropped_queued_count += dropped
                    break
                results.append(ActionResult(label, False, "error", str(exc), "reversible_ui"))
        return results

    def capture_screen_rgb(self) -> np.ndarray:
        if self._screen_grabber is not None:
            return self._screen_grabber()
        import mss

        with mss.mss() as sct:
            mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            shot = sct.grab(mon)
            return np.array(Image.frombytes("RGB", shot.size, shot.rgb))

    def capture_region_rgb(self, rect: tuple[int, int, int, int]) -> np.ndarray:
        """Capture an exact screen region (x, y, w, h) in memory for target-scoped diff verification."""
        if self._screen_grabber is not None:
            return self._screen_grabber()
        import mss

        x, y, w, h = rect
        with mss.mss() as sct:
            shot = sct.grab({"left": int(x), "top": int(y), "width": max(1, int(w)), "height": max(1, int(h))})
            return np.array(Image.frombytes("RGB", shot.size, shot.rgb))

    def get_window_rect(self, hwnd: int) -> tuple[int, int, int, int] | None:
        if sys.platform != "win32" or not hwnd:
            return None
        import ctypes
        from ctypes import wintypes

        rect = wintypes.RECT()
        if not ctypes.windll.user32.GetWindowRect(int(hwnd), ctypes.byref(rect)):
            return None
        w, h = int(rect.right - rect.left), int(rect.bottom - rect.top)
        if w <= 0 or h <= 0:
            return None
        return (int(rect.left), int(rect.top), w, h)

    def capture_window_rgb(self, hwnd: int | None = None) -> np.ndarray:
        if hwnd is not None:
            r = self.get_window_rect(hwnd)
            if r is not None:
                return self.capture_region_rgb(r)
        return self.capture_screen_rgb()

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

    def _check_target_hwnd(self, target_hwnd: int | None) -> None:
        if target_hwnd is None or self.dry_run or sys.platform != "win32":
            return
        import ctypes

        user32 = ctypes.windll.user32
        hwnd = int(target_hwnd)
        if not user32.IsWindow(hwnd):
            raise FocusLostError(f"Target window hwnd={hwnd} no longer exists")
        if user32.IsIconic(hwnd):
            raise FocusLostError(f"Target window hwnd={hwnd} is minimized")
        fg = int(user32.GetForegroundWindow() or 0)
        if fg != hwnd:
            raise FocusLostError(f"Foreground window changed from target hwnd={hwnd} to hwnd={fg}")

    def inspect_ui_tree(self, *, window_title: str = "", hwnd: int | None = None, max_items: int = 60, max_depth: int = 10) -> list[UiElement]:
        """Inspect interactive UIA elements in the active or matching window.

        When ``hwnd`` is explicitly supplied, never falls back to the foreground window.
        """
        if sys.platform != "win32":
            return []
        try:
            import uiautomation as auto

            with auto.UIAutomationInitializerInThread():
                root = None
                if hwnd is not None:
                    try:
                        root = auto.ControlFromHandle(int(hwnd))
                    except Exception:
                        return []
                    if root is None:
                        return []
                elif window_title:
                    q = window_title.lower()
                    for w in auto.GetRootControl().GetChildren():
                        if q in (w.Name or "").lower():
                            root = w
                            break
                    if root is None:
                        return []
                else:
                    root = auto.GetForegroundControl()
                if root is None:
                    return []

                interesting = {
                    "ButtonControl", "EditControl", "DocumentControl", "HyperlinkControl",
                    "TabItemControl", "MenuItemControl", "ComboBoxControl", "CheckBoxControl",
                    "ListItemControl", "RadioButtonControl", "ScrollBarControl",
                }
                elements: list[UiElement] = []
                stack = [(root, 0)]
                while stack and len(elements) < max_items:
                    node, depth = stack.pop(0)
                    if depth > max_depth:
                        continue
                    try:
                        ctype = node.ControlTypeName
                        name = (node.Name or "").strip()
                        r = node.BoundingRectangle
                        if ctype in interesting and r.width() >= 8 and r.height() >= 8 and (name or ctype in {"EditControl", "DocumentControl", "ScrollBarControl"}):
                            eid = f"el_{len(elements)}"
                            elements.append(
                                UiElement(
                                    element_id=eid,
                                    control_type=ctype.replace("Control", ""),
                                    name=name[:120],
                                    rect=(int(r.left), int(r.top), int(r.width()), int(r.height())),
                                )
                            )
                        for ch in node.GetChildren()[:40]:
                            stack.append((ch, depth + 1))
                    except Exception:
                        continue
                self._last_elements = {e.element_id: e for e in elements}
                return elements
        except Exception:
            return []

    def read_editor_state(self, *, hwnd: int | None = None, window_title: str = "") -> dict[str, Any]:
        """Read actual text, selected text, and vertical scroll state from an editor via UIA.

        When ``hwnd`` is explicitly supplied, never falls back to the foreground window.
        """
        if sys.platform != "win32":
            return {"found": False}
        import uiautomation as auto

        with auto.UIAutomationInitializerInThread():
            root = None
            if hwnd is not None:
                try:
                    root = auto.ControlFromHandle(int(hwnd))
                except Exception:
                    return {"found": False}
                if root is None:
                    return {"found": False}
            elif window_title:
                q = window_title.lower()
                for w in auto.GetRootControl().GetChildren():
                    if q in (w.Name or "").lower():
                        root = w
                        break
                if root is None:
                    return {"found": False}
            else:
                root = auto.GetForegroundControl()
            if root is None:
                return {"found": False}

            editor = None
            stack = [(root, 0)]
            while stack:
                node, depth = stack.pop(0)
                if depth > 12:
                    continue
                try:
                    if node.ControlTypeName in {"DocumentControl", "EditControl"}:
                        r = node.BoundingRectangle
                        if r.width() >= 40 and r.height() >= 40:
                            editor = node
                            break
                    for ch in node.GetChildren()[:40]:
                        stack.append((ch, depth + 1))
                except Exception:
                    continue
            if editor is None:
                return {"found": False}

            r = editor.BoundingRectangle
            full_text = ""
            selected_text = ""
            vertically_scrollable = False
            vertical_scroll_percent = -1.0
            try:
                tp = editor.GetTextPattern()
                if tp is not None:
                    doc_range = tp.DocumentRange
                    if doc_range is not None:
                        full_text = doc_range.GetText(-1) or ""
                    sel = tp.GetSelection()
                    if sel:
                        selected_text = "".join((sr.GetText(-1) or "") for sr in sel)
            except Exception:
                pass
            if not full_text:
                try:
                    vp = editor.GetValuePattern()
                    if vp is not None:
                        full_text = vp.Value or ""
                except Exception:
                    pass
            try:
                sp = editor.GetScrollPattern()
                if sp is not None:
                    vertically_scrollable = bool(sp.VerticallyScrollable)
                    vertical_scroll_percent = float(sp.VerticalScrollPercent)
            except Exception:
                pass
            return {
                "found": True,
                "control_type": editor.ControlTypeName,
                "name": (editor.Name or "").strip(),
                "rect": [int(r.left), int(r.top), int(r.width()), int(r.height())],
                "full_text": full_text,
                "selected_text": selected_text,
                "vertically_scrollable": vertically_scrollable,
                "vertical_scroll_percent": round(vertical_scroll_percent, 2),
            }

    def focus_window(self, title_query: str = "", *, hwnd: int | None = None) -> ActionResult:
        self._check_abort()
        target: WindowInfo | None = None
        if hwnd is not None:
            wins = [w for w in self.list_windows() if w.hwnd == int(hwnd)]
            target = wins[0] if wins else None
        else:
            q = (title_query or "").strip().lower()
            wins = [w for w in self.list_windows() if q and (q in w.title.lower() or q in w.process_name.lower())]
            target = wins[0] if wins else None
        if target is None:
            return ActionResult("focus_window", False, "not_found", f"No visible window matching {title_query or hwnd!r}", "reversible_ui")
        if self.dry_run or sys.platform != "win32":
            return ActionResult("focus_window", True, "dry_run", f"Would focus {target.title}", "reversible_ui", data=target.to_dict())
        import ctypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        fg_hwnd = user32.GetForegroundWindow()
        cur_tid = kernel32.GetCurrentThreadId()
        fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
        attached = False
        try:
            if fg_tid and fg_tid != cur_tid:
                attached = bool(user32.AttachThreadInput(fg_tid, cur_tid, True))
            user32.ShowWindow(target.hwnd, 9)  # SW_RESTORE
            user32.BringWindowToTop(target.hwnd)
            user32.SetForegroundWindow(target.hwnd)
        finally:
            if attached:
                user32.AttachThreadInput(fg_tid, cur_tid, False)
        time.sleep(0.25)
        now_hwnd = int(user32.GetForegroundWindow() or 0)
        now_title = self.active_window_title()
        verified = now_hwnd == target.hwnd or (
            bool(title_query) and title_query.strip().lower() in now_title.lower()
        )
        return ActionResult(
            "focus_window",
            verified,
            "ok" if verified else "unverified",
            f"Active window is now {now_title!r}" if verified else f"Focus request sent; foreground is {now_title!r}",
            "reversible_ui",
            change_score=1.0 if verified else 0.0,
            verified=verified,
            data={"target": target.to_dict(), "active_hwnd": now_hwnd, "active_title": now_title},
        )

    def _send_inputs(self, inputs: list[Any], label: str) -> int:
        import ctypes

        if not inputs:
            return 0
        INPUT = type(inputs[0])
        arr = (INPUT * len(inputs))(*inputs)
        sent = int(ctypes.windll.user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT)))
        if sent != len(inputs):
            raise OSError(
                f"SendInput({label}) returned {sent}/{len(inputs)} "
                f"(sizeof={ctypes.sizeof(INPUT)}, err={ctypes.GetLastError()})"
            )
        return sent

    def _send_mouse(self, flags: int, wheel_delta: int = 0) -> int:
        INPUT, MOUSEINPUT, _KI, _U = _build_win32_input_types()
        inp = INPUT(type=0, u=_U(mi=MOUSEINPUT(0, 0, wheel_delta & 0xFFFFFFFF, flags, 0, 0)))
        return self._send_inputs([inp], "mouse")

    def _send_key_vk(self, vk: int, *, key_up: bool = False) -> int:
        import ctypes

        INPUT, _MI, KEYBDINPUT, _U = _build_win32_input_types()
        scan = int(ctypes.windll.user32.MapVirtualKeyW(int(vk), 0))
        flags = 0x0001 if int(vk) in _EXTENDED_VKS else 0  # KEYEVENTF_EXTENDEDKEY
        if key_up:
            flags |= 0x0002
        inp = INPUT(type=1, u=_U(ki=KEYBDINPUT(int(vk), scan, flags, 0, 0)))
        return self._send_inputs([inp], f"vk={vk}")

    def _send_unicode_char(self, ch: str, *, hold_s: float = 0.004) -> int:
        INPUT, _MI, KEYBDINPUT, _U = _build_win32_input_types()
        code = ord(ch)
        if code > 0xFFFF:
            # Encode supplementary code points (e.g., emoji) as UTF-16 surrogate pairs.
            units = ch.encode("utf-16-le")
            codes = [int.from_bytes(units[i:i + 2], "little") for i in range(0, len(units), 2)]
        else:
            codes = [code]
        total = 0
        for u16 in codes:
            down = INPUT(type=1, u=_U(ki=KEYBDINPUT(0, u16, 0x0004, 0, 0)))
            up = INPUT(type=1, u=_U(ki=KEYBDINPUT(0, u16, 0x0004 | 0x0002, 0, 0)))
            try:
                total += self._send_inputs([down], f"unicode_down={code}")
                if hold_s > 0:
                    time.sleep(hold_s)
            finally:
                total += self._send_inputs([up], f"unicode_up={code}")
            time.sleep(0.016)  # Allow WinUI/TSF TranslateMessage to drain VK_PACKET slot.
        return total

    def _send_char(self, ch: str, *, hold_s: float = 0.004) -> int:
        """Send a character using hardware VK + scan code with real down/hold/up pacing.

        WinUI 3 / RichEditD2DPT (Windows 11 Notepad) can drop characters or lose Shift
        when key-down and key-up share a single zero-duration SendInput batch, and can
        overwrite adjacent characters when KEYEVENTF_UNICODE (VK_PACKET) fires too fast.
        """
        import ctypes

        user32 = ctypes.windll.user32
        if ch == "\n":
            sent = 0
            try:
                sent += self._send_key_vk(0x0D, key_up=False)
                if hold_s > 0:
                    time.sleep(hold_s)
            finally:
                sent += self._send_key_vk(0x0D, key_up=True)
            # WinUI 3 / RichEdit processes paragraph break + auto-format asynchronously;
            # settling briefly prevents dropping Shift on the first capital of the next line.
            time.sleep(0.016)
            return sent
        if ch == "\t":
            sent = 0
            try:
                sent += self._send_key_vk(0x09, key_up=False)
                if hold_s > 0:
                    time.sleep(hold_s)
            finally:
                sent += self._send_key_vk(0x09, key_up=True)
            return sent

        packed = int(user32.VkKeyScanW(ctypes.c_wchar(ch))) if ord(ch) <= 0xFFFF else -1
        if ctypes.c_short(packed).value != -1:
            vk = packed & 0xFF
            shift_state = (packed >> 8) & 0xFF
        else:
            vk = 0xFF
            shift_state = 0xFF
        if vk != 0xFF and shift_state in (0, 1):
            INPUT, _MI, KEYBDINPUT, _U = _build_win32_input_types()
            scan = int(user32.MapVirtualKeyW(vk, 0))
            need_shift = bool(shift_state & 1)
            shift_vk = 0xA0  # VK_LSHIFT (hardware left shift)
            shift_scan = int(user32.MapVirtualKeyW(shift_vk, 0)) if need_shift else 0
            shift_held = False
            key_held = False
            sent = 0
            try:
                if need_shift:
                    sent += self._send_inputs([INPUT(type=1, u=_U(ki=KEYBDINPUT(shift_vk, shift_scan, 0, 0, 0)))], "lshift_down")
                    shift_held = True
                    time.sleep(max(hold_s, 0.012))
                sent += self._send_inputs([INPUT(type=1, u=_U(ki=KEYBDINPUT(vk, scan, 0, 0, 0)))], f"char_down_vk={vk}")
                key_held = True
                if hold_s > 0:
                    time.sleep(hold_s)
            finally:
                if key_held:
                    sent += self._send_inputs([INPUT(type=1, u=_U(ki=KEYBDINPUT(vk, scan, 0x0002, 0, 0)))], f"char_up_vk={vk}")
                if shift_held:
                    if hold_s > 0:
                        time.sleep(hold_s)
                    sent += self._send_inputs([INPUT(type=1, u=_U(ki=KEYBDINPUT(shift_vk, shift_scan, 0x0002, 0, 0)))], "lshift_up")
            return sent
        return self._send_unicode_char(ch, hold_s=hold_s)

    def click_at(self, x: int, y: int, *, button: str = "left", double: bool = False, label: str = "", target_hwnd: int | None = None) -> ActionResult:
        self._check_abort()
        risk = classify_action_risk("click_at", {"label": label}, active_window_title=self.active_window_title(), target_element_name=label)
        if self.dry_run or sys.platform != "win32":
            return ActionResult("click_at", True, "dry_run", f"Would click ({x},{y}) [{button}]", risk)
        import ctypes

        try:
            self._check_target_hwnd(target_hwnd)
            before = self.capture_window_rgb(target_hwnd)
            ctypes.windll.user32.SetCursorPos(int(x), int(y))
            time.sleep(0.06)
            down_flag, up_flag = (0x0008, 0x0010) if button == "right" else (0x0002, 0x0004)
            for _ in range(2 if double else 1):
                self._check_abort()
                self._check_target_hwnd(target_hwnd)
                self._send_mouse(down_flag)
                time.sleep(0.03)
                self._send_mouse(up_flag)
                time.sleep(0.05)
        except FocusLostError as exc:
            return ActionResult("click_at", False, "focus_lost", str(exc), risk)
        time.sleep(0.25)
        after = self.capture_window_rgb(target_hwnd)
        score = compute_change_score(before, after)
        return ActionResult(
            "click_at", True, "ok", f"Clicked ({x}, {y})", risk,
            change_score=score, verified=score >= 0.0005,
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

    def type_text(self, text: str, *, interval_ms: int = 8, target_hwnd: int | None = None) -> ActionResult:
        self._check_abort()
        risk = classify_action_risk("type_text", {"text": text}, active_window_title=self.active_window_title())
        if risk == "blocked":
            return ActionResult("type_text", False, "blocked", "Blocked sensitive secret/credential text input.", risk)
        if self.dry_run or sys.platform != "win32":
            return ActionResult("type_text", True, "dry_run", f"Would type {len(text)} chars", risk)
        typed_chars = 0
        try:
            self._check_target_hwnd(target_hwnd)
            before = self.capture_window_rgb(target_hwnd)
            normalized = text.replace("\r\n", "\n").replace("\r", "\n")
            for ch in normalized:
                self._check_abort()
                self._check_target_hwnd(target_hwnd)
                self._send_char(ch)
                typed_chars += 1
                if interval_ms > 0:
                    time.sleep(interval_ms / 1000.0)
        except FocusLostError as exc:
            return ActionResult(
                "type_text", False, "focus_lost", str(exc), risk,
                data={"typed_chars": typed_chars},
            )
        time.sleep(0.25)
        after = self.capture_window_rgb(target_hwnd)
        score = compute_change_score(before, after)
        return ActionResult(
            "type_text", True, "ok", f"Typed {typed_chars} characters", risk,
            change_score=score, verified=score >= 0.0005, data={"typed_chars": typed_chars},
        )

    def press_keys(self, combo: str, *, target_hwnd: int | None = None) -> ActionResult:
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
        pressed: list[int] = []
        try:
            self._check_target_hwnd(target_hwnd)
            before = self.capture_window_rgb(target_hwnd)
            for vk in vks:
                self._check_abort()
                self._check_target_hwnd(target_hwnd)
                self._send_key_vk(vk, key_up=False)
                pressed.append(vk)
                time.sleep(0.03)
        except FocusLostError as exc:
            return ActionResult("press_keys", False, "focus_lost", str(exc), risk)
        finally:
            for vk in reversed(pressed):
                self._send_key_vk(vk, key_up=True)
                time.sleep(0.015)
        time.sleep(0.25)
        after = self.capture_window_rgb(target_hwnd)
        score = compute_change_score(before, after)
        return ActionResult("press_keys", True, "ok", f"Pressed {combo}", risk, change_score=score, verified=score >= 0.0005)

    def scroll(self, clicks: int = -3, *, x: int | None = None, y: int | None = None, target_hwnd: int | None = None) -> ActionResult:
        self._check_abort()
        if self.dry_run or sys.platform != "win32":
            return ActionResult("scroll", True, "dry_run", f"Would scroll {clicks}", "reversible_ui")
        import ctypes

        try:
            self._check_target_hwnd(target_hwnd)
            before = self.capture_window_rgb(target_hwnd)
            if x is not None and y is not None:
                ctypes.windll.user32.SetCursorPos(int(x), int(y))
                time.sleep(0.05)
            self._send_mouse(0x0800, wheel_delta=int(clicks) * 120)
        except FocusLostError as exc:
            return ActionResult("scroll", False, "focus_lost", str(exc), "reversible_ui")
        time.sleep(0.3)
        after = self.capture_window_rgb(target_hwnd)
        score = compute_change_score(before, after)
        return ActionResult("scroll", True, "ok", f"Scrolled {clicks} notches", "reversible_ui", change_score=score, verified=score >= 0.001)

    def drag_box(self, x1: int, y1: int, x2: int, y2: int, *, steps: int = 12, target_hwnd: int | None = None) -> ActionResult:
        self._check_abort()
        if self.dry_run or sys.platform != "win32":
            return ActionResult("drag_box", True, "dry_run", f"Would drag ({x1},{y1})->({x2},{y2})", "reversible_ui")
        import ctypes

        mouse_down = False
        try:
            self._check_target_hwnd(target_hwnd)
            before = self.capture_window_rgb(target_hwnd)
            ctypes.windll.user32.SetCursorPos(int(x1), int(y1))
            time.sleep(0.06)
            self._send_mouse(0x0002)
            mouse_down = True
            for i in range(1, max(1, steps) + 1):
                self._check_abort()
                self._check_target_hwnd(target_hwnd)
                nx = int(round(x1 + (x2 - x1) * (i / steps)))
                ny = int(round(y1 + (y2 - y1) * (i / steps)))
                ctypes.windll.user32.SetCursorPos(nx, ny)
                time.sleep(0.02)
        except FocusLostError as exc:
            return ActionResult("drag_box", False, "focus_lost", str(exc), "reversible_ui")
        finally:
            if mouse_down:
                self._send_mouse(0x0004)
        time.sleep(0.25)
        after = self.capture_window_rgb(target_hwnd)
        score = compute_change_score(before, after)
        return ActionResult(
            "drag_box", True, "ok", f"Dragged box ({x1},{y1}) -> ({x2},{y2})", "reversible_ui",
            change_score=score, verified=score >= 0.0005,
        )

    def close_window(self, hwnd: int) -> bool:
        """Politely send WM_CLOSE to a specific window handle (never force-kills)."""
        if sys.platform != "win32" or not hwnd:
            return False
        import ctypes

        return bool(ctypes.windll.user32.PostMessageW(int(hwnd), 0x0010, 0, 0))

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
