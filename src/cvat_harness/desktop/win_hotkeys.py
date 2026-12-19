"""Global Windows hotkeys via RegisterHotKey (no keyboard hook, no key logging).

Binds ``Ctrl+Alt+J`` (summon) and ``Ctrl+Alt+K`` (push-to-talk) through Win32
``user32.RegisterHotKey`` on a daemon message-loop thread. Returns ``None`` on
non-Windows platforms. Callbacks should emit Qt signals rather than touching
widgets directly.
"""
from __future__ import annotations

import sys
import threading
from collections.abc import Callable

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
VK_J = 0x4A
VK_K = 0x4B
ID_SUMMON = 1
ID_TALK = 2


def start_windows_hotkeys(
    on_summon: Callable[[], None],
    on_talk: Callable[[], None] | None = None,
) -> threading.Thread | None:
    """Register global hotkeys on Windows; raises ``OSError`` if already claimed."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    bindings: list[tuple[int, int, Callable[[], None]]] = [(ID_SUMMON, VK_J, on_summon)]
    if on_talk is not None:
        bindings.append((ID_TALK, VK_K, on_talk))
    handlers = {hid: fn for hid, _vk, fn in bindings}

    ready = threading.Event()
    failed: list[int] = []

    def loop() -> None:
        mods = MOD_CONTROL | MOD_ALT | MOD_NOREPEAT
        for hid, vk, _fn in bindings:
            if not user32.RegisterHotKey(None, hid, mods, vk):
                failed.append(hid)
        ready.set()
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_HOTKEY and msg.wParam in handlers:
                handlers[msg.wParam]()
        for hid in handlers:
            user32.UnregisterHotKey(None, hid)

    thread = threading.Thread(target=loop, name="pvh-win-hotkeys", daemon=True)
    thread.start()
    ready.wait(timeout=2.0)
    if failed:
        raise OSError(f"Hotkey ID(s) {failed} are already in use by another application")
    return thread
