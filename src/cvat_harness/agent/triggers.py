"""Summoning: double right-click anywhere, or a hotkey. Pure detector logic is tested; the global
listeners need pynput and a desktop session (Windows target)."""
from __future__ import annotations

import time
from typing import Callable, Optional


class DoubleClickDetector:
    def __init__(self, interval: float = 0.4, max_move: int = 10):
        self.interval, self.max_move = interval, max_move
        self._last: Optional[tuple[float, int, int]] = None

    def feed(self, x: int, y: int, t: Optional[float] = None) -> bool:
        """Call on every right-button press. True when it completes a double click."""
        t = time.monotonic() if t is None else t
        if self._last and t - self._last[0] <= self.interval \
                and abs(x - self._last[1]) <= self.max_move and abs(y - self._last[2]) <= self.max_move:
            self._last = None
            return True
        self._last = (t, x, y)
        return False


def start_triggers(on_summon: Callable[[], None], hotkey: str = "<ctrl>+<alt>+j",
                   on_push_to_talk: Optional[Callable[[], None]] = None, ptt_hotkey: str = "<ctrl>+<alt>+k"):
    """Starts background listeners. Returns objects with .stop(). Note: the browser's right-click menu
    still opens on the double right-click; the hotkey avoids that."""
    from pynput import keyboard, mouse
    det = DoubleClickDetector()

    def on_click(x, y, button, pressed):
        if pressed and button == mouse.Button.right and det.feed(int(x), int(y)):
            on_summon()

    ml = mouse.Listener(on_click=on_click)
    hot = {hotkey: on_summon}
    if on_push_to_talk:
        hot[ptt_hotkey] = on_push_to_talk
    kl = keyboard.GlobalHotKeys(hot)
    ml.start(); kl.start()
    return ml, kl
