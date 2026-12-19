"""Thread-safe event bus. The session emits; the overlay and the audit log listen."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Event:
    kind: str
    data: dict[str, Any]
    ts: float = field(default_factory=time.time)


class EventBus:
    def __init__(self, keep: int = 500):
        self._subs: list[Callable[[Event], None]] = []
        self._lock = threading.Lock()
        self.history: list[Event] = []
        self._keep = keep

    def subscribe(self, fn: Callable[[Event], None]) -> None:
        with self._lock:
            self._subs.append(fn)

    def emit(self, kind: str, **data) -> Event:
        ev = Event(kind, data)
        with self._lock:
            self.history.append(ev)
            del self.history[:-self._keep]
            subs = list(self._subs)
        for fn in subs:
            try:
                fn(ev)
            except Exception:       # a broken listener must never stop the agent
                pass
        return ev
