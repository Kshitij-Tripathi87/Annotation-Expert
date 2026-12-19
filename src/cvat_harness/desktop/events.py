"""SSE event parser for live updates streamed from the hosted SaaS backend."""
from __future__ import annotations

import json
from collections.abc import Iterable

from ..server.contracts import EventEnvelope


def parse_sse_events(lines: Iterable[str]) -> list[EventEnvelope]:
    """Parse SSE text lines into validated EventEnvelope instances."""
    events: list[EventEnvelope] = []
    data_lines: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if data_lines:
                payload = json.loads("\n".join(data_lines))
                events.append(EventEnvelope.model_validate(payload))
                data_lines.clear()
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if data_lines:
        events.append(EventEnvelope.model_validate(json.loads("\n".join(data_lines))))
    return events
