"""What is on screen right now: task, job, frame, selected label.

A local vision model reads a screenshot and returns strict JSON. Screenshots stay on the machine and
are never written to disk by default. Whatever the model returns is validated; the user can override.
"""
from __future__ import annotations

import base64
import io
import json
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass
class ScreenContext:
    task_id: Optional[int] = None
    job_id: Optional[int] = None
    frame: Optional[int] = None
    selected_label: Optional[str] = None
    source: str = "unknown"          # vlm | manual | unknown

    def to_dict(self) -> dict:
        return {"task_id": self.task_id, "job_id": self.job_id, "frame": self.frame,
                "selected_label": self.selected_label, "source": self.source}


PROMPT = ("This is a screenshot of the CVAT annotation tool. Return ONLY a JSON object: "
          '{"task_id": int|null, "job_id": int|null, "frame": int|null, "selected_label": string|null}. '
          "Use null for anything you cannot read with certainty. Do not guess.")


def parse_context(d: Any) -> ScreenContext:
    if not isinstance(d, dict):
        return ScreenContext()
    def i(v):
        return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None
    lab = d.get("selected_label")
    return ScreenContext(i(d.get("task_id")), i(d.get("job_id")), i(d.get("frame")),
                         lab if isinstance(lab, str) and lab else None, source="vlm")


def grab_screen_png() -> bytes:
    """Windows/Linux/macOS screenshot via mss (lazy import)."""
    import mss
    from PIL import Image
    with mss.mss() as sct:
        shot = sct.grab(sct.monitors[1])
        img = Image.frombytes("RGB", shot.size, shot.rgb)
    img.thumbnail((1600, 1600))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class OpenAICompatVLM:
    """Local vision model behind any OpenAI-compatible server (Ollama, llama.cpp, vLLM, LM Studio)."""

    def __init__(self, base_url: str, model: str, timeout: float = 90.0, api_key: str | None = None):
        self.url, self.model, self.timeout = base_url.rstrip("/") + "/chat/completions", model, timeout
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = "Bearer " + api_key

    def ask_json(self, png: bytes, prompt: str) -> dict:
        from ..backends.openai_compat import extract_json
        body = {"model": self.model, "temperature": 0.0, "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}]}]}
        req = urllib.request.Request(self.url, json.dumps(body).encode(), self.headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return extract_json(json.loads(r.read())["choices"][0]["message"]["content"])


class ScreenReader:
    def __init__(self, vlm: Optional[Any] = None, grabber: Callable[[], bytes] = grab_screen_png):
        self.vlm, self.grabber = vlm, grabber
        self.override = ScreenContext()

    def set_manual(self, **kw) -> None:
        for k, v in kw.items():
            setattr(self.override, k, v)
        self.override.source = "manual"

    def read(self) -> ScreenContext:
        ctx = ScreenContext()
        if self.vlm is not None:
            try:
                ctx = parse_context(self.vlm.ask_json(self.grabber(), PROMPT))
            except Exception:
                ctx = ScreenContext()
        for k in ("task_id", "job_id", "frame", "selected_label"):
            v = getattr(self.override, k)
            if v is not None:
                setattr(ctx, k, v)
                ctx.source = "manual"
        return ctx
