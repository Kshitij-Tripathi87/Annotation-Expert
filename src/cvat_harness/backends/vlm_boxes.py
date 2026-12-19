"""Box proposer for any OpenAI-compatible vision endpoint (LM Studio, llama.cpp, vLLM, Ollama).

The verifier never draws geometry; this backend does. It asks for normalized xyxy boxes,
validates every box strictly, and converts each valid box to a rectangular mask so the rest
of the pipeline (clean, NMS, verify, route, track linking) works unchanged.

Failures never fabricate detections: an unreachable endpoint or an unparseable reply returns
zero candidates for that frame and is counted on the proposer. For an offline synthetic demo,
configure the stub_color proposer as well (or instead) in the org YAML.
"""
from __future__ import annotations

import json
import os
import urllib.request

import numpy as np

from ..memory import png_b64
from ..types import RawCandidate
from .base import register
from .openai_compat import extract_json

BOX_SCHEMA = ('{"boxes": [{"x_min": 0.0-1.0, "y_min": 0.0-1.0, "x_max": 0.0-1.0, '
              '"y_max": 0.0-1.0, "label": "<one allowed class>", "score": 0.0-1.0}]}')


def build_messages(classes, image: np.ndarray, frame_index: int) -> list[dict]:
    lines = []
    for c in classes:
        line = f"- {c.name}: {c.prompt or c.name}"
        if c.confusable:
            line += f" Do not confuse with: {', '.join(c.confusable)}."
        lines.append(line)
    system = ("You detect objects in video frames. Return one JSON object and nothing else, matching: "
              + BOX_SCHEMA + ". Coordinates are normalized to the image width/height, xyxy corners, "
              "x_min < x_max and y_min < y_max. Use ONLY the allowed classes. Box the whole visible "
              "object; omit anything you are unsure about. Empty result: {\"boxes\": []}.")
    text = (f"Frame index: {frame_index}\nAllowed classes and definitions:\n" + "\n".join(lines) +
            "\nReturn boxes for every visible allowed object in this image.")
    content = [{"type": "text", "text": text},
               {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64(image)}}]
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def _number(d: dict, key: str) -> float:
    v = d.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{key} must be a number")
    return float(v)


def parse_boxes(text: str, classes, shape) -> tuple[list[RawCandidate], int]:
    """Strictly validate the model reply. Returns (candidates, n_dropped_boxes).

    Raises ValueError only when the reply has no usable {"boxes": [...]} envelope;
    individual bad boxes are dropped, not fatal.
    """
    data = extract_json(text)
    items = data.get("boxes")
    if not isinstance(items, list):
        raise ValueError("reply has no 'boxes' list")
    allowed = {c.name for c in classes}
    h, w = shape[:2]
    out: list[RawCandidate] = []
    dropped = 0
    for d in items:
        try:
            if not isinstance(d, dict):
                raise ValueError("box is not an object")
            label = d.get("label", d.get("class"))
            if label not in allowed:
                raise ValueError(f"label {label!r} not allowed")
            score = _number(d, "score")
            if not 0.0 <= score <= 1.0:
                raise ValueError("score must be in [0,1]")
            x_min, x_max = _number(d, "x_min"), _number(d, "x_max")
            y_min, y_max = _number(d, "y_min"), _number(d, "y_max")
            for v in (x_min, x_max, y_min, y_max):
                if not 0.0 <= v <= 1.0:
                    raise ValueError("coordinates must be normalized to [0,1]")
            if not x_min < x_max or not y_min < y_max:
                raise ValueError("inverted or empty box")
            x1, x2 = int(round(x_min * w)), int(round(x_max * w))
            y1, y2 = int(round(y_min * h)), int(round(y_max * h))
            x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
            y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
            if x2 <= x1 or y2 <= y1:
                raise ValueError("box collapses at image resolution")
            mask = np.zeros((h, w), dtype=bool)
            mask[y1:y2, x1:x2] = True
            out.append(RawCandidate(mask=mask, score=score, label=label, source="vlm_boxes",
                                    model_box=(x1, y1, x2, y2)))
        except ValueError:
            dropped += 1
    return out, dropped


@register("proposer", "vlm_boxes")
class VLMBoxProposer:
    name = "vlm_boxes"

    def __init__(self, cfg, base_url: str, model: str, api_key_env: str | None = None,
                 timeout: float = 60.0, temperature: float = 0.0, extra_headers: dict | None = None,
                 name: str = "vlm_boxes", **_):
        self.cfg, self.name = cfg, name
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.timeout, self.temperature = model, timeout, temperature
        self.headers = {"Content-Type": "application/json", **(extra_headers or {})}
        if api_key_env and os.environ.get(api_key_env):
            self.headers["Authorization"] = "Bearer " + os.environ[api_key_env]
        self.errors = 0          # unreachable endpoint or unusable reply envelope
        self.dropped = 0         # individually invalid boxes

    def propose(self, image: np.ndarray, frame_index: int) -> list[RawCandidate]:
        body = {"model": self.model, "temperature": self.temperature,
                "messages": build_messages(self.cfg.classes, image, frame_index)}
        req = urllib.request.Request(self.url, json.dumps(body).encode(), self.headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read())
            content = data["choices"][0]["message"]["content"]
            cands, dropped = parse_boxes(content, self.cfg.classes, image.shape)
        except Exception:
            self.errors += 1
            return []
        self.dropped += dropped
        for c in cands:
            c.source = self.name
        return cands
