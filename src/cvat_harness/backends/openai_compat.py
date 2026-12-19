"""Verifier for any OpenAI-compatible chat endpoint: vLLM, Ollama, llama.cpp server, LM Studio,
or a cloud provider that speaks the same protocol. Local and cloud differ only in config."""
from __future__ import annotations

import json
import os
import urllib.request

from ..memory import png_b64
from ..types import VerifyRequest
from .base import register

SCHEMA = ('{"class": "<one allowed class or \\"none\\">", "is_whole_object": true|false, '
          '"boundary_quality": "good|loose|tight|wrong", "occluded": true|false, '
          '"confidence": 0.0-1.0, "reason": "<one sentence citing a guideline entry>"}')


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (tolerates code fences and chatter)."""
    start, depth = text.find("{"), 0
    if start < 0:
        raise ValueError("no JSON object in reply")
    for i in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return json.loads(text[start:i + 1])
    raise ValueError("unterminated JSON object")


def build_messages(req: VerifyRequest, max_exemplars: int = 3) -> list[dict]:
    system = ("You verify annotation candidates. Judge ONLY with the guideline and allowed classes. "
              "You never draw geometry. Reply with one JSON object and nothing else, matching: " + SCHEMA)
    text = (f"Candidate class proposed: {req.candidate_class}\nAllowed classes: {req.allowed_classes}\n"
            "Guideline:\n" + "\n".join(f"- {g}" for g in req.guidelines) +
            "\nImage 1: object crop with context. Image 2: full frame with the mask outlined.")
    content = [{"type": "text", "text": text},
               {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64(req.crop)}},
               {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64(req.mask_outline_context)}}]
    for ex in [e for e in req.exemplars if e.get("crop") is not None][:max_exemplars]:
        tag = "NOT a" if ex["is_negative"] else "a"
        content.append({"type": "text", "text": f"Example of {tag} {ex['class']}:"})
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64(ex["crop"])}})
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


@register("verifier", "openai_compat")
class OpenAICompatVerifier:
    def __init__(self, cfg, base_url: str, model: str, api_key_env: str | None = None,
                 timeout: float = 60.0, temperature: float = 0.0, extra_headers: dict | None = None, **_):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.timeout, self.temperature = model, timeout, temperature
        self.headers = {"Content-Type": "application/json", **(extra_headers or {})}
        if api_key_env and os.environ.get(api_key_env):
            self.headers["Authorization"] = "Bearer " + os.environ[api_key_env]

    def verify(self, req: VerifyRequest) -> dict:
        body = {"model": self.model, "temperature": self.temperature, "messages": build_messages(req)}
        r = urllib.request.Request(self.url, json.dumps(body).encode(), self.headers, method="POST")
        with urllib.request.urlopen(r, timeout=self.timeout) as resp:
            data = json.loads(resp.read())
        return extract_json(data["choices"][0]["message"]["content"])
