"""Provider-neutral remote model gateway with auth, strict JSON validation, and provenance.

Malformed or unreachable model responses never fabricate detections or boxes.
"""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from .contracts import ModelRole
from .model_registry import ModelArtifact, ModelRegistry
from .secrets import SecretProvider


class ModelGatewayError(RuntimeError):
    """Raised when a remote model call fails, times out, or returns invalid output."""


@dataclass
class GatewayResult:
    data: dict[str, Any]
    model_id: str
    model_version: str
    model_digest: str
    provenance: str  # real_remote | provisional_fallback | deterministic_rules
    latency_ms: float
    trace_id: str


@dataclass
class GatewayMetrics:
    calls: int = 0
    errors: int = 0
    retries: int = 0
    total_latency_ms: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, latency_ms: float, *, error: bool = False, retry: bool = False) -> None:
        with self._lock:
            self.calls += 1
            if error:
                self.errors += 1
            if retry:
                self.retries += 1
            self.total_latency_ms += latency_ms


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ModelGatewayError("Model response did not contain a JSON object")
        cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ModelGatewayError("Expected a JSON object from model")
    return parsed


class ModelGateway:
    """Routes versioned inference calls through private authenticated HTTP endpoints."""

    def __init__(
        self,
        registry: ModelRegistry,
        secrets: SecretProvider | None = None,
        *,
        max_payload_bytes: int = 4_000_000,
        max_retries: int = 1,
        transport: httpx.BaseTransport | None = None,
    ):
        self.registry = registry
        self.secrets = secrets
        self.max_payload_bytes = max_payload_bytes
        self.max_retries = max(0, min(max_retries, 3))
        self._transport = transport
        self._semaphores: dict[tuple[str, str], threading.Semaphore] = {}
        self._sem_lock = threading.Lock()
        self.metrics = GatewayMetrics()

    def _semaphore(self, art: ModelArtifact) -> threading.Semaphore:
        key = (art.model_id, art.version)
        with self._sem_lock:
            sem = self._semaphores.get(key)
            if sem is None:
                sem = threading.Semaphore(art.max_concurrency)
                self._semaphores[key] = sem
            return sem

    def _headers(self, art: ModelArtifact, trace_id: str) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "X-Trace-Id": trace_id}
        if art.api_key_ref:
            if self.secrets is None:
                raise ModelGatewayError(f"Secret provider required for model {art.model_id}")
            key = self.secrets.get_secret(art.api_key_ref)
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def chat_json(
        self,
        role: ModelRole,
        organization_id: str,
        messages: list[dict[str, Any]],
        *,
        trace_id: str,
        model_id: str | None = None,
        version: str | None = None,
        temperature: float = 0.0,
    ) -> GatewayResult:
        art = (
            self.registry.get(model_id, version, organization_id)
            if model_id and version
            else self.registry.resolve_role(role, organization_id)
        )
        if art is None:
            raise ModelGatewayError(f"No approved model registered for role {role.value}")

        payload = {
            "model": art.model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 512,
        }
        encoded = json.dumps(payload).encode("utf-8")
        if len(encoded) > self.max_payload_bytes:
            raise ModelGatewayError("Model request exceeds configured payload limit")

        url = art.endpoint_url.rstrip("/") + "/chat/completions"
        headers = self._headers(art, trace_id)
        sem = self._semaphore(art)
        provenance = "real_remote" if art.status == "approved" else "provisional_fallback"

        last_exc: Exception | None = None
        if not sem.acquire(timeout=art.timeout_seconds):
            raise ModelGatewayError(f"Model {art.model_id} overloaded; concurrency limit reached")
        try:
            with httpx.Client(timeout=art.timeout_seconds, transport=self._transport) as client:
                for attempt in range(self.max_retries + 1):
                    t0 = time.perf_counter()
                    try:
                        response = client.post(url, content=encoded, headers=headers)
                        latency = (time.perf_counter() - t0) * 1000.0
                        if response.status_code >= 500:
                            raise ModelGatewayError(f"Model HTTP {response.status_code}")
                        if response.status_code >= 400:
                            self.metrics.record(latency, error=True)
                            raise ModelGatewayError(f"Model HTTP {response.status_code}")
                        body = response.json()
                        content = body["choices"][0]["message"]["content"]
                        parsed = _extract_json_object(content)
                        self.metrics.record(latency, retry=(attempt > 0))
                        return GatewayResult(
                            data=parsed,
                            model_id=art.model_id,
                            model_version=art.version,
                            model_digest=art.sha256_digest,
                            provenance=provenance,
                            latency_ms=round(latency, 2),
                            trace_id=trace_id,
                        )
                    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, ModelGatewayError) as exc:
                        latency = (time.perf_counter() - t0) * 1000.0
                        last_exc = exc
                        self.metrics.record(latency, error=True, retry=(attempt > 0))
                        if attempt >= self.max_retries:
                            break
        finally:
            sem.release()

        raise ModelGatewayError(f"Model {art.model_id}:{art.version} call failed: {last_exc}") from last_exc

    # ---- Typed specialist role execution methods (P1) ----
    def describe_frame(self, organization_id: str, task_id: int, frame: int, *, trace_id: str, prompt: str = "") -> GatewayResult:
        return self.chat_json(
            ModelRole.CONTEXT_VLM,
            organization_id,
            [
                {"role": "system", "content": "Return JSON: {description: str, visible_objects: [str]}."},
                {"role": "user", "content": f"Task {task_id}, frame {frame}. {prompt}".strip()},
            ],
            trace_id=trace_id,
        )

    def detect(self, organization_id: str, task_id: int, frame: int, classes: list[str], *, trace_id: str) -> GatewayResult:
        res = self.chat_json(
            ModelRole.DETECTOR,
            organization_id,
            [
                {"role": "system", "content": "Return JSON: {boxes: [{label, box:[x1,y1,x2,y2], score}]}."},
                {"role": "user", "content": f"Detect {classes} on task {task_id}, frame {frame}."},
            ],
            trace_id=trace_id,
        )
        boxes = res.data.get("boxes")
        if not isinstance(boxes, list):
            raise ModelGatewayError("Detector response missing valid 'boxes' list")
        return res

    def verify(self, organization_id: str, candidate: dict[str, Any], *, trace_id: str) -> GatewayResult:
        res = self.chat_json(
            ModelRole.VERIFIER_VLM,
            organization_id,
            [
                {"role": "system", "content": "Return JSON: {verdict: 'accept'|'review'|'reject', confidence: float, reason: str}."},
                {"role": "user", "content": f"Verify candidate: {json.dumps(candidate)}"},
            ],
            trace_id=trace_id,
        )
        if res.data.get("verdict") not in ("accept", "review", "reject"):
            raise ModelGatewayError("Verifier response returned invalid verdict")
        return res

    def embed(self, organization_id: str, label: str, *, trace_id: str) -> GatewayResult:
        res = self.chat_json(
            ModelRole.EMBEDDER,
            organization_id,
            [
                {"role": "system", "content": "Return JSON: {vector: [float]}."},
                {"role": "user", "content": f"Embed crop descriptor for class: {label}"},
            ],
            trace_id=trace_id,
        )
        vec = res.data.get("vector")
        if not isinstance(vec, list) or not all(isinstance(v, (int, float)) for v in vec):
            raise ModelGatewayError("Embedder response missing numeric 'vector'")
        return res
