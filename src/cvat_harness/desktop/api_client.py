"""Authenticated thin HTTP client connecting the native Windows HUD to the hosted SaaS API.

Never stores CVAT PATs, never sends browser cookies, and never executes models locally.
"""
from __future__ import annotations

from typing import Any

import httpx

from ..server.contracts import (
    ChunkApprovalRequest,
    EventEnvelope,
    RunCreateRequest,
)
from .events import parse_sse_events
from .settings import DesktopSettings


class ApiClientError(RuntimeError):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


class HostedApiClient:
    def __init__(
        self,
        settings: DesktopSettings,
        bearer_token: str,
        *,
        transport: httpx.BaseTransport | None = None,
    ):
        self.settings = settings
        self._base = settings.server_url.rstrip("/")
        self._headers = {
            "Authorization": f"Bearer {bearer_token}",
            "Content-Type": "application/json",
        }
        self._transport = transport

    def _client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self._base,
            headers=self._headers,
            timeout=self.settings.request_timeout_seconds,
            transport=self._transport,
            follow_redirects=False,
        )

    @staticmethod
    def _unwrap(response: httpx.Response) -> dict[str, Any]:
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except Exception:
                detail = response.text
            raise ApiClientError(response.status_code, str(detail))
        return response.json()

    def me(self) -> dict[str, Any]:
        with self._client() as c:
            return self._unwrap(c.get("/v1/me"))

    def list_jobs(self) -> dict[str, Any]:
        with self._client() as c:
            return self._unwrap(c.get("/v1/jobs"))

    def discover_environment(
        self,
        *,
        origin: str = "",
        task_id: int | None = None,
        job_id: int | None = None,
        frame: int = 0,
        window_title: str = "",
        url: str = "",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "origin": origin,
            "task_id": task_id,
            "job_id": job_id,
            "frame": frame,
            "window_title": window_title,
            "url": url,
        }
        with self._client() as c:
            return self._unwrap(c.post("/v1/perception/discover", json=payload))

    def list_agent_tools(self) -> dict[str, Any]:
        with self._client() as c:
            return self._unwrap(c.get("/v1/agent/tools"))

    def run_agent(
        self,
        *,
        project_id: str,
        goal: str,
        task_id: int | None = None,
        job_id: int | None = None,
        frame: int | None = None,
    ) -> dict[str, Any]:
        with self._client() as c:
            return self._unwrap(
                c.post(
                    "/v1/agent/run",
                    json={
                        "project_id": project_id,
                        "goal": goal,
                        "task_id": task_id,
                        "job_id": job_id,
                        "frame": frame,
                    },
                )
            )

    def voice_status(self) -> dict[str, Any]:
        with self._client() as c:
            return self._unwrap(c.get("/v1/voice/status"))

    def transcribe_voice(
        self,
        wav_audio: bytes,
        *,
        mode: str = "codemix",
        keyterms: list[str] | None = None,
    ) -> dict[str, Any]:
        """Send bounded in-memory WAV audio to the hosted ASR provider over TLS."""
        if not wav_audio or len(wav_audio) > 2_000_000:
            raise ValueError("Voice payload must be between 1 byte and 2 MB")
        params: dict[str, Any] = {"mode": mode}
        if keyterms:
            params["keyterms"] = keyterms[:50]
        with self._client() as c:
            response = c.post(
                "/v1/voice/transcribe",
                params=params,
                content=wav_audio,
                headers={"Content-Type": "audio/wav"},
            )
            return self._unwrap(response)

    def synthesize_voice(self, text: str, *, language_code: str) -> bytes:
        """Request one short spoken plan summary from the authenticated hosted API."""
        clean = text.strip()
        if not clean or len(clean) > 600:
            raise ValueError("Spoken response must contain between 1 and 600 characters")
        with self._client() as c:
            response = c.post(
                "/v1/voice/speak",
                json={"text": clean, "language_code": language_code},
            )
            if response.status_code >= 400:
                try:
                    detail = response.json().get("detail", response.text)
                except Exception:
                    detail = response.text
                raise ApiClientError(response.status_code, str(detail))
            if response.headers.get("content-type", "").split(";", 1)[0] != "audio/wav":
                raise ApiClientError(502, "Hosted speech service returned an unexpected audio format")
            if not response.content.startswith(b"RIFF") or len(response.content) > 5_000_000:
                raise ApiClientError(502, "Hosted speech service returned invalid audio")
            return response.content

    def create_run(self, req: RunCreateRequest, *, auto_confirm: bool = True) -> dict[str, Any]:
        with self._client() as c:
            return self._unwrap(
                c.post("/v1/runs", params={"auto_confirm": auto_confirm}, json=req.model_dump(mode="json"))
            )

    def get_run(self, run_id: str) -> dict[str, Any]:
        with self._client() as c:
            return self._unwrap(c.get(f"/v1/runs/{run_id}"))

    def confirm_transcript(self, run_id: str, transcript: str) -> dict[str, Any]:
        with self._client() as c:
            return self._unwrap(
                c.post(f"/v1/runs/{run_id}/transcript/confirm", json={"transcript": transcript, "confirmed": True})
            )

    def confirm_plan(self, run_id: str) -> dict[str, Any]:
        with self._client() as c:
            return self._unwrap(c.post(f"/v1/runs/{run_id}/plan/confirm"))

    def approve_chunk(self, run_id: str, chunk_index: int, req: ChunkApprovalRequest) -> dict[str, Any]:
        with self._client() as c:
            return self._unwrap(
                c.post(f"/v1/runs/{run_id}/chunks/{chunk_index}/approve", json=req.model_dump(mode="json"))
            )

    def reject_chunk(self, run_id: str, chunk_index: int, reason: str = "rejected_by_reviewer") -> dict[str, Any]:
        with self._client() as c:
            return self._unwrap(
                c.post(f"/v1/runs/{run_id}/chunks/{chunk_index}/reject", json={"reason": reason})
            )

    def cancel_run(self, run_id: str) -> dict[str, Any]:
        with self._client() as c:
            return self._unwrap(c.post(f"/v1/runs/{run_id}/cancel"))

    def undo_run(self, run_id: str) -> dict[str, Any]:
        with self._client() as c:
            return self._unwrap(c.post(f"/v1/runs/{run_id}/undo"))

    def list_events(self, run_id: str, after: int = 0) -> list[EventEnvelope]:
        with self._client() as c:
            resp = c.get(f"/v1/runs/{run_id}/events", params={"after": after})
            if resp.status_code >= 400:
                raise ApiClientError(resp.status_code, resp.text)
            return parse_sse_events(resp.text.splitlines())
