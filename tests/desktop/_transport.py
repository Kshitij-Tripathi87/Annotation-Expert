"""Reusable httpx.BaseTransport wrapping Starlette TestClient cleanly across httpx versions."""
from __future__ import annotations

import httpx
from starlette.testclient import TestClient


class TestClientTransport(httpx.BaseTransport):
    __test__ = False

    def __init__(self, client: TestClient):
        self._client = client

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        resp = self._client.request(
            method=request.method,
            url=str(request.url),
            headers=dict(request.headers),
            content=request.read(),
        )
        return httpx.Response(
            status_code=resp.status_code,
            headers=dict(resp.headers),
            content=resp.content,
            request=request,
        )
