"""Workstation credential helper. Reads bearer token from environment; never writes plaintext."""
from __future__ import annotations

import os
from collections.abc import Mapping


class DesktopAuthError(PermissionError):
    """Raised when the workstation bearer credential is missing or invalid."""


def load_bearer_token(token_env: str = "PVH_USER_TOKEN", environ: Mapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    token = env.get(token_env, "").strip()
    if not token:
        raise DesktopAuthError(f"Set {token_env} with your assigned hosted API token before launching")
    return token


def redact_headers(headers: dict[str, str]) -> dict[str, str]:
    """Return headers safe for logging/diagnostics without exposing credentials."""
    return {
        k: ("<redacted>" if k.lower() in ("authorization", "cookie", "set-cookie") else v)
        for k, v in headers.items()
    }
