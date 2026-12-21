"""Workstation credential helper. Reads bearer token from environment or optional keyring.

Never writes plaintext tokens to settings.toml, logs, or source control.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from importlib import import_module

SERVICE_NAME = "ProjectVisionHarness"


class DesktopAuthError(PermissionError):
    """Raised when the workstation bearer credential is missing or invalid."""


def load_bearer_token(
    token_env: str = "PVH_USER_TOKEN",
    environ: Mapping[str, str] | None = None,
    *,
    account: str = "hosted_token",
) -> str:
    env = os.environ if environ is None else environ
    token = env.get(token_env, "").strip()
    if token:
        return token
    # Optional Windows Credential Manager lookup via ``keyring`` when installed.
    try:
        keyring = import_module("keyring")
        stored = keyring.get_password(SERVICE_NAME, account)
        if stored and stored.strip():
            return stored.strip()
    except Exception:
        pass
    raise DesktopAuthError(
        f"Set {token_env} (or store '{account}' in Windows Credential Manager under '{SERVICE_NAME}')"
    )


def save_bearer_token_secure(token: str, *, account: str = "hosted_token") -> bool:
    """Store token in OS Credential Manager if keyring is available; never falls back to plaintext."""
    if not token or not token.strip():
        raise ValueError("Token must be non-empty")
    try:
        keyring = import_module("keyring")
        keyring.set_password(SERVICE_NAME, account, token.strip())
        return True
    except Exception:
        return False


def redact_headers(headers: dict[str, str]) -> dict[str, str]:
    """Return headers safe for logging/diagnostics without exposing credentials."""
    return {
        k: ("<redacted>" if k.lower() in ("authorization", "cookie", "set-cookie") else v)
        for k, v in headers.items()
    }
