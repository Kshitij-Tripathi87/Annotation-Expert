"""Secret provider abstraction so CVAT PATs and model keys never leak into clients or logs."""
from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Protocol


class SecretLookupError(LookupError):
    """Raised when a referenced secret is absent or empty. Never includes secret values."""


class SecretProvider(Protocol):
    def get_secret(self, ref: str) -> str: ...


class EnvSecretProvider:
    """Resolves ``env://VAR_NAME`` or bare ``VAR_NAME`` references from process environment."""

    def __init__(self, environ: Mapping[str, str] | None = None):
        self._env = os.environ if environ is None else environ

    def get_secret(self, ref: str) -> str:
        name = ref.removeprefix("env://").strip()
        if not name or not name.replace("_", "").isalnum():
            raise SecretLookupError("Invalid secret reference format")
        value = self._env.get(name, "")
        if not value:
            raise SecretLookupError(f"Secret reference {name} is not configured")
        return value
