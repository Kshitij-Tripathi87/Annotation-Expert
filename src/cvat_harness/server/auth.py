"""Authentication and principal resolution for the hosted SaaS API.

Tokens are stored only as SHA-256 digests and compared using ``secrets.compare_digest``.
No plaintext tokens are retained or logged. Extensible for OIDC/JWT issuers in production.
"""
from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass, field

from .contracts import Role


@dataclass(frozen=True)
class Principal:
    user_id: str
    organization_id: str
    role: Role
    project_ids: frozenset[str] = field(default_factory=frozenset)
    subject: str = ""


class AuthError(PermissionError):
    """Raised when credentials are missing, malformed, or invalid."""


class TokenAuthenticator:
    """In-memory or DB-seeded bearer-token authenticator storing only SHA-256 digests."""

    def __init__(self) -> None:
        self._by_digest: dict[str, Principal] = {}

    @staticmethod
    def digest(token: str) -> str:
        return hashlib.sha256(token.encode("ascii")).hexdigest()

    def register(self, token: str, principal: Principal) -> str:
        if not token or not token.isascii() or len(token) < 24:
            raise ValueError("Operator token must be ASCII and at least 24 characters")
        d = self.digest(token)
        if d in self._by_digest:
            raise ValueError("Each operator credential must be unique")
        self._by_digest[d] = principal
        return d

    def register_digest(self, token_digest: str, principal: Principal) -> None:
        if len(token_digest) != 64:
            raise ValueError("Expected SHA-256 hex digest")
        self._by_digest[token_digest] = principal

    def authenticate(self, authorization: str | None) -> Principal:
        if not authorization or not authorization.startswith("Bearer "):
            raise AuthError("Bearer authentication required")
        token = authorization[7:]
        if not token or not token.isascii() or len(token) < 24:
            raise AuthError("Invalid authentication credentials")
        candidate = self.digest(token)
        matched: Principal | None = None
        for stored_digest, principal in self._by_digest.items():
            if secrets.compare_digest(candidate, stored_digest):
                matched = principal
        if matched is None:
            raise AuthError("Invalid authentication credentials")
        return matched
