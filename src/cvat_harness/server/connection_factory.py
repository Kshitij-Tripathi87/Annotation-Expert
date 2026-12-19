"""Organization- and connection-scoped CVAT adapter factory.

Secrets are resolved strictly via ``SecretProvider`` on the backend.
No PATs or browser cookies are ever stored in DB rows or returned to clients.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import select

from ..cvat_adapter import CvatSdkAdapter, MockCVAT
from .db import CvatConnection, SaaSDatabase
from .secrets import SecretProvider
from .tenancy import TenantAccessError


class ConnectionFactory:
    def __init__(
        self,
        db: SaaSDatabase,
        secrets: SecretProvider,
        *,
        default_mock: MockCVAT | None = None,
    ):
        self.db = db
        self.secrets = secrets
        self.default_mock = default_mock
        self._cache: dict[str, Any] = {}

    def get_adapter(self, organization_id: str, project_id: str) -> Any:
        with self.db.Session() as s:
            conn = s.scalar(
                select(CvatConnection).where(
                    CvatConnection.organization_id == organization_id,
                    CvatConnection.status == "active",
                )
            )
        if conn is None:
            if self.default_mock is not None:
                return self.default_mock
            raise TenantAccessError(f"No active CVAT connection configured for organization {organization_id}")

        allowed = list(conn.allowed_project_ids or [])
        if allowed and project_id not in allowed:
            raise TenantAccessError(
                f"CVAT connection {conn.id} does not authorize project {project_id}"
            )

        if conn.id in self._cache:
            return self._cache[conn.id]

        if conn.edition == "mock":
            adapter = self.default_mock or MockCVAT()
            self._cache[conn.id] = adapter
            return adapter

        token = self.secrets.get_secret(conn.secret_ref)
        adapter = CvatSdkAdapter(host=conn.host, token=token)
        self._cache[conn.id] = adapter
        return adapter
