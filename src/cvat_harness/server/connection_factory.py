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
        """Resolve exactly one active connection authorized for the requested project."""
        with self.db.Session() as session:
            rows = list(
                session.scalars(
                    select(CvatConnection).where(
                        CvatConnection.organization_id == organization_id,
                        CvatConnection.status == "active",
                    )
                ).all()
            )
            candidates = [
                row for row in rows
                if not row.allowed_project_ids or project_id in list(row.allowed_project_ids)
            ]
            if len(candidates) > 1:
                raise TenantAccessError(
                    "Multiple active CVAT connections authorize this project; configure one unambiguous connection"
                )
            conn = candidates[0] if candidates else None
            if conn is None:
                raise TenantAccessError(
                    f"No active CVAT connection authorizes project {project_id} in organization {organization_id}"
                )
            connection_id = conn.id
            host = conn.host
            edition = conn.edition
            secret_ref = conn.secret_ref

        if connection_id in self._cache:
            return self._cache[connection_id]
        if edition == "mock":
            adapter = self.default_mock or MockCVAT()
        else:
            token = self.secrets.get_secret(secret_ref)
            adapter = CvatSdkAdapter(host=host, token=token)
        self._cache[connection_id] = adapter
        return adapter
