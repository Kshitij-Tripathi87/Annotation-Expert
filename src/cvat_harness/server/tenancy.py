"""Fail-closed organization, project, and role authorization checks."""
from __future__ import annotations

from .auth import Principal
from .contracts import Role

ROLE_RANK: dict[Role, int] = {
    Role.VIEWER: 1,
    Role.ANNOTATOR: 2,
    Role.REVIEWER: 3,
    Role.ADMIN: 4,
}


class TenantAccessError(PermissionError):
    """Raised on any cross-tenant, unauthorized-project, or insufficient-role access."""


def enforce_org_scope(principal: Principal, organization_id: str) -> None:
    if not organization_id or principal.organization_id != organization_id:
        raise TenantAccessError("Cross-organization access denied")


def enforce_project_scope(principal: Principal, organization_id: str, project_id: str) -> None:
    enforce_org_scope(principal, organization_id)
    if principal.role != Role.ADMIN and project_id not in principal.project_ids:
        raise TenantAccessError("Project access denied for this principal")


def enforce_role(principal: Principal, minimum: Role) -> None:
    if ROLE_RANK[principal.role] < ROLE_RANK[minimum]:
        raise TenantAccessError(f"Role {minimum.value} or higher required")
