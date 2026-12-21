from __future__ import annotations

import pytest

from cvat_harness.cvat_adapter import MockCVAT
from cvat_harness.server.connection_factory import ConnectionFactory
from cvat_harness.server.db import CvatConnection, SaaSDatabase
from cvat_harness.server.secrets import EnvSecretProvider
from cvat_harness.server.tenancy import TenantAccessError


def add_connection(db, *, org, host, allowed, status="active", connection_id):
    with db.Session.begin() as session:
        session.add(CvatConnection(
            id=connection_id,
            organization_id=org,
            host=host,
            edition="mock",
            secret_ref="unused-ref",
            status=status,
            allowed_project_ids=allowed,
        ))


def test_connection_factory_resolves_project_scoped_connection_and_denies_other_project(tmp_path):
    db = SaaSDatabase(f"sqlite:///{tmp_path / 'connections.db'}")
    db.create_all()
    mock = MockCVAT()
    add_connection(
        db,
        org="org-a",
        host="https://cvat-a.example",
        allowed=["project-a"],
        connection_id="connection-a",
    )
    factory = ConnectionFactory(db, EnvSecretProvider({}), default_mock=mock)

    assert factory.get_adapter("org-a", "project-a") is mock
    with pytest.raises(TenantAccessError, match="No active CVAT connection"):
        factory.get_adapter("org-a", "project-b")
    with pytest.raises(TenantAccessError, match="No active CVAT connection"):
        factory.get_adapter("org-b", "project-a")


def test_connection_factory_rejects_multiple_connections_for_same_project(tmp_path):
    db = SaaSDatabase(f"sqlite:///{tmp_path / 'ambiguous-connections.db'}")
    db.create_all()
    add_connection(
        db,
        org="org-a",
        host="https://cvat-a.example",
        allowed=[],
        connection_id="connection-all",
    )
    add_connection(
        db,
        org="org-a",
        host="https://cvat-b.example",
        allowed=["project-a"],
        connection_id="connection-project",
    )
    factory = ConnectionFactory(db, EnvSecretProvider({}), default_mock=MockCVAT())

    with pytest.raises(TenantAccessError, match="Multiple active CVAT connections"):
        factory.get_adapter("org-a", "project-a")


def test_connection_factory_ignores_revoked_connections(tmp_path):
    db = SaaSDatabase(f"sqlite:///{tmp_path / 'revoked-connections.db'}")
    db.create_all()
    add_connection(
        db,
        org="org-a",
        host="https://cvat-a.example",
        allowed=["project-a"],
        status="revoked",
        connection_id="connection-revoked",
    )
    factory = ConnectionFactory(db, EnvSecretProvider({}), default_mock=MockCVAT())
    with pytest.raises(TenantAccessError, match="No active CVAT connection"):
        factory.get_adapter("org-a", "project-a")
