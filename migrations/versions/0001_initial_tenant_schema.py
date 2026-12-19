"""Initial tenant-aware SaaS schema with PostgreSQL Row-Level Security policies."""
from __future__ import annotations

from alembic import op

from cvat_harness.server.db import RLS_TABLES, SaaSBase, postgres_rls_statements

revision = "0001_initial_tenant_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    SaaSBase.metadata.create_all(bind=bind)
    if bind.dialect.name == "postgresql":
        for stmt in postgres_rls_statements():
            op.execute(stmt)


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        for table in RLS_TABLES:
            op.execute(f"DROP POLICY IF EXISTS {table}_tenant_isolation ON {table};")
            op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY;")
    SaaSBase.metadata.drop_all(bind=bind)
