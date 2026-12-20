"""Add persistent hashed ApiTokenRecord and multi-sensor CvatJobRecord metadata columns."""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from cvat_harness.server.db import ApiTokenRecord

revision = "0002_api_tokens_and_job_meta"
down_revision = "0001_initial_tenant_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    ApiTokenRecord.__table__.create(bind=bind, checkfirst=True)
    insp = sa.inspect(bind)
    existing_cols = {c["name"] for c in insp.get_columns("pvh_cvat_job")}
    additions = [
        ("task_kind", sa.Column("task_kind", sa.String(16), nullable=False, server_default="2d")),
        ("modality", sa.Column("modality", sa.String(32), nullable=False, server_default="rgb")),
        ("license_tier", sa.Column("license_tier", sa.String(32), nullable=False, server_default="research_verify")),
        ("writable_canary", sa.Column("writable_canary", sa.Boolean(), nullable=False, server_default=sa.false())),
    ]
    for name, col in additions:
        if name not in existing_cols:
            op.add_column("pvh_cvat_job", col)


def downgrade() -> None:
    for name in ("writable_canary", "license_tier", "modality", "task_kind"):
        op.drop_column("pvh_cvat_job", name)
    op.drop_table("pvh_api_token")
