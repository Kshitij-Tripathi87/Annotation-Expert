"""Phase 1 safety & governance: approval challenges, dual-factor fields, quarantine ledger, versioned guidelines."""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from cvat_harness.server.db import ApprovalChallengeRecord, QuarantineRecord

revision = "0003_phase1_safety_governance"
down_revision = "0002_api_tokens_and_job_meta"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    ApprovalChallengeRecord.__table__.create(bind=bind, checkfirst=True)
    QuarantineRecord.__table__.create(bind=bind, checkfirst=True)

    insp = sa.inspect(bind)
    approval_cols = {c["name"] for c in insp.get_columns("pvh_approval")}
    for name, col in (
        ("confirmation_method", sa.Column("confirmation_method", sa.String(32), nullable=False, server_default="click")),
        ("on_screen_reviewed", sa.Column("on_screen_reviewed", sa.Boolean(), nullable=False, server_default=sa.true())),
        ("verbal_phrase", sa.Column("verbal_phrase", sa.Text(), nullable=False, server_default="")),
    ):
        if name not in approval_cols:
            op.add_column("pvh_approval", col)

    guideline_cols = {c["name"] for c in insp.get_columns("pvh_guideline")}
    for name, col in (
        ("lineage_id", sa.Column("lineage_id", sa.String(64), nullable=False, server_default="")),
        ("previous_version_id", sa.Column("previous_version_id", sa.String(64), nullable=True)),
        ("diff_summary", sa.Column("diff_summary", sa.Text(), nullable=False, server_default="")),
        ("promoted_at", sa.Column("promoted_at", sa.DateTime(timezone=True), nullable=True)),
    ):
        if name not in guideline_cols:
            op.add_column("pvh_guideline", col)


def downgrade() -> None:
    for name in ("promoted_at", "diff_summary", "previous_version_id", "lineage_id"):
        op.drop_column("pvh_guideline", name)
    for name in ("verbal_phrase", "on_screen_reviewed", "confirmation_method"):
        op.drop_column("pvh_approval", name)
    op.drop_table("pvh_quarantine")
    op.drop_table("pvh_approval_challenge")
