"""Tenant-aware durable SQLAlchemy 2.0 schema (PostgreSQL in cloud, SQLite only for unit tests).

Every tenant-owned table carries an explicit ``organization_id`` column, and project-owned
tables carry ``project_id``. Migrations and PostgreSQL RLS policies live under ``migrations/``.
"""
from __future__ import annotations

import datetime as dt
import uuid
from typing import Any, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    select,
    text,
)
from contextlib import contextmanager
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


def _id() -> str:
    return uuid.uuid4().hex


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class SaaSBase(DeclarativeBase):
    pass


class Organization(SaaSBase):
    __tablename__ = "pvh_organization"
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    name: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(32), default="active")
    deployment_policy: Mapped[Any] = mapped_column(JSON, default=dict)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class User(SaaSBase):
    __tablename__ = "pvh_user"
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    subject: Mapped[str] = mapped_column(String(200), unique=True, index=True)
    status: Mapped[str] = mapped_column(String(32), default="active")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Membership(SaaSBase):
    __tablename__ = "pvh_membership"
    __table_args__ = (UniqueConstraint("user_id", "organization_id", name="uq_membership_user_org"),)
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    organization_id: Mapped[str] = mapped_column(String(64), index=True)
    role: Mapped[str] = mapped_column(String(32))
    project_ids: Mapped[Any] = mapped_column(JSON, default=list)


class Project(SaaSBase):
    __tablename__ = "pvh_project"
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    organization_id: Mapped[str] = mapped_column(String(64), index=True)
    name: Mapped[str] = mapped_column(String(200))
    cvat_project_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class CvatJobRecord(SaaSBase):
    __tablename__ = "pvh_cvat_job"
    __table_args__ = (UniqueConstraint("organization_id", "task_id", "job_id", name="uq_cvat_job_org_task_job"),)
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    organization_id: Mapped[str] = mapped_column(String(64), index=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    task_id: Mapped[int] = mapped_column(Integer, index=True)
    job_id: Mapped[int] = mapped_column(Integer, index=True)
    display_name: Mapped[str] = mapped_column(String(200))
    source_id: Mapped[str] = mapped_column(String(128), default="default")
    frame_start: Mapped[int] = mapped_column(Integer, default=0)
    frame_end: Mapped[int] = mapped_column(Integer, default=0)
    task_kind: Mapped[str] = mapped_column(String(16), default="2d")
    modality: Mapped[str] = mapped_column(String(32), default="rgb")
    license_tier: Mapped[str] = mapped_column(String(32), default="research_verify")
    writable_canary: Mapped[bool] = mapped_column(Boolean, default=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class ApiTokenRecord(SaaSBase):
    """Persistent SHA-256 hashed bearer token record loaded by ``server/asgi.py`` at startup."""

    __tablename__ = "pvh_api_token"
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    token_digest: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    organization_id: Mapped[str] = mapped_column(String(64), index=True)
    role: Mapped[str] = mapped_column(String(32), default="annotator")
    project_ids_json: Mapped[Any] = mapped_column(JSON, default=list)
    subject: Mapped[str] = mapped_column(String(200), default="")
    revoked: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class CvatConnection(SaaSBase):
    __tablename__ = "pvh_cvat_connection"
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    organization_id: Mapped[str] = mapped_column(String(64), index=True)
    host: Mapped[str] = mapped_column(String(256))
    edition: Mapped[str] = mapped_column(String(64), default="cloud")
    secret_ref: Mapped[str] = mapped_column(String(200))  # reference only, never plaintext PAT
    status: Mapped[str] = mapped_column(String(32), default="active")
    allowed_project_ids: Mapped[Any] = mapped_column(JSON, default=list)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class ProjectPolicy(SaaSBase):
    __tablename__ = "pvh_project_policy"
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    organization_id: Mapped[str] = mapped_column(String(64), index=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    max_frames_per_run: Mapped[int] = mapped_column(Integer, default=3000)
    allowed_actions: Mapped[Any] = mapped_column(JSON, default=lambda: ["track_selected_part", "annotate_range"])
    draft_only: Mapped[bool] = mapped_column(Boolean, default=True)
    revision: Mapped[int] = mapped_column(Integer, default=1)


class ModelArtifactRecord(SaaSBase):
    __tablename__ = "pvh_model_artifact"
    __table_args__ = (UniqueConstraint("model_id", "version", name="uq_model_version"),)
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    model_id: Mapped[str] = mapped_column(String(128), index=True)
    version: Mapped[str] = mapped_column(String(64))
    role: Mapped[str] = mapped_column(String(64))
    sha256_digest: Mapped[str] = mapped_column(String(64))
    license: Mapped[str] = mapped_column(String(128))
    modality: Mapped[str] = mapped_column(String(64))
    vram_min_mb: Mapped[int] = mapped_column(Integer, default=0)
    vram_peak_mb: Mapped[int] = mapped_column(Integer, default=0)
    metadata_json: Mapped[Any] = mapped_column(JSON, default=dict)


class ModelDeploymentRecord(SaaSBase):
    __tablename__ = "pvh_model_deployment"
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    model_id: Mapped[str] = mapped_column(String(128), index=True)
    version: Mapped[str] = mapped_column(String(64))
    endpoint_url: Mapped[str] = mapped_column(String(256))
    status: Mapped[str] = mapped_column(String(32), default="approved")
    worker_pool: Mapped[str] = mapped_column(String(64), default="default")


class HostedRun(SaaSBase):
    __tablename__ = "pvh_run"
    __table_args__ = (UniqueConstraint("organization_id", "idempotency_key", name="uq_run_org_idem"),)
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    organization_id: Mapped[str] = mapped_column(String(64), index=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    owner_user_id: Mapped[str] = mapped_column(String(64), index=True)
    task_id: Mapped[int] = mapped_column(Integer, index=True)
    job_id: Mapped[int] = mapped_column(Integer, index=True)
    frame_start: Mapped[int] = mapped_column(Integer)
    frame_end: Mapped[int] = mapped_column(Integer)
    chunk_frames: Mapped[int] = mapped_column(Integer, default=300)
    command_text: Mapped[str] = mapped_column(Text)
    input_source: Mapped[str] = mapped_column(String(32), default="typed")
    transcript_confirmed: Mapped[bool] = mapped_column(Boolean, default=True)
    selection_json: Mapped[Any] = mapped_column(JSON, nullable=True)
    plan_json: Mapped[Any] = mapped_column(JSON, nullable=True)
    classes_json: Mapped[Any] = mapped_column(JSON, default=list)
    context_source: Mapped[str] = mapped_column(String(32), default="user_selected")
    source_digest: Mapped[str] = mapped_column(String(64), default="")
    status: Mapped[str] = mapped_column(String(32), default="IDLE", index=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    idempotency_key: Mapped[str] = mapped_column(String(128))
    trace_id: Mapped[str] = mapped_column(String(64), default=_id)
    checkpoint_frame: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    summary_json: Mapped[Any] = mapped_column(JSON, default=dict)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)


class RunChunk(SaaSBase):
    __tablename__ = "pvh_run_chunk"
    __table_args__ = (UniqueConstraint("run_id", "chunk_index", name="uq_chunk_run_idx"),)
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    organization_id: Mapped[str] = mapped_column(String(64), index=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    chunk_index: Mapped[int] = mapped_column(Integer)
    frame_start: Mapped[int] = mapped_column(Integer)
    frame_end: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(32), default="pending")
    payload_digest: Mapped[str] = mapped_column(String(64), default="")
    summary_json: Mapped[Any] = mapped_column(JSON, default=dict)
    checkpoint_json: Mapped[Any] = mapped_column(JSON, default=dict)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class ProposalRecord(SaaSBase):
    __tablename__ = "pvh_proposal"
    __table_args__ = (UniqueConstraint("chunk_id", "frame", "object_key", name="uq_proposal_chunk_frame_obj"),)
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    organization_id: Mapped[str] = mapped_column(String(64), index=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    chunk_id: Mapped[str] = mapped_column(String(64), index=True)
    frame: Mapped[int] = mapped_column(Integer, index=True)
    object_key: Mapped[str] = mapped_column(String(64))
    label: Mapped[str] = mapped_column(String(200))
    geometry_json: Mapped[Any] = mapped_column(JSON)
    score: Mapped[float] = mapped_column(Float, default=0.0)
    track_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    review_state: Mapped[str] = mapped_column(String(32), default="review")
    model_id: Mapped[str] = mapped_column(String(128), default="unknown")
    model_version: Mapped[str] = mapped_column(String(64), default="unknown")
    provenance: Mapped[str] = mapped_column(String(32), default="deterministic_rules")
    reasons_json: Mapped[Any] = mapped_column(JSON, default=list)


class ApprovalChallengeRecord(SaaSBase):
    """Server-issued single-use confirmation challenge displayed on the Emerald Ring."""

    __tablename__ = "pvh_approval_challenge"
    __table_args__ = (UniqueConstraint("organization_id", "nonce", name="uq_challenge_org_nonce"),)
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    organization_id: Mapped[str] = mapped_column(String(64), index=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    chunk_id: Mapped[str] = mapped_column(String(64), index=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    payload_digest: Mapped[str] = mapped_column(String(64))
    base_revision: Mapped[str] = mapped_column(String(128))
    nonce: Mapped[str] = mapped_column(String(128))
    scope_json: Mapped[Any] = mapped_column(JSON, default=dict)
    expires_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))
    consumed: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class ApprovalRecord(SaaSBase):
    __tablename__ = "pvh_approval"
    __table_args__ = (UniqueConstraint("organization_id", "nonce", name="uq_approval_org_nonce"),)
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    organization_id: Mapped[str] = mapped_column(String(64), index=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    chunk_id: Mapped[str] = mapped_column(String(64), index=True)
    user_id: Mapped[str] = mapped_column(String(64))
    payload_digest: Mapped[str] = mapped_column(String(64))
    base_revision: Mapped[str] = mapped_column(String(128))
    nonce: Mapped[str] = mapped_column(String(128))
    confirmation_method: Mapped[str] = mapped_column(String(32), default="click")
    on_screen_reviewed: Mapped[bool] = mapped_column(Boolean, default=True)
    verbal_phrase: Mapped[str] = mapped_column(Text, default="")
    expires_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))
    consumed: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class MutationRecord(SaaSBase):
    __tablename__ = "pvh_mutation"
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    organization_id: Mapped[str] = mapped_column(String(64), index=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    chunk_id: Mapped[str] = mapped_column(String(64), index=True)
    intent_digest: Mapped[str] = mapped_column(String(64))
    before_revision: Mapped[str] = mapped_column(String(128))
    after_revision: Mapped[str] = mapped_column(String(128), default="")
    server_ids_json: Mapped[Any] = mapped_column(JSON, default=list)
    written_shapes_json: Mapped[Any] = mapped_column(JSON, default=list)
    state: Mapped[str] = mapped_column(String(32), default="intent_recorded")
    detail: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class EventRecord(SaaSBase):
    __tablename__ = "pvh_event"
    __table_args__ = (UniqueConstraint("run_id", "sequence", name="uq_event_run_seq"),)
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    organization_id: Mapped[str] = mapped_column(String(64), index=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    sequence: Mapped[int] = mapped_column(Integer)
    event_type: Mapped[str] = mapped_column(String(64))
    state: Mapped[str] = mapped_column(String(32))
    payload_json: Mapped[Any] = mapped_column(JSON, default=dict)
    payload_digest: Mapped[str] = mapped_column(String(64))
    trace_id: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class ExemplarRecord(SaaSBase):
    __tablename__ = "pvh_exemplar"
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    organization_id: Mapped[str] = mapped_column(String(64), index=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    class_name: Mapped[str] = mapped_column(String(200), index=True)
    embedding_ref: Mapped[str] = mapped_column(String(256))
    quality: Mapped[float] = mapped_column(Float, default=1.0)
    source: Mapped[str] = mapped_column(String(64), default="human")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class GuidelineRecord(SaaSBase):
    __tablename__ = "pvh_guideline"
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    organization_id: Mapped[str] = mapped_column(String(64), index=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    lineage_id: Mapped[str] = mapped_column(String(64), default=_id, index=True)
    class_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    text: Mapped[str] = mapped_column(Text)
    version: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(32), default="draft")
    previous_version_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    diff_summary: Mapped[str] = mapped_column(Text, default="")
    approved_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    promoted_at: Mapped[Optional[dt.datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    evidence_json: Mapped[Any] = mapped_column(JSON, default=dict)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class QuarantineRecord(SaaSBase):
    """Persistent ledger for malformed, unsupported, or loss-converted ingested files."""

    __tablename__ = "pvh_quarantine"
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    organization_id: Mapped[str] = mapped_column(String(64), index=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    source_name: Mapped[str] = mapped_column(String(256))
    file_sha256: Mapped[str] = mapped_column(String(64), index=True)
    media_kind: Mapped[str] = mapped_column(String(32), default="unknown")
    status: Mapped[str] = mapped_column(String(32), default="quarantined")
    reason_code: Mapped[str] = mapped_column(String(64))
    detail: Mapped[str] = mapped_column(Text, default="")
    conversion_losses_json: Mapped[Any] = mapped_column(JSON, default=list)
    quarantined_by: Mapped[str] = mapped_column(String(64), default="system")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class AuditRecord(SaaSBase):
    __tablename__ = "pvh_audit"
    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    organization_id: Mapped[str] = mapped_column(String(64), index=True)
    actor: Mapped[str] = mapped_column(String(128))
    action: Mapped[str] = mapped_column(String(128))
    target: Mapped[str] = mapped_column(String(256))
    result: Mapped[str] = mapped_column(String(64))
    trace_id: Mapped[str] = mapped_column(String(64))
    detail_json: Mapped[Any] = mapped_column(JSON, default=dict)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)


RLS_TABLES: tuple[str, ...] = (
    "pvh_project",
    "pvh_cvat_job",
    "pvh_cvat_connection",
    "pvh_project_policy",
    "pvh_run",
    "pvh_run_chunk",
    "pvh_proposal",
    "pvh_approval_challenge",
    "pvh_approval",
    "pvh_mutation",
    "pvh_event",
    "pvh_exemplar",
    "pvh_guideline",
    "pvh_quarantine",
    "pvh_audit",
)


def postgres_rls_statements() -> list[str]:
    """Generate PostgreSQL Row-Level Security policies enforcing tenant isolation."""
    stmts: list[str] = []
    for table in RLS_TABLES:
        stmts.append(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;")
        stmts.append(
            f"CREATE POLICY {table}_tenant_isolation ON {table} "
            f"USING (organization_id = current_setting('app.organization_id', true)) "
            f"WITH CHECK (organization_id = current_setting('app.organization_id', true));"
        )
    return stmts


class SaaSDatabase:
    """SQLAlchemy session factory supporting PostgreSQL (production) and SQLite (tests)."""

    def __init__(self, url: str):
        kwargs: dict[str, Any] = {}
        if url.startswith("sqlite") and ":memory:" in url:
            from sqlalchemy.pool import StaticPool

            kwargs = {"connect_args": {"check_same_thread": False}, "poolclass": StaticPool}
        self.url = url
        self.engine = create_engine(url, future=True, **kwargs)
        self.Session = sessionmaker(self.engine, expire_on_commit=False)

    def create_all(self) -> None:
        SaaSBase.metadata.create_all(self.engine)

    @contextmanager
    def tenant_session(self, organization_id: str):
        """Yield a transactional session bound to ``app.organization_id`` for PostgreSQL RLS."""
        if not organization_id or not isinstance(organization_id, str):
            raise ValueError("organization_id is required for tenant_session")
        with self.Session.begin() as s:
            if s.bind is not None and s.bind.dialect.name == "postgresql":
                s.execute(text("SELECT set_config('app.organization_id', :org_id, true)"), {"org_id": organization_id})
            yield s

    def list_audit(self, organization_id: str, limit: int = 200) -> list[AuditRecord]:
        with self.Session() as s:
            q = (
                select(AuditRecord)
                .where(AuditRecord.organization_id == organization_id)
                .order_by(AuditRecord.created_at.desc())
                .limit(limit)
            )
            return list(s.scalars(q).all())
