"""Portable storage via SQLAlchemy. Any SQLAlchemy URL works (sqlite, postgresql, mysql...).

Embeddings are stored as JSON lists so no database-specific vector type is required.
Vector search runs through the VectorIndex interface (see memory.py), so a pgvector or
external index can be swapped in without touching the pipeline.
"""
from __future__ import annotations

import datetime as dt
import uuid
from typing import Any, Optional

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


def _id() -> str:
    return uuid.uuid4().hex


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class Base(DeclarativeBase):
    pass


class GuidelineEntry(Base):
    __tablename__ = "guideline_entry"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    class_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    text: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(String(40), default="edge_case")
    version: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(20), default="draft")   # draft|approved|retired
    source: Mapped[str] = mapped_column(String(40), default="manual")
    evidence: Mapped[Any] = mapped_column(JSON, default=dict)
    approved_by: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=_now)


class Exemplar(Base):
    __tablename__ = "exemplar"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    class_name: Mapped[str] = mapped_column(String(200), index=True)
    is_negative: Mapped[bool] = mapped_column(Boolean, default=False)
    crop_png_b64: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    embedding: Mapped[Any] = mapped_column(JSON)
    quality_score: Mapped[float] = mapped_column(Float, default=1.0)
    source_task: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    source_frame: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=_now)


class Correction(Base):
    __tablename__ = "correction"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    task_id: Mapped[int] = mapped_column(Integer, index=True)
    frame: Mapped[int] = mapped_column(Integer)
    category: Mapped[str] = mapped_column(String(40), index=True)
    class_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True, index=True)
    before: Mapped[Any] = mapped_column(JSON, default=dict)
    after: Mapped[Any] = mapped_column(JSON, default=dict)
    verdict: Mapped[Any] = mapped_column(JSON, default=dict)
    annotator: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=_now)


class Track(Base):
    __tablename__ = "track"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    task_id: Mapped[int] = mapped_column(Integer, index=True)
    class_votes: Mapped[Any] = mapped_column(JSON, default=dict)
    final_class: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    n_frames: Mapped[int] = mapped_column(Integer, default=0)


class Run(Base):
    __tablename__ = "run"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    task_id: Mapped[int] = mapped_column(Integer, index=True)
    status: Mapped[str] = mapped_column(String(20), default="running")
    config: Mapped[Any] = mapped_column(JSON, default=dict)
    metrics: Mapped[Any] = mapped_column(JSON, default=dict)
    started_at: Mapped[dt.datetime] = mapped_column(DateTime, default=_now)
    finished_at: Mapped[Optional[dt.datetime]] = mapped_column(DateTime, nullable=True)


class Store:
    def __init__(self, url: str):
        kwargs: dict = {}
        if url.startswith("sqlite") and ":memory:" in url:
            from sqlalchemy.pool import StaticPool
            kwargs = {"connect_args": {"check_same_thread": False}, "poolclass": StaticPool}
        self.engine = create_engine(url, future=True, **kwargs)
        self.Session = sessionmaker(self.engine, expire_on_commit=False)
        Base.metadata.create_all(self.engine)

    # ---- guidelines
    def add_guideline(self, text: str, class_name: Optional[str] = None, kind: str = "edge_case",
                      status: str = "draft", source: str = "manual", evidence: Optional[dict] = None,
                      approved_by: Optional[str] = None) -> GuidelineEntry:
        with self.Session.begin() as s:
            g = GuidelineEntry(text=text, class_name=class_name, kind=kind, status=status,
                               source=source, evidence=evidence or {}, approved_by=approved_by)
            s.add(g)
        return g

    def guidelines_for(self, class_names: list[str]) -> list[GuidelineEntry]:
        with self.Session() as s:
            q = select(GuidelineEntry).where(GuidelineEntry.status == "approved")
            rows = s.scalars(q).all()
        return [g for g in rows if g.class_name is None or g.class_name in class_names]

    def list_guidelines(self, status: Optional[str] = None) -> list[GuidelineEntry]:
        with self.Session() as s:
            q = select(GuidelineEntry)
            if status:
                q = q.where(GuidelineEntry.status == status)
            return list(s.scalars(q).all())

    def set_guideline_status(self, gid: str, status: str, approved_by: Optional[str] = None) -> bool:
        with self.Session.begin() as s:
            g = s.get(GuidelineEntry, gid)
            if g is None:
                return False
            g.status = status
            if approved_by:
                g.approved_by = approved_by
            if status == "approved":
                g.version += 1
            return True

    # ---- exemplars
    def add_exemplar(self, **kw) -> Exemplar:
        with self.Session.begin() as s:
            e = Exemplar(**kw)
            s.add(e)
        return e

    def exemplars(self, class_names: list[str]) -> list[Exemplar]:
        with self.Session() as s:
            q = select(Exemplar).where(Exemplar.class_name.in_(class_names))
            return list(s.scalars(q).all())

    # ---- corrections
    def add_corrections(self, rows: list[dict]) -> int:
        with self.Session.begin() as s:
            for r in rows:
                s.add(Correction(**r))
        return len(rows)

    def correction_counts(self) -> dict[tuple, int]:
        with self.Session() as s:
            rows = s.scalars(select(Correction)).all()
        out: dict[tuple, int] = {}
        for r in rows:
            k = (r.class_name, r.category)
            out[k] = out.get(k, 0) + 1
        return out

    # ---- tracks and runs
    def save_track(self, **kw) -> None:
        with self.Session.begin() as s:
            s.merge(Track(**kw))

    def new_run(self, task_id: int, config: dict) -> Run:
        with self.Session.begin() as s:
            r = Run(task_id=task_id, config=config)
            s.add(r)
        return r

    def finish_run(self, run_id: str, metrics: dict, status: str = "done") -> None:
        with self.Session.begin() as s:
            r = s.get(Run, run_id)
            r.metrics, r.status, r.finished_at = metrics, status, _now()

    def get_run(self, run_id: str) -> Optional[Run]:
        with self.Session() as s:
            return s.get(Run, run_id)
