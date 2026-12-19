"""Day 2: Server-owned, durable, resumable long-video tracking executor.

The server owns the entire frame loop on background threads so closing the browser
does not stop a run. Frames are streamed one at a time (O(1) frame memory), every
frame is checkpointed in SQLite, cancellation halts cleanly between frames,
missing/obscured objects are flagged ``review_required`` instead of hallucinated,
and interrupted runs resume from the exact next unfinished frame.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import closing
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .registry import Job, JobAccessError, Operator
from .tracker import TemplateTracker, compute_tracking_metrics

FrameProvider = Callable[[str, int], np.ndarray]
ReferenceProvider = Callable[[str, int, int], dict[int, list[int] | None]]


def _encode_template(arr: np.ndarray) -> bytes:
    buf = BytesIO()
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _decode_template(raw: bytes) -> np.ndarray:
    with Image.open(BytesIO(raw), formats=["PNG"]) as img:
        return np.asarray(img.convert("L"), dtype=np.float32)


class ServerRunner:
    """Durable background executor backed by SQLite (WAL mode)."""

    def __init__(
        self,
        database: str | Path,
        frame_provider: FrameProvider,
        *,
        reference_provider: ReferenceProvider | None = None,
        min_score: float = 0.68,
        reacquire_score: float = 0.72,
        search_margin: int = 16,
        lost_margin: int = 48,
        step_hook: Callable[[str, int], None] | None = None,
    ):
        self.database = str(database)
        self.frame_provider = frame_provider
        self.reference_provider = reference_provider
        self.min_score = min_score
        self.reacquire_score = reacquire_score
        self.search_margin = search_margin
        self.lost_margin = lost_margin
        self.step_hook = step_hook

        self._lock = threading.Lock()
        self._threads: dict[str, threading.Thread] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database, timeout=30)
        db.execute("PRAGMA journal_mode=WAL")
        return db

    def _init_db(self) -> None:
        with closing(self._connect()) as db, db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS server_runs(
                    id TEXT PRIMARY KEY,
                    operator TEXT NOT NULL,
                    cvat_user_id TEXT NOT NULL,
                    task_id INTEGER NOT NULL,
                    job_id TEXT NOT NULL,
                    cvat_job_id INTEGER NOT NULL,
                    source_id TEXT NOT NULL,
                    context_id TEXT UNIQUE NOT NULL,
                    config_digest TEXT NOT NULL,
                    source_digest TEXT NOT NULL,
                    seed TEXT NOT NULL,
                    start_frame INTEGER NOT NULL,
                    end_frame INTEGER NOT NULL,
                    command TEXT NOT NULL,
                    action TEXT NOT NULL,
                    status TEXT NOT NULL,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    last_frame INTEGER,
                    processed_frames INTEGER NOT NULL DEFAULT 0,
                    last_box TEXT,
                    last_known_box TEXT,
                    was_lost INTEGER NOT NULL DEFAULT 0,
                    template_png BLOB,
                    metrics TEXT,
                    error TEXT,
                    created REAL NOT NULL,
                    updated REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS server_frames(
                    run_id TEXT NOT NULL,
                    frame_idx INTEGER NOT NULL,
                    box TEXT,
                    score REAL NOT NULL,
                    state TEXT NOT NULL,
                    occluded INTEGER NOT NULL,
                    recovered INTEGER NOT NULL,
                    PRIMARY KEY(run_id, frame_idx)
                );
                CREATE TABLE IF NOT EXISTS server_events(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    event TEXT NOT NULL,
                    detail TEXT,
                    ts REAL NOT NULL
                );
                """
            )

    def _record_event(self, db: sqlite3.Connection, run_id: str, event: str, detail: str = "") -> None:
        db.execute(
            "INSERT INTO server_events(run_id, event, detail, ts) VALUES(?,?,?,?)",
            (run_id, event, detail, time.time()),
        )

    @staticmethod
    def _run_id(
        operator: Operator,
        job: Job,
        context_id: str,
        start_frame: int,
        seed: list[int],
        action: str,
        config_digest: str,
    ) -> str:
        binding = [
            "server",
            operator.id,
            operator.cvat_user_id,
            job.task_id,
            job.id,
            job.job_id,
            job.source.id,
            context_id,
            start_frame,
            seed,
            action,
            config_digest,
            job.source.digest,
        ]
        return hashlib.sha256(json.dumps(binding, separators=(",", ":")).encode()).hexdigest()

    def start_run(
        self,
        operator: Operator,
        job: Job,
        context_id: str,
        config_digest: str,
        start_frame: int,
        seed: list[int],
        command: str,
        action: str,
        *,
        async_exec: bool = True,
    ) -> dict:
        run_id = self._run_id(operator, job, context_id, start_frame, seed, action, config_digest)
        now = time.time()
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT id, status FROM server_runs WHERE context_id=?", (context_id,)).fetchone()
            if existing is not None:
                if existing[0] != run_id:
                    raise ValueError("Context is already bound to a different server run configuration")
                # Idempotent: return existing run without spawning duplicate work.
                return self.status(existing[0], operator, include_proposals=False)
            db.execute(
                """
                INSERT INTO server_runs(
                    id, operator, cvat_user_id, task_id, job_id, cvat_job_id,
                    source_id, context_id, config_digest, source_digest, seed,
                    start_frame, end_frame, command, action, status,
                    cancel_requested, last_frame, processed_frames, created, updated
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,NULL,0,?,?)
                """,
                (
                    run_id,
                    operator.id,
                    operator.cvat_user_id,
                    job.task_id,
                    job.id,
                    job.job_id,
                    job.source.id,
                    context_id,
                    config_digest,
                    job.source.digest,
                    json.dumps(seed),
                    start_frame,
                    job.frame_end,
                    command,
                    action,
                    "queued",
                    now,
                    now,
                ),
            )
            self._record_event(db, run_id, "queued", f"frames={start_frame}..{job.frame_end}")

        if async_exec:
            self._spawn(run_id)
        else:
            self._execute(run_id)
        return self.status(run_id, operator, include_proposals=False)

    def _spawn(self, run_id: str) -> None:
        with self._lock:
            current = self._threads.get(run_id)
            if current is not None and current.is_alive():
                return
            cancel_event = threading.Event()
            self._cancel_events[run_id] = cancel_event
            thread = threading.Thread(
                target=self._execute,
                args=(run_id, cancel_event),
                name=f"server-run-{run_id[:8]}",
                daemon=True,
            )
            self._threads[run_id] = thread
            thread.start()

    def _execute(self, run_id: str, cancel_event: threading.Event | None = None) -> None:
        try:
            with closing(self._connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute(
                    """
                    SELECT source_id, seed, start_frame, end_frame, status,
                           last_frame, last_box, last_known_box, was_lost, template_png,
                           cancel_requested
                    FROM server_runs WHERE id=?
                    """,
                    (run_id,),
                ).fetchone()
                if row is None:
                    return
                (
                    source_id, seed_json, start_frame, end_frame, status,
                    last_frame, last_box_json, last_known_json, was_lost, template_png,
                    cancel_requested,
                ) = row
                if status == "complete":
                    return
                if cancel_requested or (cancel_event is not None and cancel_event.is_set()):
                    db.execute(
                        "UPDATE server_runs SET status='cancelled', updated=? WHERE id=?",
                        (time.time(), run_id),
                    )
                    self._record_event(db, run_id, "cancelled", "before_loop")
                    return
                db.execute(
                    "UPDATE server_runs SET status='running', error=NULL, updated=? WHERE id=?",
                    (time.time(), run_id),
                )
                self._record_event(db, run_id, "running", f"resume_after={last_frame}")

            seed = json.loads(seed_json)
            next_frame = start_frame if last_frame is None else int(last_frame) + 1
            last_box = json.loads(last_box_json) if last_box_json else None
            last_known_box = json.loads(last_known_json) if last_known_json else None
            lost = bool(was_lost)

            tracker: TemplateTracker | None = None
            if template_png is not None:
                tracker = TemplateTracker(
                    _decode_template(template_png),
                    seed,
                    min_score=self.min_score,
                    reacquire_score=self.reacquire_score,
                    search_margin=self.search_margin,
                    lost_margin=self.lost_margin,
                )

            for idx in range(next_frame, end_frame + 1):
                if cancel_event is not None and cancel_event.is_set():
                    with closing(self._connect()) as db, db:
                        db.execute(
                            "UPDATE server_runs SET status='cancelled', updated=? WHERE id=?",
                            (time.time(), run_id),
                        )
                        self._record_event(db, run_id, "cancelled", f"before_frame={idx}")
                    return

                # Check durable cancel flag so cross-instance/API cancels stop between frames.
                with closing(self._connect()) as db:
                    flag = db.execute(
                        "SELECT cancel_requested FROM server_runs WHERE id=?", (run_id,)
                    ).fetchone()
                if flag and flag[0]:
                    with closing(self._connect()) as db, db:
                        db.execute(
                            "UPDATE server_runs SET status='cancelled', updated=? WHERE id=?",
                            (time.time(), run_id),
                        )
                        self._record_event(db, run_id, "cancelled", f"before_frame={idx}")
                    return

                frame = self.frame_provider(source_id, idx)
                if idx == start_frame:
                    x1, y1, x2, y2 = seed
                    patch = frame[y1:y2, x1:x2]
                    template_png = _encode_template(patch)
                    tracker = TemplateTracker(
                        patch,
                        seed,
                        min_score=self.min_score,
                        reacquire_score=self.reacquire_score,
                        search_margin=self.search_margin,
                        lost_margin=self.lost_margin,
                    )
                    step = {
                        "box": seed,
                        "score": 1.0,
                        "state": "suggestion",
                        "occluded": False,
                        "recovered": False,
                    }
                else:
                    if tracker is None:
                        raise RuntimeError("Missing persisted template for resumed run")
                    step = tracker.track_step(
                        frame,
                        last_box=last_box,
                        was_lost=lost,
                        last_known_box=last_known_box,
                    )

                box = step["box"]
                if box is not None:
                    last_box = box
                    last_known_box = box
                    lost = False
                else:
                    last_box = None
                    lost = True

                # Release frame reference immediately to keep memory O(1).
                del frame

                with closing(self._connect()) as db, db:
                    db.execute("BEGIN IMMEDIATE")
                    db.execute(
                        """
                        INSERT OR REPLACE INTO server_frames(
                            run_id, frame_idx, box, score, state, occluded, recovered
                        ) VALUES(?,?,?,?,?,?,?)
                        """,
                        (
                            run_id,
                            idx,
                            json.dumps(box) if box is not None else None,
                            float(step["score"]),
                            str(step["state"]),
                            int(bool(step["occluded"])),
                            int(bool(step["recovered"])),
                        ),
                    )
                    processed = db.execute(
                        "SELECT COUNT(*) FROM server_frames WHERE run_id=?", (run_id,)
                    ).fetchone()[0]
                    db.execute(
                        """
                        UPDATE server_runs
                        SET last_frame=?, processed_frames=?, last_box=?, last_known_box=?,
                            was_lost=?, template_png=?, updated=?
                        WHERE id=?
                        """,
                        (
                            idx,
                            processed,
                            json.dumps(last_box) if last_box is not None else None,
                            json.dumps(last_known_box) if last_known_box is not None else None,
                            int(lost),
                            template_png,
                            time.time(),
                            run_id,
                        ),
                    )

                if self.step_hook is not None:
                    self.step_hook(run_id, idx)

            metrics_json: str | None = None
            if self.reference_provider is not None:
                reference = self.reference_provider(source_id, start_frame, end_frame)
                with closing(self._connect()) as db:
                    rows = db.execute(
                        "SELECT frame_idx, box, score, state, occluded, recovered "
                        "FROM server_frames WHERE run_id=? ORDER BY frame_idx",
                        (run_id,),
                    ).fetchall()
                proposals = [
                    {
                        "frame": r[0],
                        "box": json.loads(r[1]) if r[1] is not None else None,
                        "score": r[2],
                        "state": r[3],
                        "occluded": bool(r[4]),
                        "recovered": bool(r[5]),
                    }
                    for r in rows
                ]
                metrics_json = json.dumps(compute_tracking_metrics(proposals, reference))

            with closing(self._connect()) as db, db:
                db.execute(
                    "UPDATE server_runs SET status='complete', metrics=?, updated=? WHERE id=?",
                    (metrics_json, time.time(), run_id),
                )
                self._record_event(db, run_id, "complete", f"end_frame={end_frame}")
        except Exception as exc:
            with closing(self._connect()) as db, db:
                db.execute(
                    "UPDATE server_runs SET status='failed', error=?, updated=? WHERE id=?",
                    (f"{type(exc).__name__}: {exc}", time.time(), run_id),
                )
                self._record_event(db, run_id, "failed", str(exc)[:300])
        finally:
            with self._lock:
                self._threads.pop(run_id, None)
                self._cancel_events.pop(run_id, None)

    def cancel(self, run_id: str, operator: Operator) -> dict:
        with closing(self._connect()) as db, db:
            row = db.execute(
                "SELECT operator, status FROM server_runs WHERE id=?", (run_id,)
            ).fetchone()
            if row is None:
                raise JobAccessError(404, "Unknown server run")
            if row[0] != operator.id:
                raise JobAccessError(403, "Run belongs to another operator")
            if row[1] == "complete":
                return self.status(run_id, operator, include_proposals=False)
            db.execute(
                "UPDATE server_runs SET cancel_requested=1, updated=? WHERE id=?",
                (time.time(), run_id),
            )
            self._record_event(db, run_id, "cancel_requested")
            with self._lock:
                ev = self._cancel_events.get(run_id)
                if ev is not None:
                    ev.set()
                thread = self._threads.get(run_id)
            if thread is None or not thread.is_alive():
                db.execute(
                    "UPDATE server_runs SET status='cancelled', updated=? WHERE id=?",
                    (time.time(), run_id),
                )
                self._record_event(db, run_id, "cancelled", "idle_run")
        return self.status(run_id, operator, include_proposals=False)

    def resume(self, run_id: str, operator: Operator, *, async_exec: bool = True) -> dict:
        with closing(self._connect()) as db, db:
            row = db.execute(
                "SELECT operator, status FROM server_runs WHERE id=?", (run_id,)
            ).fetchone()
            if row is None:
                raise JobAccessError(404, "Unknown server run")
            if row[0] != operator.id:
                raise JobAccessError(403, "Run belongs to another operator")
            if row[1] == "complete":
                return self.status(run_id, operator, include_proposals=False)
            db.execute(
                "UPDATE server_runs SET cancel_requested=0, status='queued', updated=? WHERE id=?",
                (time.time(), run_id),
            )
            self._record_event(db, run_id, "resume_requested")
        if async_exec:
            self._spawn(run_id)
        else:
            self._execute(run_id)
        return self.status(run_id, operator, include_proposals=False)

    def wait(self, run_id: str, timeout: float = 60.0) -> bool:
        with self._lock:
            thread = self._threads.get(run_id)
        if thread is None:
            return True
        thread.join(timeout=timeout)
        return not thread.is_alive()

    def status(
        self,
        run_id: str,
        operator: Operator,
        *,
        include_proposals: bool = True,
        offset: int = 0,
        limit: int = 500,
    ) -> dict:
        with closing(self._connect()) as db:
            row = db.execute(
                """
                SELECT id, operator, cvat_user_id, task_id, job_id, cvat_job_id,
                       source_id, context_id, config_digest, source_digest, seed,
                       start_frame, end_frame, command, action, status,
                       cancel_requested, last_frame, processed_frames, metrics, error,
                       created, updated
                FROM server_runs WHERE id=?
                """,
                (run_id,),
            ).fetchone()
            if row is None:
                raise JobAccessError(404, "Unknown server run")
            if row[1] != operator.id:
                raise JobAccessError(403, "Run belongs to another operator")
            proposals: list[dict] = []
            if include_proposals:
                frame_rows = db.execute(
                    """
                    SELECT frame_idx, box, score, state, occluded, recovered
                    FROM server_frames WHERE run_id=?
                    ORDER BY frame_idx LIMIT ? OFFSET ?
                    """,
                    (run_id, max(1, min(limit, 5000)), max(0, offset)),
                ).fetchall()
                proposals = [
                    {
                        "frame": r[0],
                        "box": json.loads(r[1]) if r[1] is not None else None,
                        "score": r[2],
                        "state": r[3],
                        "occluded": bool(r[4]),
                        "recovered": bool(r[5]),
                    }
                    for r in frame_rows
                ]
        total = int(row[12]) - int(row[11]) + 1
        return {
            "run_id": row[0],
            "operator_id": row[1],
            "cvat_user_id": row[2],
            "task_id": row[3],
            "job_id": row[4],
            "cvat_job_id": row[5],
            "source_id": row[6],
            "context_id": row[7],
            "config_digest": row[8],
            "source_digest": row[9],
            "selection": json.loads(row[10]),
            "start_frame": row[11],
            "frame_end": row[12],
            "total_frames": total,
            "command": row[13],
            "action": row[14],
            "status": row[15],
            "cancel_requested": bool(row[16]),
            "last_frame": row[17],
            "processed_frames": row[18],
            "metrics": json.loads(row[19]) if row[19] else None,
            "error": row[20],
            "created": row[21],
            "updated": row[22],
            "server_owned": True,
            "write_to_cvat": False,
            "proposals": proposals,
        }

    def events(self, run_id: str, operator: Operator) -> list[dict]:
        with closing(self._connect()) as db:
            row = db.execute("SELECT operator FROM server_runs WHERE id=?", (run_id,)).fetchone()
            if row is None:
                raise JobAccessError(404, "Unknown server run")
            if row[0] != operator.id:
                raise JobAccessError(403, "Run belongs to another operator")
            rows = db.execute(
                "SELECT event, detail, ts FROM server_events WHERE run_id=? ORDER BY id",
                (run_id,),
            ).fetchall()
        return [{"event": r[0], "detail": r[1], "ts": r[2]} for r in rows]
