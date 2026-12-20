"""Lightweight local SQLite memory store for rolling dialogue and verified action receipts.

Stores zero secrets, zero credentials, and zero raw audio.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any


def default_memory_db_path() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    base = Path(local_app) / "ProjectVisionHarness" if local_app else Path.home() / ".local" / "share" / "ProjectVisionHarness"
    base.mkdir(parents=True, exist_ok=True)
    return base / "memory.db"


class LocalMemoryStore:
    """Thread-safe SQLite memory for multi-turn conversation and computer-use receipts."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = str(path) if path is not None else str(default_memory_db_path())
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS action_receipts (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    args_json TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    status TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    change_score REAL NOT NULL,
                    verified INTEGER NOT NULL,
                    provenance TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS preferences (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    @staticmethod
    def _now() -> str:
        return dt.datetime.now(dt.timezone.utc).isoformat()

    def append_turn(self, session_id: str, role: str, content: str) -> None:
        clean = (content or "").strip()[:4000]
        if not clean:
            return
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO conversation_turns (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (session_id, role, clean, self._now()),
            )

    def recent_turns(self, session_id: str, limit: int = 12) -> list[dict[str, str]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT role, content FROM conversation_turns
                WHERE session_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (session_id, max(1, int(limit))),
            ).fetchall()
        return [{"role": str(r["role"]), "content": str(r["content"])} for r in reversed(rows)]

    def record_receipt(
        self,
        *,
        session_id: str,
        goal: str,
        tool_name: str,
        args: dict[str, Any],
        risk_level: str,
        status: str,
        detail: str,
        change_score: float,
        verified: bool,
        provenance: str,
    ) -> str:
        rid = uuid.uuid4().hex
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO action_receipts
                (id, session_id, goal, tool_name, args_json, risk_level, status, detail, change_score, verified, provenance, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    session_id,
                    (goal or "")[:500],
                    tool_name,
                    json.dumps(args, default=str)[:2000],
                    risk_level,
                    status,
                    (detail or "")[:1000],
                    float(change_score),
                    1 if verified else 0,
                    provenance,
                    self._now(),
                ),
            )
        return rid

    def list_receipts(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, session_id, goal, tool_name, args_json, risk_level, status, detail, change_score, verified, provenance, created_at
                FROM action_receipts
                ORDER BY created_at DESC LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [
            {
                "id": str(r["id"]),
                "session_id": str(r["session_id"]),
                "goal": str(r["goal"]),
                "tool_name": str(r["tool_name"]),
                "args": json.loads(str(r["args_json"])),
                "risk_level": str(r["risk_level"]),
                "status": str(r["status"]),
                "detail": str(r["detail"]),
                "change_score": float(r["change_score"]),
                "verified": bool(r["verified"]),
                "provenance": str(r["provenance"]),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]

    def set_preference(self, key: str, value: Any) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO preferences (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (key, json.dumps(value, default=str), self._now()),
            )

    def get_preference(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._conn.execute("SELECT value_json FROM preferences WHERE key = ?", (key,)).fetchone()
        return json.loads(str(row["value_json"])) if row is not None else default

    def close(self) -> None:
        with self._lock:
            self._conn.close()
