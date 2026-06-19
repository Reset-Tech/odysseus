"""SessionDB — SQLite-backed storage for boardroom sessions.

Uses only the stdlib `sqlite3` (no extra deps). One row per session; the full
structured result is stored as a JSON blob, with the most-queried fields
(idea, summary, created_at) lifted into columns for cheap listing/sorting.

Thread-safety: each method opens its own short-lived connection. SQLite under
WAL handles concurrent readers + a single writer fine for this low-volume
service, and per-call connections sidestep the "SQLite objects created in a
thread can only be used in that thread" pitfall when FastAPI runs handlers
across a threadpool.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger("boardroom.db")

DEFAULT_DB_PATH = os.getenv("BOARDROOM_DB_PATH", "/app/data/boardroom.db")


class SessionDB:
    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self._init_lock = threading.Lock()
        self._ensure_parent_dir()
        self.init()

    # ------------------------------------------------------------------ #
    def _ensure_parent_dir(self) -> None:
        parent = os.path.dirname(os.path.abspath(self.db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def init(self) -> None:
        with self._init_lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id  TEXT PRIMARY KEY,
                    idea        TEXT,
                    summary     TEXT,
                    created_at  TEXT NOT NULL,
                    data        TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_created_at "
                "ON sessions(created_at DESC)"
            )

    # ------------------------------------------------------------------ #
    def save_session(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Persist a session result, assigning id/created_at if absent."""
        session_id = str(result.get("session_id") or uuid.uuid4())
        created_at = str(result.get("created_at") or _now_iso())

        record = dict(result)
        record["session_id"] = session_id
        record["created_at"] = created_at

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions
                    (session_id, idea, summary, created_at, data)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    _as_str(record.get("idea")),
                    _as_str(record.get("summary")),
                    created_at,
                    json.dumps(record, ensure_ascii=False, default=str),
                ),
            )
        return record

    def list_sessions(self, limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
        """Return session summaries, newest first."""
        limit = max(1, min(int(limit), 200))
        offset = max(0, int(offset))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, idea, summary, created_at
                FROM sessions
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [
            {
                "session_id": row["session_id"],
                "idea": row["idea"],
                "summary": row["summary"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Return the full stored session result, or None if not found."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT data FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if not row:
            return None
        try:
            return json.loads(row["data"])
        except ValueError:
            logger.error("Corrupt session row for %s", session_id)
            return None

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM sessions").fetchone()
        return int(row["n"]) if row else 0


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _as_str(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)
