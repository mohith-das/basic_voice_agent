"""SQLite persistence for sessions, diarized transcript segments, and LLM
interjections. Uses the stdlib ``sqlite3`` module; call the async wrappers
from request handlers so the blocking work runs in a thread.
"""

import os
import sqlite3
import time
from contextlib import contextmanager
from typing import Any, Iterator, Optional

from config import DB_PATH, RECORDINGS_DIR

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id            TEXT PRIMARY KEY,
    mode          TEXT NOT NULL,
    status        TEXT NOT NULL,          -- recording | processing | done | error
    title         TEXT,
    created_at    REAL NOT NULL,
    stopped_at    REAL,
    recording_path TEXT,
    summary       TEXT,
    notes         TEXT
);

CREATE TABLE IF NOT EXISTS segments (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seq         INTEGER NOT NULL,
    speaker     TEXT,                     -- raw diarization label e.g. SPEAKER_00
    role        TEXT,                     -- friendly label e.g. Doctor
    start       REAL,
    end         REAL,
    text        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS interjections (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    ts          REAL NOT NULL,
    trigger     TEXT NOT NULL,            -- manual | wake_word | auto
    query       TEXT,
    reply       TEXT
);

CREATE INDEX IF NOT EXISTS idx_segments_session ON segments(session_id, seq);
CREATE INDEX IF NOT EXISTS idx_interjections_session ON interjections(session_id, ts);
"""


def init_db() -> None:
    os.makedirs(RECORDINGS_DIR, exist_ok=True)
    with _connect() as conn:
        conn.executescript(_SCHEMA)


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


# --- Sessions ------------------------------------------------------------

def create_session(session_id: str, mode: str, recording_path: str) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT INTO sessions (id, mode, status, created_at, recording_path) "
            "VALUES (?, ?, 'recording', ?, ?)",
            (session_id, mode, time.time(), recording_path),
        )


def finalize_session(
    session_id: str,
    *,
    status: str,
    title: Optional[str] = None,
    recording_path: Optional[str] = None,
    summary: Optional[str] = None,
    notes: Optional[str] = None,
) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE sessions SET status=?, stopped_at=?, title=COALESCE(?, title), "
            "recording_path=COALESCE(?, recording_path), summary=?, notes=? WHERE id=?",
            (status, time.time(), title, recording_path, summary, notes, session_id),
        )


def set_status(session_id: str, status: str) -> None:
    with _connect() as conn:
        conn.execute("UPDATE sessions SET status=? WHERE id=?", (status, session_id))


def replace_segments(session_id: str, segments: list[dict[str, Any]]) -> None:
    """Replace all stored segments for a session (used on stop and relabel)."""
    with _connect() as conn:
        conn.execute("DELETE FROM segments WHERE session_id=?", (session_id,))
        conn.executemany(
            "INSERT INTO segments (session_id, seq, speaker, role, start, end, text) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    session_id,
                    i,
                    s.get("speaker"),
                    s.get("role"),
                    s.get("start"),
                    s.get("end"),
                    s.get("text", ""),
                )
                for i, s in enumerate(segments)
            ],
        )


def update_notes_summary(session_id: str, *, summary: Optional[str], notes: Optional[str]) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE sessions SET summary=?, notes=? WHERE id=?",
            (summary, notes, session_id),
        )


def add_interjection(session_id: str, trigger: str, query: str, reply: str) -> int:
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO interjections (session_id, ts, trigger, query, reply) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, time.time(), trigger, query, reply),
        )
        return int(cur.lastrowid)


# --- Reads ---------------------------------------------------------------

def list_sessions() -> list[dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, mode, status, title, created_at, stopped_at FROM sessions "
            "ORDER BY created_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]


def get_session(session_id: str) -> Optional[dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        if row is None:
            return None
        session = dict(row)
        seg_rows = conn.execute(
            "SELECT seq, speaker, role, start, end, text FROM segments "
            "WHERE session_id=? ORDER BY seq",
            (session_id,),
        ).fetchall()
        session["segments"] = [dict(r) for r in seg_rows]
        intj_rows = conn.execute(
            "SELECT id, ts, trigger, query, reply FROM interjections "
            "WHERE session_id=? ORDER BY ts",
            (session_id,),
        ).fetchall()
        session["interjections"] = [dict(r) for r in intj_rows]
        return session


def get_segments(session_id: str) -> list[dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT seq, speaker, role, start, end, text FROM segments "
            "WHERE session_id=? ORDER BY seq",
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]
