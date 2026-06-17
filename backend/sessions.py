"""In-memory state for active recording sessions.

Persistent data lives in SQLite (see ``db.py``); this module only tracks the
transient state of a session that is currently being recorded: where its audio
file is, how much has already been transcribed, the live transcript buffer, and
any pending LLM interjections waiting to be delivered to the client.
"""

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import Mode


@dataclass
class SessionState:
    session_id: str
    mode: Mode
    webm_path: Path
    processed_until: float = 0.0  # seconds of audio already transcribed live
    live_transcript: str = ""
    pending_interjections: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def append_live(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        self.live_transcript = (self.live_transcript + " " + text).strip()


class SessionManager:
    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._lock = threading.Lock()

    def create(self, session_id: str, mode: Mode, webm_path: Path) -> SessionState:
        state = SessionState(session_id=session_id, mode=mode, webm_path=webm_path)
        with self._lock:
            self._sessions[session_id] = state
        return state

    def get(self, session_id: str) -> SessionState | None:
        with self._lock:
            return self._sessions.get(session_id)

    def remove(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)


manager = SessionManager()
