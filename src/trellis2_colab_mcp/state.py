"""Persistent local state (sessions + recent jobs) so a restarted server can find leftovers."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from trellis2_colab_mcp.logs import get_logger
from trellis2_colab_mcp.security import secure_write_text

STATE_VERSION = 1
MAX_JOBS_KEPT = 100

log = get_logger("state")


class StateStore:
    """Tiny JSON document store written atomically with mode 0o600."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.RLock()
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        empty: dict[str, Any] = {"version": STATE_VERSION, "sessions": {}, "jobs": {}}
        if not self.path.exists():
            return empty
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            log.warning("State file unreadable (%s); starting with empty state.", type(exc).__name__)
            return empty
        if not isinstance(data, dict) or data.get("version") != STATE_VERSION:
            return empty
        data.setdefault("sessions", {})
        data.setdefault("jobs", {})
        return data

    def _flush(self) -> None:
        jobs: dict[str, Any] = self._data["jobs"]
        if len(jobs) > MAX_JOBS_KEPT:
            ordered = sorted(jobs.items(), key=lambda kv: kv[1].get("created_at", 0))
            self._data["jobs"] = dict(ordered[-MAX_JOBS_KEPT:])
        secure_write_text(self.path, json.dumps(self._data, indent=2, sort_keys=True))

    def sessions(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return json.loads(json.dumps(self._data["sessions"]))

    def jobs(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return json.loads(json.dumps(self._data["jobs"]))

    def put_session(self, session_id: str, record: dict[str, Any]) -> None:
        with self._lock:
            self._data["sessions"][session_id] = record
            self._flush()

    def put_job(self, job_id: str, record: dict[str, Any]) -> None:
        with self._lock:
            self._data["jobs"][job_id] = record
            self._flush()
