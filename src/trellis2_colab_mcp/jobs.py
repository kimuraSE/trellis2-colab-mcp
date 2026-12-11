"""Job/session records and the per-session single-threaded job queue.

One worker thread per Colab session guarantees that the VM never runs two operations
at once (setup and generations are processed strictly FIFO).
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from trellis2_colab_mcp.logs import JobLog, get_logger

log = get_logger("jobs")

JOB_QUEUED, JOB_RUNNING, JOB_SUCCEEDED, JOB_FAILED = "queued", "running", "succeeded", "failed"
TERMINAL_JOB_STATES = {JOB_SUCCEEDED, JOB_FAILED}

S_STARTING, S_READY, S_FAILED, S_STOPPING, S_STOPPED, S_LOST, S_ORPHANED = (
    "starting",
    "ready",
    "failed",
    "stopping",
    "stopped",
    "lost",
    "orphaned",
)
LIVE_SESSION_STATES = {S_STARTING, S_READY}
BILLABLE_SESSION_STATES = {S_STARTING, S_READY, S_STOPPING, S_ORPHANED}


@dataclass
class JobRecord:
    id: str
    kind: str  # "start_session" | "generate"
    session_id: str
    state: str = JOB_QUEUED
    phase: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    error: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    params: dict[str, Any] = field(default_factory=dict)
    log_path: str = ""
    owner_pid: int = 0

    def elapsed_seconds(self, now: float | None = None) -> float:
        if self.started_at is None:
            return 0.0
        end = self.finished_at or (now or time.time())
        return round(max(0.0, end - self.started_at), 1)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JobRecord:
        known = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        return cls(**known)


@dataclass
class SessionRecord:
    id: str  # also the Colab CLI session name
    label: str
    gpu_type: str
    idle_timeout_minutes: int
    state: str = S_STARTING
    created_at: float = field(default_factory=time.time)
    ready_at: float | None = None
    last_activity_at: float | None = None
    start_job_id: str | None = None
    error: dict[str, Any] | None = None
    remote_info: dict[str, Any] | None = None
    owner_pid: int = 0
    allocated: bool = False
    bootstrapped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionRecord:
        known = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        return cls(**known)


@dataclass
class Job:
    """Runtime wrapper: the persisted record plus its log."""

    record: JobRecord
    log: JobLog


class SessionWorker:
    """Processes the jobs of one session strictly one at a time."""

    _SENTINEL = object()

    def __init__(self, session_id: str, handler: Callable[[Job], None]) -> None:
        self.session_id = session_id
        self._handler = handler
        self._queue: queue.Queue[Any] = queue.Queue()
        self._pending: list[Job] = []
        self._current: Job | None = None
        self._lock = threading.Lock()
        self.stop_event = threading.Event()
        self._thread = threading.Thread(target=self._loop, name=f"trellis2-{session_id}", daemon=True)
        self._thread.start()

    def submit(self, job: Job) -> int:
        """Queue a job; returns its 0-based position (0 = runs next/now)."""
        with self._lock:
            position = len(self._pending) + (1 if self._current else 0)
            self._pending.append(job)
        self._queue.put(job)
        return position

    def busy(self) -> bool:
        with self._lock:
            return self._current is not None or bool(self._pending)

    def cancel_pending(self) -> list[Job]:
        """Remove queued (not yet running) jobs and return them."""
        with self._lock:
            cancelled, self._pending = self._pending, []
        return cancelled

    def shutdown(self) -> None:
        self.stop_event.set()
        self._queue.put(self._SENTINEL)

    def join(self, timeout: float) -> None:
        self._thread.join(timeout)

    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is self._SENTINEL:
                return
            with self._lock:
                if item not in self._pending:  # cancelled while queued
                    continue
                self._pending.remove(item)
                self._current = item
            try:
                self._handler(item)
            except Exception:  # handler records failures itself; never kill the worker
                log.exception("Unhandled error in job %s", item.record.id)
            finally:
                with self._lock:
                    self._current = None
