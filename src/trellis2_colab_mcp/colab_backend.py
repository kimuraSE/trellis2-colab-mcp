"""High-level Colab operations used by the service (and replaced by a fake in tests)."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Protocol

from trellis2_colab_mcp.colab_cli import ColabCli, ColabSession, CuUsage, session_lost
from trellis2_colab_mcp.errors import SessionLostError, Trellis2Error
from trellis2_colab_mcp.logs import JobLog, get_logger
from trellis2_colab_mcp.security import secure_mkdir

log = get_logger("backend")

MARKER = "@@T2W@@"
WORKER_MODULE = "trellis2_mcp_worker"
REMOTE_WORKER_PATH = f"/content/{WORKER_MODULE}.py"
REMOTE_TOKEN_PATH = "/content/trellis2_mcp_token"  # deleted on the VM right after it is read
REMOTE_SETUP_PATH = "/content/trellis2_mcp_setup.json"
REMOTE_JOBS_DIR = "/content/trellis2_mcp/jobs"
REMOTE_LOGS_DIR = "/content/trellis2_mcp/logs"
# The kernel answers slowly while pip/nvcc saturate the VM; 90 s was exceeded in practice.
POLL_TIMEOUT_S = 180
# The first exec on a fresh VM includes starting the Jupyter kernel; 120 s was exceeded
# in practice. begin_setup is idempotent for the same task id, so one retry is safe.
BOOTSTRAP_EXEC_TIMEOUT_S = 300
_RETRYABLE_BOOTSTRAP_CODES = frozenset({"colab_timeout", "remote_protocol_error"})
ALLOWED_ACTIONS = frozenset({"ping", "begin_setup", "begin_generate", "poll", "shutdown"})


@dataclass
class RemotePoll:
    found: bool
    ready: bool = False
    state: str | None = None
    phase: str | None = None
    error: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    lines: list[str] = field(default_factory=list)
    offset: int = 0


class Backend(Protocol):
    def allocate(self, name: str, gpu: str, joblog: JobLog) -> None: ...
    def bootstrap(self, name: str, setup_cfg: dict[str, Any], hf_token: str, task_id: str, joblog: JobLog) -> None: ...
    def poll(self, name: str, task_id: str, offset: int, joblog: JobLog) -> RemotePoll: ...
    def submit_generate(self, name: str, job_id: str, image: Path, request: dict[str, Any], joblog: JobLog) -> None: ...
    def fetch_output(self, name: str, job_id: str, local_path: Path, joblog: JobLog) -> None: ...
    def fetch_task_log(self, name: str, task_id: str, local_path: Path, joblog: JobLog | None) -> bool: ...
    def shutdown_vm(self, name: str, joblog: JobLog | None) -> bool: ...
    def release(self, name_or_endpoint: str, joblog: JobLog | None) -> bool: ...
    def list_sessions(self, *, lock_timeout: float | None = None) -> list[ColabSession]: ...
    def usage(self, *, lock_timeout: float | None = None) -> CuUsage | None: ...


def worker_source() -> str:
    return resources.files("trellis2_colab_mcp.remote").joinpath(f"{WORKER_MODULE}.py").read_text(encoding="utf-8")


def build_snippet(action: str, args: dict[str, Any] | None = None) -> str:
    """Python code sent to the kernel via stdin. Only fixed actions + JSON literals."""
    if action not in ALLOWED_ACTIONS:
        raise ValueError(f"unsupported remote action: {action}")
    payload = json.dumps(args or {}, separators=(",", ":"), sort_keys=True)
    return (
        "import sys\n"
        "if '/content' not in sys.path:\n"
        "    sys.path.insert(0, '/content')\n"
        f"import {WORKER_MODULE} as _t2w\n"
        f"_t2w.entry({action!r}, {payload!r})\n"
    )


def parse_marker(stdout: str) -> dict[str, Any] | None:
    found: dict[str, Any] | None = None
    for line in stdout.splitlines():
        idx = line.find(MARKER)
        if idx < 0:
            continue
        try:
            data = json.loads(line[idx + len(MARKER):])
        except ValueError:
            continue
        if isinstance(data, dict):
            found = data
    return found


class ColabBackend:
    def __init__(self, cli: ColabCli, tmp_dir: Path) -> None:
        self.cli = cli
        self.tmp_dir = tmp_dir

    # -- helpers --------------------------------------------------------------------

    def _private_tmp(self, data: bytes, suffix: str) -> Path:
        secure_mkdir(self.tmp_dir)
        fd, raw = tempfile.mkstemp(prefix="t2-", suffix=suffix, dir=self.tmp_dir)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
        except BaseException:
            Path(raw).unlink(missing_ok=True)
            raise
        return Path(raw)

    def _call(self, name: str, action: str, args: dict[str, Any], joblog: JobLog | None, timeout: float = 120) -> dict[str, Any]:
        result = self.cli.exec_code(name, build_snippet(action, args), joblog, timeout=timeout)
        payload = parse_marker(result.stdout)
        if payload is None:
            if session_lost(result):
                raise SessionLostError(name, "kernel unreachable")
            raise Trellis2Error(
                "remote_protocol_error",
                f"The VM worker did not answer '{action}' (exit {result.returncode}).",
                "Usually transient; it is retried automatically. If it persists, stop and restart the session.",
            )
        if not payload.get("ok", False):
            raise Trellis2Error(
                "remote_error",
                f"VM worker rejected '{action}': {payload.get('error', 'unknown error')}",
                "Stop the session and start a new one if this repeats.",
            )
        return payload

    # -- Backend protocol -------------------------------------------------------------

    def allocate(self, name: str, gpu: str, joblog: JobLog) -> None:
        try:
            before = {s.endpoint for s in self.cli.sessions()}
        except Trellis2Error:
            before = None
        try:
            self.cli.new(name, gpu, joblog)
        except BaseException:
            # A timed-out / failed `colab new` may still have created a VM: release anything new.
            if before is not None:
                try:
                    for s in self.cli.sessions():
                        if s.endpoint not in before and s.name in (name, "?"):
                            joblog.write(f"releasing partially allocated runtime {s.endpoint}")
                            self.cli.stop(s.name if s.name == name else s.endpoint, joblog)
                except Exception as exc:  # best effort, the original error matters more
                    joblog.write(f"cleanup after failed allocation failed: {type(exc).__name__}")
            raise

    def bootstrap(self, name: str, setup_cfg: dict[str, Any], hf_token: str, task_id: str, joblog: JobLog) -> None:
        worker = self._private_tmp(worker_source().encode("utf-8"), ".py")
        cfg = self._private_tmp(json.dumps(setup_cfg).encode("utf-8"), ".json")
        token = self._private_tmp(hf_token.encode("utf-8"), ".tok")
        try:
            self.cli.upload(name, str(worker), REMOTE_WORKER_PATH, joblog)
            self.cli.upload(name, str(cfg), REMOTE_SETUP_PATH, joblog)
            # The token travels as a file (never argv, env flags or exec history).
            self.cli.upload(name, str(token), REMOTE_TOKEN_PATH, joblog)
        finally:
            for path in (worker, cfg, token):
                path.unlink(missing_ok=True)
        for attempt in (1, 2):
            try:
                self._call(name, "begin_setup", {"task_id": task_id}, joblog, timeout=BOOTSTRAP_EXEC_TIMEOUT_S)
                return
            except Trellis2Error as exc:
                if attempt == 2 or exc.code not in _RETRYABLE_BOOTSTRAP_CODES:
                    raise
                joblog.write(f"begin_setup not confirmed ({exc.code}); retrying once (idempotent for this task id)")

    def poll(self, name: str, task_id: str, offset: int, joblog: JobLog) -> RemotePoll:
        data = self._call(name, "poll", {"task_id": task_id, "offset": int(offset)}, joblog=None, timeout=POLL_TIMEOUT_S)
        return RemotePoll(
            found=bool(data.get("found")),
            ready=bool(data.get("ready")),
            state=data.get("state"),
            phase=data.get("phase"),
            error=data.get("error"),
            result=data.get("result"),
            lines=[str(x) for x in data.get("lines") or []],
            offset=int(data.get("offset") or offset),
        )

    def submit_generate(self, name: str, job_id: str, image: Path, request: dict[str, Any], joblog: JobLog) -> None:
        req = self._private_tmp(json.dumps(request).encode("utf-8"), ".json")
        try:
            self.cli.upload(name, str(image), f"{REMOTE_JOBS_DIR}/{job_id}_input.png", joblog)
            self.cli.upload(name, str(req), f"{REMOTE_JOBS_DIR}/{job_id}_request.json", joblog)
        finally:
            req.unlink(missing_ok=True)
        self._call(name, "begin_generate", {"job_id": job_id}, joblog)

    def fetch_output(self, name: str, job_id: str, local_path: Path, joblog: JobLog) -> None:
        self.cli.download(name, f"{REMOTE_JOBS_DIR}/{job_id}.glb", str(local_path), joblog)

    def fetch_task_log(self, name: str, task_id: str, local_path: Path, joblog: JobLog | None) -> bool:
        """Download the VM-side task log (full verbose build output). Best effort."""
        try:
            self.cli.download(name, f"{REMOTE_LOGS_DIR}/{task_id}.log", str(local_path), joblog, timeout=300)
            return True
        except Trellis2Error as exc:
            if joblog:
                joblog.write(f"could not download the VM log ({exc.code})")
            return False

    def shutdown_vm(self, name: str, joblog: JobLog | None) -> bool:
        try:
            self._call(name, "shutdown", {}, joblog, timeout=60)
            return True
        except Trellis2Error as exc:
            if joblog:
                joblog.write(f"in-VM unassign not confirmed ({exc.code}); relying on `colab stop`")
            return False

    def release(self, name_or_endpoint: str, joblog: JobLog | None) -> bool:
        try:
            result = self.cli.stop(name_or_endpoint, joblog)
        except Trellis2Error as exc:
            if joblog:
                joblog.write(f"colab stop failed: {exc.code}")
            return False
        return result.returncode == 0 or session_lost(result)

    def list_sessions(self, *, lock_timeout: float | None = None) -> list[ColabSession]:
        return self.cli.sessions(lock_timeout=lock_timeout)

    def usage(self, *, lock_timeout: float | None = None) -> CuUsage | None:
        return self.cli.usage(lock_timeout=lock_timeout)
