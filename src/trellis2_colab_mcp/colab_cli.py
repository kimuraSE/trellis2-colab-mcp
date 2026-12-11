"""Thin, safe wrapper around the ``colab`` CLI (google-colab-cli).

* every call is ``shell=False`` with an argument list,
* stdin never inherits the MCP stdio pipe (``DEVNULL`` or explicit input),
* stdout/stderr are captured and only ever written (masked) to log files,
* secrets are removed from the subprocess environment,
* calls are serialised process-wide because the CLI keeps unlocked state files.
"""

from __future__ import annotations

import os
import re
import subprocess
import threading
from collections.abc import Sequence
from dataclasses import dataclass

from trellis2_colab_mcp.errors import SessionLostError, Trellis2Error
from trellis2_colab_mcp.logs import JobLog, get_logger
from trellis2_colab_mcp.security import mask, scrubbed_env

log = get_logger("colab")

_CLI_LOCK = threading.RLock()
_SESSION_LINE = re.compile(
    r"^\[(?P<name>[^\]]*)\]\s+(?P<endpoint>\S+)\s*\|\s*Hardware:\s*(?P<hardware>[^|]+?)\s*(?:\|(?P<rest>.*))?$"
)
_BALANCE = re.compile(r"Current balance:\s*(-?[\d.]+)")
_RATE = re.compile(r"Usage rate:\s*(-?[\d.]+)")
_ASSIGNMENTS = re.compile(r"Active assignments:\s*(\d+)")
_SESSION_MISSING = re.compile(r"Session '[^']*' (?:not found|appears to be lost)", re.IGNORECASE)
_AUTH_HINTS = ("401", "403", "unauthenticated", "credentials", "permission denied", "oauth")


@dataclass(frozen=True)
class CliResult:
    returncode: int
    stdout: str
    stderr: str

    @property
    def combined(self) -> str:
        return f"{self.stdout}\n{self.stderr}"


@dataclass(frozen=True)
class ColabSession:
    name: str  # "?" for server-side assignments without local CLI state
    endpoint: str
    hardware: str
    shape: str | None = None


@dataclass(frozen=True)
class CuUsage:
    balance: float | None
    rate_per_hour: float | None
    active_assignments: int | None


def parse_sessions(stdout: str) -> list[ColabSession]:
    sessions: list[ColabSession] = []
    for raw in stdout.splitlines():
        match = _SESSION_LINE.match(raw.strip())
        if not match:
            continue
        rest = match.group("rest") or ""
        shape = None
        shape_match = re.search(r"Shape:\s*([^|]+)", rest)
        if shape_match:
            shape = shape_match.group(1).strip()
        sessions.append(
            ColabSession(
                name=match.group("name").strip(),
                endpoint=match.group("endpoint").strip(),
                hardware=match.group("hardware").strip(),
                shape=shape,
            )
        )
    return sessions


def parse_usage(stdout: str) -> CuUsage | None:
    balance = _BALANCE.search(stdout)
    if not balance:
        return None
    rate = _RATE.search(stdout)
    assignments = _ASSIGNMENTS.search(stdout)
    return CuUsage(
        balance=float(balance.group(1)),
        rate_per_hour=float(rate.group(1)) if rate else None,
        active_assignments=int(assignments.group(1)) if assignments else None,
    )


def _looks_like_auth_error(text: str) -> bool:
    lowered = text.lower()
    return any(h in lowered for h in _AUTH_HINTS)


class ColabCli:
    def __init__(self, executable: str, auth: str | None = None) -> None:
        self.executable = executable
        self.auth = auth

    def build_command(self, args: Sequence[str]) -> list[str]:
        cmd = [self.executable]
        if self.auth:
            cmd.append(f"--auth={self.auth}")
        cmd.extend(str(a) for a in args)
        return cmd

    def run(
        self,
        args: Sequence[str],
        *,
        timeout: float,
        input_text: str | None = None,
        joblog: JobLog | None = None,
        lock_timeout: float | None = None,
    ) -> CliResult:
        cmd = self.build_command(args)
        env = scrubbed_env()
        env.update({"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "400", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
        label = str(args[0]) if args else ""
        if not _CLI_LOCK.acquire(timeout=-1 if lock_timeout is None else lock_timeout):
            raise Trellis2Error(
                "colab_busy",
                "Another colab CLI call (upload/download/exec) is in progress.",
                "Retry in a few seconds.",
            )
        try:
            try:
                proc = subprocess.run(  # noqa: S603 - fixed executable, argument list, no shell
                    cmd,
                    input=input_text,
                    stdin=None if input_text is not None else subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout,
                    env=env,
                    shell=False,
                    start_new_session=True,
                    cwd=os.path.expanduser("~"),
                )
            except subprocess.TimeoutExpired as exc:
                out = mask((exc.stdout or "") if isinstance(exc.stdout, str) else "")
                if joblog:
                    joblog.write(f"[colab {label}] timed out after {int(timeout)}s\n{out}")
                raise Trellis2Error(
                    "colab_timeout",
                    f"`colab {label}` did not finish within {int(timeout)}s.",
                    "Check your network and `colab sessions`; retry the operation.",
                ) from None
            except FileNotFoundError:
                raise Trellis2Error(
                    "colab_cli_not_found",
                    "The colab CLI executable disappeared.",
                    "Reinstall with `uv tool install google-colab-cli` or fix TRELLIS2_COLAB_CLI.",
                ) from None
        finally:
            _CLI_LOCK.release()
        result = CliResult(proc.returncode, mask(proc.stdout or ""), mask(proc.stderr or ""))
        if joblog:
            joblog.write(f"[colab {label}] exit={result.returncode}")
            joblog.write(result.stdout[-20_000:])
            joblog.write(result.stderr[-20_000:])
        log.debug("colab %s -> %s", label, result.returncode)
        return result

    # -- high level helpers ---------------------------------------------------------

    def _raise_for(self, result: CliResult, action: str, session: str | None = None) -> None:
        if result.returncode == 0:
            return
        text = result.combined
        if session and session_lost(result):
            raise SessionLostError(session, f"colab {action} failed")
        if _looks_like_auth_error(text):
            raise Trellis2Error(
                "colab_auth_error",
                f"`colab {action}` was rejected by Google (authentication/authorisation).",
                "Run `colab sessions` in a terminal to sign in again (or set TRELLIS2_COLAB_AUTH=adc after "
                "`gcloud auth application-default login` with the Colab scopes), then retry.",
            )
        tail = " | ".join(line.strip() for line in text.strip().splitlines()[-3:])[:400]
        raise Trellis2Error(
            "colab_command_failed",
            f"`colab {action}` failed (exit {result.returncode}): {tail}",
            "Check `colab sessions` / `colab usage` in a terminal; retry, or pick another GPU type.",
        )

    def new(self, name: str, gpu: str, joblog: JobLog, timeout: float = 600) -> None:
        result = self.run(["new", "-s", name, "--gpu", gpu], timeout=timeout, joblog=joblog)
        if result.returncode != 0 and ("quota" in result.combined.lower() or "entitlement" in result.combined.lower()):
            raise Trellis2Error(
                "gpu_unavailable",
                f"Colab refused to allocate a {gpu} runtime (no quota/entitlement or capacity).",
                "Check your Colab plan and `colab usage`; retry later or choose another gpu_type (e.g. A100).",
            )
        self._raise_for(result, "new")

    def stop(self, name_or_endpoint: str, joblog: JobLog | None = None, timeout: float = 120) -> CliResult:
        return self.run(["stop", "-s", name_or_endpoint], timeout=timeout, joblog=joblog)

    def sessions(self, timeout: float = 60, lock_timeout: float | None = None) -> list[ColabSession]:
        result = self.run(["sessions"], timeout=timeout, lock_timeout=lock_timeout)
        if result.returncode != 0:
            self._raise_for(result, "sessions")
        if "No active sessions" in result.combined:
            return []
        return parse_sessions(result.stdout)

    def usage(self, timeout: float = 60, lock_timeout: float | None = None) -> CuUsage | None:
        result = self.run(["usage"], timeout=timeout, lock_timeout=lock_timeout)
        if result.returncode != 0:
            return None
        return parse_usage(result.stdout)

    def upload(self, name: str, local: str, remote: str, joblog: JobLog, timeout: float = 600) -> None:
        self._raise_for(self.run(["upload", "-s", name, local, remote], timeout=timeout, joblog=joblog), "upload", name)

    def download(self, name: str, remote: str, local: str, joblog: JobLog, timeout: float = 900) -> None:
        self._raise_for(self.run(["download", "-s", name, remote, local], timeout=timeout, joblog=joblog), "download", name)

    def exec_code(self, name: str, code: str, joblog: JobLog | None, timeout: float = 120) -> CliResult:
        """Run Python code in the session kernel. Code is sent via stdin, never argv."""
        result = self.run(
            ["exec", "-s", name, "--timeout", str(int(max(30, timeout - 10)))],
            timeout=timeout,
            input_text=code,
            joblog=joblog,
        )
        if result.returncode != 0 and session_lost(result):
            raise SessionLostError(name, "kernel unreachable")
        return result


def session_lost(result: CliResult) -> bool:
    """True when the CLI reports that the named session no longer exists server-side."""
    return bool(_SESSION_MISSING.search(result.combined))
