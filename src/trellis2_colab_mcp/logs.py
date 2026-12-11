"""Logging: stderr + private rotating file; per-job masked log files with an in-memory tail."""

from __future__ import annotations

import collections
import logging
import logging.handlers
import os
import sys
import threading
import time
from pathlib import Path

from trellis2_colab_mcp.security import MaskingFilter, mask, private_open_append, secure_mkdir

LOGGER_NAME = "trellis2_colab_mcp"
MAX_TAIL_LINES = 20
MAX_LINE_CHARS = 240

# Library noise that must never reach stdout (and should stay quiet on stderr).
_QUIET_ENV = {
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TQDM_DISABLE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "ORT_LOGGING_LEVEL": "3",
}


def quiet_third_party_env() -> None:
    for key, value in _QUIET_ENV.items():
        os.environ.setdefault(key, value)


class _PrivateRotatingFileHandler(logging.handlers.RotatingFileHandler):
    """RotatingFileHandler whose files are always created with mode 0o600."""

    def _open(self):  # type: ignore[override]
        fd = os.open(self.baseFilename, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        return os.fdopen(fd, self.mode if "a" in self.mode else "a", encoding=self.encoding or "utf-8")


_configured = False


def setup_logging(logs_dir: Path, level: int = logging.INFO) -> Path:
    """Route every log record to stderr and a private file. Never touches stdout."""
    global _configured
    secure_mkdir(logs_dir)
    log_file = logs_dir / "server.log"
    root = logging.getLogger()
    if _configured:
        return log_file
    for handler in list(root.handlers):
        root.removeHandler(handler)

    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    masking = MaskingFilter()

    stderr_handler = logging.StreamHandler(stream=sys.stderr)
    stderr_handler.setFormatter(fmt)
    stderr_handler.addFilter(masking)
    stderr_handler.setLevel(level)

    file_handler = _PrivateRotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    file_handler.setFormatter(fmt)
    file_handler.addFilter(masking)
    file_handler.setLevel(logging.DEBUG)

    root.addHandler(stderr_handler)
    root.addHandler(file_handler)
    root.setLevel(logging.DEBUG)
    for noisy in ("httpx", "httpx2", "httpcore", "urllib3", "huggingface_hub", "filelock", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.captureWarnings(True)
    _configured = True
    return log_file


def get_logger(name: str = "") -> logging.Logger:
    return logging.getLogger(f"{LOGGER_NAME}.{name}" if name else LOGGER_NAME)


def _clip(line: str) -> str:
    line = line.rstrip("\r\n")
    return line if len(line) <= MAX_LINE_CHARS else line[: MAX_LINE_CHARS - 1] + "…"


class JobLog:
    """Append-only, masked log for one job, mirrored into a bounded in-memory tail."""

    def __init__(self, path: Path, tail_size: int = 200) -> None:
        self.path = path
        self._tail: collections.deque[str] = collections.deque(maxlen=tail_size)
        self._lock = threading.Lock()
        secure_mkdir(path.parent)
        if path.exists():
            try:
                with path.open("r", encoding="utf-8", errors="replace") as fh:
                    for line in fh.readlines()[-tail_size:]:
                        self._tail.append(_clip(line))
            except OSError:
                pass

    def write(self, text: str) -> None:
        if not text:
            return
        stamp = time.strftime("%H:%M:%S")
        lines = [ln for ln in mask(text).splitlines() if ln.strip()]
        if not lines:
            return
        with self._lock:
            try:
                with private_open_append(self.path) as fh:
                    for ln in lines:
                        fh.write(f"{stamp} {ln}\n")
            except OSError:
                pass
            for ln in lines:
                self._tail.append(_clip(f"{stamp} {ln}"))

    def tail(self, n: int = MAX_TAIL_LINES) -> list[str]:
        with self._lock:
            items = list(self._tail)
        return items[-n:] if n > 0 else []
