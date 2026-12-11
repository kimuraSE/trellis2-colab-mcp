"""Secret masking, path policy and private file helpers."""

from __future__ import annotations

import logging
import os
import re
import tempfile
import threading
from collections.abc import Iterable
from pathlib import Path

from trellis2_colab_mcp.errors import Trellis2Error

# ---------------------------------------------------------------------------------------
# Secret masking
# ---------------------------------------------------------------------------------------

_SECRET_ENV_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN")
_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"hf_[A-Za-z0-9]{16,}"), "hf_***"),
    (re.compile(r"ya29\.[A-Za-z0-9._\-]{10,}"), "ya29.***"),
    (re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[A-Za-z0-9._\-~+/=]{8,}"), r"\1***"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-~+/=]{16,}"), r"\1***"),
)

_lock = threading.Lock()
_registered: set[str] = set()


def register_secret(value: str | None) -> None:
    """Remember an exact secret value so it is masked wherever it appears."""
    if value and len(value) >= 8:
        with _lock:
            _registered.add(value)


def register_env_secrets(env: dict[str, str] | None = None) -> None:
    source = os.environ if env is None else env
    for name in _SECRET_ENV_VARS:
        register_secret(source.get(name))


def mask(text: object) -> str:
    """Return ``text`` with every known secret and token-looking substring redacted."""
    out = text if isinstance(text, str) else str(text)
    with _lock:
        secrets = sorted(_registered, key=len, reverse=True)
    for secret in secrets:
        if secret in out:
            out = out.replace(secret, "***")
    for pattern, repl in _PATTERNS:
        out = pattern.sub(repl, out)
    return out


class MaskingFilter(logging.Filter):
    """Logging filter that redacts secrets from messages and formatted tracebacks."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # malformed %-args: keep the raw template
            message = str(record.msg)
        record.msg = mask(message)
        record.args = None
        if record.exc_info:
            formatter = logging.Formatter()
            record.exc_text = mask(formatter.formatException(record.exc_info))
            # Keep exc_info so handlers know an exception happened, but the cached,
            # masked exc_text is what Formatter.format() renders.
        if record.stack_info:
            record.stack_info = mask(record.stack_info)
        return True


def scrubbed_env(base: dict[str, str] | None = None, *, drop_prefixes: Iterable[str] = ("TRELLIS2_",)) -> dict[str, str]:
    """Copy of the environment without secrets, for subprocesses that do not need them."""
    env = dict(os.environ if base is None else base)
    for name in _SECRET_ENV_VARS:
        env.pop(name, None)
    for key in list(env):
        if any(key.startswith(p) for p in drop_prefixes):
            env.pop(key, None)
    return env


# ---------------------------------------------------------------------------------------
# Private files and directories
# ---------------------------------------------------------------------------------------

def secure_mkdir(path: Path) -> Path:
    """Create ``path`` (and parents) and force mode 0o700 on the leaf."""
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    return path


def secure_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write ``data`` to ``path`` with mode 0o600."""
    secure_mkdir(path.parent)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def secure_write_text(path: Path, text: str) -> None:
    secure_write_bytes(path, text.encode("utf-8"))


def private_open_append(path: Path):
    """Open ``path`` for appending text, creating it with mode 0o600."""
    secure_mkdir(path.parent)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    return os.fdopen(fd, "a", encoding="utf-8")


# ---------------------------------------------------------------------------------------
# Path policy
# ---------------------------------------------------------------------------------------

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")


class PathPolicy:
    """Normalises user supplied paths and enforces the optional TRELLIS2_ALLOWED_DIR jail."""

    def __init__(self, allowed_dir: Path | None) -> None:
        self.allowed_dir = allowed_dir.resolve() if allowed_dir else None

    def _normalise(self, raw: str, what: str) -> Path:
        if not isinstance(raw, str) or not raw.strip():
            raise Trellis2Error("invalid_path", f"{what} is empty.", f"Pass an absolute path for {what}.")
        if "\x00" in raw:
            raise Trellis2Error("invalid_path", f"{what} contains a NUL byte.", f"Pass a normal absolute path for {what}.")
        candidate = Path(raw.strip()).expanduser()
        if not candidate.is_absolute():
            raise Trellis2Error(
                "invalid_path",
                f"{what} must be an absolute path (the server's working directory is not predictable).",
                f"Retry with an absolute path for {what}, e.g. one starting with '/' or '~/'.",
            )
        return candidate.resolve()

    def check_allowed(self, path: Path, what: str) -> Path:
        resolved = path.resolve()
        if self.allowed_dir is not None and not resolved.is_relative_to(self.allowed_dir):
            raise Trellis2Error(
                "path_not_allowed",
                f"{what} resolves outside TRELLIS2_ALLOWED_DIR.",
                "Use a path inside the directory configured by TRELLIS2_ALLOWED_DIR, or change that setting.",
                details={"allowed_dir": str(self.allowed_dir)},
            )
        return resolved

    def input_image(self, raw: str, what: str = "input image") -> Path:
        path = self.check_allowed(self._normalise(raw, what), what)
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise Trellis2Error(
                "unsupported_image_type",
                f"{what} must be one of {', '.join(IMAGE_EXTENSIONS)}.",
                "Convert the image to PNG or JPEG and retry.",
            )
        if not path.is_file():
            raise Trellis2Error("file_not_found", f"{what} does not exist: {path}", "Check the path and retry.")
        if not os.access(path, os.R_OK):
            raise Trellis2Error("permission_denied", f"{what} is not readable: {path}", "Fix the file permissions.")
        return path

    def output_file(self, raw: str, *, suffix: str, what: str) -> Path:
        path = self.check_allowed(self._normalise(raw, what), what)
        if path.suffix.lower() != suffix:
            raise Trellis2Error(
                "invalid_output_extension",
                f"{what} must end with '{suffix}'.",
                f"Retry with a path ending in '{suffix}'.",
            )
        if path.exists() and path.is_dir():
            raise Trellis2Error("invalid_path", f"{what} points to a directory: {path}", "Pass a file path.")
        return path

    def ensure_parent(self, path: Path, what: str) -> None:
        parent = path.parent
        self.check_allowed(parent, f"parent directory of {what}")
        parent.mkdir(parents=True, exist_ok=True)
        if not os.access(parent, os.W_OK):
            raise Trellis2Error(
                "permission_denied",
                f"Cannot write into the parent directory of {what}: {parent}",
                "Choose a writable directory.",
            )
