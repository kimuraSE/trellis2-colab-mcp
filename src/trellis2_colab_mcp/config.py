"""Runtime configuration, injected exclusively through environment variables."""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from trellis2_colab_mcp.errors import Trellis2Error

APP_NAME = "trellis2-colab-mcp"

# --- Upstream identifiers (public, not user specific) -------------------------------
TRELLIS2_MODEL_ID = "microsoft/TRELLIS.2-4B"
DINOV3_MODEL_ID = "facebook/dinov3-vitl16-pretrain-lvd1689m"
TRELLIS2_REPO_URL = "https://github.com/microsoft/TRELLIS.2.git"
DEFAULT_TRELLIS2_REF = "main"

# --- Colab GPU catalogue -------------------------------------------------------------
# VRAM in GiB; TRELLIS.2 upstream recommends >= 24 GiB.
GPU_VRAM_GB: dict[str, int] = {"T4": 16, "L4": 24, "G4": 96, "A100": 40, "H100": 80}
MIN_RECOMMENDED_VRAM_GB = 24

# --- Ranges (validated with ge/le, never with enums) --------------------------------
IDLE_TIMEOUT_MIN, IDLE_TIMEOUT_MAX, IDLE_TIMEOUT_DEFAULT = 5, 60, 20
TEXTURE_SIZE_MIN, TEXTURE_SIZE_MAX, TEXTURE_SIZE_DEFAULT = 512, 4096, 2048
TARGET_FACES_MIN, TARGET_FACES_MAX, TARGET_FACES_DEFAULT = 5_000, 1_000_000, 120_000
SEED_MAX = 2**31 - 1

# --- Time budgets (seconds) ----------------------------------------------------------
SETUP_MAX_SECONDS = 100 * 60  # source build fallback can be slow on a fresh VM
JOB_MAX_SECONDS = 40 * 60
MAX_RESPONSE_BYTES = 10_240

_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_GIT_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,99}$")
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"", "0", "false", "no", "off"}


def _parse_bool(name: str, raw: str | None) -> bool:
    value = (raw or "").strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise Trellis2Error(
        "invalid_config",
        f"Environment variable {name} must be true/false (got an unrecognised value).",
        f"Set {name}=true or {name}=false in the MCP server's env block.",
    )


def _default_cache_dir() -> Path:
    from platformdirs import user_cache_dir

    return Path(user_cache_dir(APP_NAME, appauthor=False))


@dataclass(frozen=True)
class Settings:
    hf_token: str | None
    cache_repo: str | None
    cache_repo_type: str
    cache_auto_upload: bool
    colab_cli: str | None
    colab_auth: str | None
    local_cache_dir: Path
    allowed_dir: Path | None
    birefnet_model: str
    trellis2_ref: str
    hf_token_source: str | None = None  # "env" (HF_TOKEN) or "hf_login" (cached by `hf auth login`)

    # Derived locations (all created with 0o700 by security.secure_mkdir).
    @property
    def models_dir(self) -> Path:
        return self.local_cache_dir / "models"

    @property
    def logs_dir(self) -> Path:
        return self.local_cache_dir / "logs"

    @property
    def jobs_log_dir(self) -> Path:
        return self.logs_dir / "jobs"

    @property
    def tmp_dir(self) -> Path:
        return self.local_cache_dir / "tmp"

    @property
    def state_path(self) -> Path:
        return self.local_cache_dir / "state.json"

    def require_hf_token(self) -> str:
        if not self.hf_token:
            raise Trellis2Error(
                "missing_hf_token",
                "No Hugging Face token found (neither HF_TOKEN nor a cached `hf auth login` token). It is "
                "required to download TRELLIS.2 and the gated DINOv3 model on the Colab VM.",
                "Run `hf auth login` once, or create a token at https://huggingface.co/settings/tokens (read "
                "scope; write if TRELLIS2_CACHE_AUTO_UPLOAD=true) and set HF_TOKEN in the MCP server env, then restart.",
            )
        return self.hf_token

    def require_colab_cli(self) -> str:
        if not self.colab_cli:
            raise Trellis2Error(
                "colab_cli_not_found",
                "The `colab` CLI (google-colab-cli) was not found on PATH.",
                "Install it with `uv tool install google-colab-cli`, run `colab sessions` once in a terminal "
                "to sign in, or set TRELLIS2_COLAB_CLI to the absolute path of the executable.",
            )
        return self.colab_cli


def _hf_login_token(env: Mapping[str, str]) -> str | None:
    """Token stored by `hf auth login` / `huggingface-cli login` (honours HF_TOKEN_PATH / HF_HOME)."""
    raw_path = (env.get("HF_TOKEN_PATH") or "").strip()
    if raw_path:
        path = Path(raw_path).expanduser()
    else:
        hf_home = (env.get("HF_HOME") or "").strip()
        base = Path(hf_home).expanduser() if hf_home else Path(env.get("XDG_CACHE_HOME") or "~/.cache").expanduser() / "huggingface"
        path = base / "token"
    try:
        token = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return token or None


def _resolve_colab_cli(raw: str | None) -> str | None:
    if raw:
        candidate = Path(raw).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate.resolve())
        return None
    found = shutil.which("colab")
    return str(Path(found).resolve()) if found else None


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build :class:`Settings` from environment variables (validated, no secrets logged)."""
    env = os.environ if env is None else env

    token = (env.get("HF_TOKEN") or "").strip() or None
    token_source = "env" if token else None
    if token is None:
        token = _hf_login_token(env)
        token_source = "hf_login" if token else None

    cache_repo = (env.get("TRELLIS2_CACHE_REPO") or "").strip() or None
    if cache_repo and not _REPO_ID_RE.match(cache_repo):
        raise Trellis2Error(
            "invalid_config",
            "TRELLIS2_CACHE_REPO must look like '<namespace>/<repo-name>'.",
            "Fix TRELLIS2_CACHE_REPO (for example 'your-hf-name/trellis2-colab-cache') or unset it.",
        )
    repo_type = (env.get("TRELLIS2_CACHE_REPO_TYPE") or "model").strip().lower()
    if repo_type not in {"model", "dataset"}:
        raise Trellis2Error(
            "invalid_config",
            "TRELLIS2_CACHE_REPO_TYPE must be 'model' or 'dataset'.",
            "Set TRELLIS2_CACHE_REPO_TYPE=model (default) or dataset.",
        )
    auto_upload = _parse_bool("TRELLIS2_CACHE_AUTO_UPLOAD", env.get("TRELLIS2_CACHE_AUTO_UPLOAD"))

    colab_auth = (env.get("TRELLIS2_COLAB_AUTH") or "").strip().lower() or None
    if colab_auth not in {None, "oauth2", "adc"}:
        raise Trellis2Error(
            "invalid_config",
            "TRELLIS2_COLAB_AUTH must be 'oauth2' or 'adc'.",
            "Unset TRELLIS2_COLAB_AUTH (CLI default) or set it to oauth2 / adc.",
        )

    raw_cache = (env.get("TRELLIS2_LOCAL_CACHE_DIR") or "").strip()
    cache_dir = Path(raw_cache).expanduser().resolve() if raw_cache else _default_cache_dir().resolve()

    raw_allowed = (env.get("TRELLIS2_ALLOWED_DIR") or "").strip()
    allowed_dir: Path | None = None
    if raw_allowed:
        allowed_dir = Path(raw_allowed).expanduser().resolve()
        if not allowed_dir.is_dir():
            raise Trellis2Error(
                "invalid_config",
                "TRELLIS2_ALLOWED_DIR does not point to an existing directory.",
                "Create the directory or fix TRELLIS2_ALLOWED_DIR, then restart the server.",
            )

    birefnet = (env.get("TRELLIS2_BIREFNET_MODEL") or "lite").strip().lower()
    if birefnet not in {"lite", "general"}:
        raise Trellis2Error(
            "invalid_config",
            "TRELLIS2_BIREFNET_MODEL must be 'lite' or 'general'.",
            "Unset it (default 'lite', 224 MB) or set 'general' (973 MB, higher quality).",
        )

    ref = (env.get("TRELLIS2_REPO_REF") or DEFAULT_TRELLIS2_REF).strip()
    if not _GIT_REF_RE.match(ref) or ".." in ref:
        raise Trellis2Error(
            "invalid_config",
            "TRELLIS2_REPO_REF contains unsupported characters.",
            "Use a branch, tag or commit SHA of microsoft/TRELLIS.2 (default: main).",
        )

    return Settings(
        hf_token=token,
        cache_repo=cache_repo,
        cache_repo_type=repo_type,
        cache_auto_upload=auto_upload,
        colab_cli=_resolve_colab_cli((env.get("TRELLIS2_COLAB_CLI") or "").strip() or None),
        colab_auth=colab_auth,
        local_cache_dir=cache_dir,
        allowed_dir=allowed_dir,
        birefnet_model=birefnet,
        trellis2_ref=ref,
        hf_token_source=token_source,
    )
