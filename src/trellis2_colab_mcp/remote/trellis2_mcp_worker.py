"""TRELLIS.2 worker that runs *inside* the Google Colab VM.

It is uploaded verbatim by trellis2-colab-mcp and driven through short ``colab exec``
calls. Top-level code uses the standard library only (so it can be unit tested on any
machine); GPU / TRELLIS imports happen lazily inside the functions that need them.

Protocol: every ``entry(action, args_json)`` call prints exactly one line
``@@T2W@@<json>`` to stdout. Long work (setup, generation) runs in kernel background
threads; the local server polls with ``entry("poll", ...)``.

Cost safety: ``start_watchdog`` launches a *detached process* (it survives kernel
crashes) that calls ``google.colab.runtime.unassign()`` when the heartbeat says the
worker has been idle longer than the idle timeout, or busy beyond a hard deadline.

Secrets: the Hugging Face token arrives as an uploaded file (never in code, argv or
exec history), is moved to ~/.cache/huggingface/token (0600) and never printed.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.request
import uuid
from typing import Any

MARKER = "@@T2W@@"
UPLOAD_DIR = "/content"
TOKEN_UPLOAD = os.path.join(UPLOAD_DIR, "trellis2_mcp_token")  # not hidden: Jupyter refuses hidden uploads
SETUP_UPLOAD = os.path.join(UPLOAD_DIR, "trellis2_mcp_setup.json")
BASE = os.environ.get("TRELLIS2_REMOTE_BASE", "/content/trellis2_mcp")
JOBS_DIR = os.path.join(BASE, "jobs")
LOGS_DIR = os.path.join(BASE, "logs")
SRC_DIR = os.path.join(BASE, "src")
EXT_SRC_DIR = os.path.join(BASE, "ext_src")
WHEELS_DIR = os.path.join(BASE, "wheels")
HEARTBEAT = os.path.join(BASE, "heartbeat.json")
WATCHDOG_PID = os.path.join(BASE, "watchdog.pid")
WATCHDOG_LOG = os.path.join(LOGS_DIR, "watchdog.log")
TOOLS_DIR = os.path.join(BASE, "tools")  # uv lives here (pip --target), never in system site-packages
VENV_DIR = os.path.join(BASE, "venv")  # pinned TRELLIS.2 runtime (see PINNED_STACK)
INFER_DIR = os.path.join(BASE, "inference")
INFER_STATUS = os.path.join(INFER_DIR, "status.json")
INFER_LOG = os.path.join(LOGS_DIR, "inference.log")
CUDA_PREFIX = os.path.join(BASE, "cuda12")  # micromamba-provided CUDA 12.8 toolkit (cache miss only)
MAMBA_ROOT = os.path.join(BASE, "mamba")
APT_CUDA_HOME = "/usr/local/cuda-12.8"

# The runtime TRELLIS.2 runs in, independent of whatever Colab preinstalls. torch 2.8 is the
# newest release with prebuilt flash-attn wheels (and an xformers that does not need mslk).
PINNED_STACK = {
    "python": "3.12",
    "torch": "2.8.0",
    "torchvision": "0.23.0",
    "torch_index": "https://download.pytorch.org/whl/cu128",
    "cuda": "12.8",
    "flash_attn": "2.8.3",
    "xformers": "0.0.32.post2",
    "transformers": ">=4.56,<5",
}

CACHE_SCHEMA = "v2"
EXT_ARCHIVE = "extensions.tgz"
REPO_ARCHIVE = "trellis2_repo.tgz"
MANIFEST = "manifest.json"

SECRET_ENV = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{16,}")

BASIC_PACKAGES = [
    # Build tools for `pip wheel --no-build-isolation` in the venv: `uv venv --seed` adds only
    # pip on Python >= 3.12 (setuptools/wheel are not seeded); flash-attn's setup.py also
    # imports packaging and psutil.
    "setuptools>=64",
    "wheel",
    "packaging",
    "psutil",
    "imageio",
    "imageio-ffmpeg",
    "tqdm",
    "easydict",
    "opencv-python-headless",
    "ninja",
    "trimesh",
    # TRELLIS.2's DINOv3 extractor reads 4.x internals (rope_embeddings, layer); 5.x renamed them.
    "transformers" + PINNED_STACK["transformers"],
    "kornia",
    "timm",
    "zstandard",
    "plyfile",
    "huggingface_hub[hf_xet]",
    "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8",
]
# (name, git url, ref or None, recursive)
EXTENSION_SOURCES = [
    ("nvdiffrast", "https://github.com/NVlabs/nvdiffrast.git", "v0.4.0", False),
    ("nvdiffrec", "https://github.com/JeffreyXiang/nvdiffrec.git", "renderutils", False),
    ("CuMesh", "https://github.com/JeffreyXiang/CuMesh.git", None, True),
    ("FlexGEMM", "https://github.com/JeffreyXiang/FlexGEMM.git", None, True),
]

# ---------------------------------------------------------------------------------------
# Pure helpers (unit tested locally)
# ---------------------------------------------------------------------------------------


def scrub(text: str) -> str:
    """Remove anything that looks like a Hugging Face token."""
    out = _TOKEN_RE.sub("hf_***", text)
    for name in SECRET_ENV:
        value = os.environ.get(name)
        if value and len(value) >= 8:
            out = out.replace(value, "***")
    return out


# Lines worth surfacing from a failed build (compiler / linker / OOM), and pip boilerplate
# that matches "error" but carries no information about the cause.
_ERROR_LINE_RE = re.compile(
    # (?:error|exception)\s*: also covers Python exceptions such as "torch.OutOfMemoryError: ..."
    r"((?:error|exception)\s*:|\berror\s+[A-Z]\d+|fatal error|nvcc fatal|undefined reference|internal compiler error"
    r"|cannot find -l|undefined symbol|out of memory|\bKilled\b|signal 9)",
    re.IGNORECASE,
)
_ERROR_NOISE_RE = re.compile(
    r"(subprocess-exited-with-error|Failed building wheel|Failed to build|Could not build wheels"
    r"|This error originates from a subprocess|metadata-generation-failed|legacy-install-failure"
    r"|ERROR: Failed to build one or more wheels|did not run successfully)",
    re.IGNORECASE,
)
_KILLED_RE = re.compile(r"(\bKilled\b|signal 9)", re.IGNORECASE)
MAX_ERROR_LINES = 5
MAX_ERROR_LINE_CHARS = 200
MAX_ERROR_MESSAGE_CHARS = 1000


def extract_error_lines(text: str, max_lines: int = MAX_ERROR_LINES) -> list[str]:
    """Pick the first distinct compiler/linker/OOM error lines from build output (scrubbed)."""
    found: list[str] = []
    seen: set[str] = set()
    for raw in text.splitlines():
        line = raw.strip()
        if not line or not _ERROR_LINE_RE.search(line) or _ERROR_NOISE_RE.search(line):
            continue
        line = scrub(line)
        if len(line) > MAX_ERROR_LINE_CHARS:
            line = line[: MAX_ERROR_LINE_CHARS - 3] + "..."
        if line in seen:
            continue
        seen.add(line)
        found.append(line)
        if len(found) >= max_lines:
            break
    return found


def failure_message(label: str, outcome: str, output: str) -> str:
    """One bounded, scrubbed sentence describing why a command failed."""
    lines = extract_error_lines(output)
    message = f"{label} failed ({outcome})"
    if lines:
        message += ": " + " | ".join(lines)
    else:
        message += "; no compiler error lines were found in its output"
    if any(_KILLED_RE.search(line) for line in lines):
        message += " [the process was killed: likely out of memory; lower MAX_JOBS]"
    message = scrub(message)
    if len(message) > MAX_ERROR_MESSAGE_CHARS:
        message = message[: MAX_ERROR_MESSAGE_CHARS - 3] + "..."
    return message


# Compatibility patches for third-party extension sources, applied right after cloning.
# Exact-text replacements only (no regex), each identified by an id and applied at most once.
#   {"id": "...", "repo": "<EXTENSION_SOURCES name or 'o-voxel'>", "path": "<file in repo>",
#    "find": "<exact original text>", "replace": "<new text>",
#    "when": "<optional key of PATCH_CONDITIONS: apply only on runtimes that need it>"}
#
# torch >= 2.14 headers refuse anything below C++20 ("#error C++20 or later compatible
# compiler is required to use PyTorch"), but these setup.py files append -std=c++17 after
# torch's own -std=c++20, so the last flag wins and every translation unit fails.
_CXX20_FLAG = {"find": '"-std=c++17"', "replace": '"-std=c++20"', "when": "torch_requires_cxx20"}
EXTENSION_PATCHES: list[dict[str, str]] = [
    {"id": "cumesh-cxx20", "repo": "CuMesh", "path": "setup.py", **_CXX20_FLAG},
    {"id": "flexgemm-cxx20", "repo": "FlexGEMM", "path": "setup.py", **_CXX20_FLAG},
    {"id": "ovoxel-cxx20", "repo": "o-voxel", "path": "setup.py", **_CXX20_FLAG},
]
PATCH_CONDITIONS = {
    "torch_requires_cxx20": lambda env: bool(env.get("torch_requires_cxx20")),
}
_CXX20_REQUIRED_RE = re.compile(r"#\s*error\s+C\+\+20 or later")


def torch_requires_cxx20(header_text: str) -> bool:
    """True when torch's ``torch/all.h`` hard-requires C++20."""
    return bool(_CXX20_REQUIRED_RE.search(header_text))

_HASH_COMMENT_SUFFIXES = (".py", ".txt", ".cmake", ".toml", ".cfg", ".sh")


def patch_marker(patch_id: str, path: str) -> str:
    text = f"trellis2-colab-mcp compatibility patch: {patch_id}"
    return f"# {text}" if path.endswith(_HASH_COMMENT_SUFFIXES) else f"/* {text} */"


def apply_source_patch(text: str, patch: dict[str, str]) -> tuple[str, str]:
    """Return (new_text, status) with status 'applied' | 'already applied' | 'not applicable'."""
    marker = patch_marker(patch["id"], patch["path"])
    if marker in text:
        return text, "already applied"
    if patch["find"] not in text:
        return text, "not applicable"
    return f"{marker}\n" + text.replace(patch["find"], patch["replace"]), "applied"


def venv_python() -> str:
    return os.path.join(VENV_DIR, "bin", "python")


def uv_bin() -> str:
    return os.path.join(TOOLS_DIR, "bin", "uv")


def uv_bootstrap_command(system_python: str) -> list[str]:
    """Install uv into TOOLS_DIR only (``--target``): Colab's site-packages stay untouched."""
    return [system_python, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--target", TOOLS_DIR, "uv"]


def venv_create_command() -> list[str]:
    return [uv_bin(), "venv", "--python", PINNED_STACK["python"], "--seed", VENV_DIR]


def torch_install_command() -> list[str]:
    return [
        uv_bin(), "pip", "install", "--python", venv_python(),
        f"torch=={PINNED_STACK['torch']}", f"torchvision=={PINNED_STACK['torchvision']}",
        "--index-url", PINNED_STACK["torch_index"],
    ]


def constraints_text() -> str:
    """Keeps dependency installs from replacing the pinned torch."""
    return f"torch=={PINNED_STACK['torch']}\ntorchvision=={PINNED_STACK['torchvision']}\n"


def deps_install_command(constraints_path: str) -> list[str]:
    return [uv_bin(), "pip", "install", "--python", venv_python(), "--constraint", constraints_path, *BASIC_PACKAGES]


def build_manifest(key: str, env: dict[str, Any], attn: str, ref: str, commit: str, wheels: list[str]) -> dict[str, Any]:
    """Cache manifest: what was built, for which pinned runtime and GPU."""
    return {
        "schema": CACHE_SCHEMA,
        "key": key,
        "pinned_stack": dict(PINNED_STACK),
        "env": env,
        "attn_backend": attn,
        "trellis2_ref": ref,
        "trellis2_commit": commit,
        "wheels": sorted(wheels),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def sanitize_ref(ref: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", ref)[:80] or "default"


NVIDIA_SMI_QUERY = ["nvidia-smi", "--query-gpu=compute_cap,name,memory.total", "--format=csv,noheader,nounits"]


def parse_nvidia_smi(output: str) -> dict[str, Any] | None:
    """Parse ``compute_cap, name, memory.total(MiB)`` of the first GPU (no torch needed)."""
    parts: list[str] = []
    for line in output.splitlines():
        candidate = [part.strip() for part in line.split(",")]
        if len(candidate) >= 3 and re.fullmatch(r"\d+\.\d+", candidate[0]):
            parts = candidate
            break
    if not parts:
        return None
    major, minor = parts[0].split(".")
    try:
        vram_gb: float | None = round(float(parts[2]) / 1024, 1)
    except ValueError:
        vram_gb = None
    return {"arch": parts[0], "sm": f"{major}{minor}", "gpu_name": parts[1], "vram_gb": vram_gb}


def cache_key(sm: str, ref: str, stack: dict[str, str] | None = None) -> str:
    """Cache folder for prebuilt extensions: schema / pinned python+torch+cuda / GPU sm / TRELLIS ref.

    Deliberately independent of whatever torch/CUDA Colab preinstalls, so a Colab image
    update does not invalidate the cache.
    """
    stack = stack or PINNED_STACK
    py = stack["python"].replace(".", "")
    cuda = stack["cuda"].replace(".", "")
    return f"{CACHE_SCHEMA}/py{py}-torch{stack['torch']}-cu{cuda}-sm{sm}/{sanitize_ref(ref)}"


def watchdog_decision(
    hb: dict[str, Any] | None,
    now: float,
    default_idle_timeout_s: float,
    started_at: float,
    kernel_alive: bool = True,
) -> tuple[bool, str]:
    """Return (should_unassign, reason) for the current heartbeat."""
    if not hb:
        hb = {"state": "idle", "updated_at": started_at}
    state = hb.get("state", "idle")
    try:
        idle_timeout = float(hb.get("idle_timeout_s") or default_idle_timeout_s)
    except (TypeError, ValueError):
        idle_timeout = default_idle_timeout_s
    try:
        updated = float(hb.get("updated_at") or started_at)
    except (TypeError, ValueError):
        updated = started_at
    if state == "shutdown":
        return True, "shutdown requested"
    if state == "busy":
        deadline = hb.get("busy_deadline")
        if deadline is not None and now > float(deadline):
            return True, "busy deadline exceeded (hung job?)"
        if not kernel_alive and now - updated > idle_timeout:
            return True, "kernel died and idle timeout elapsed"
        return False, "busy"
    if now - updated > idle_timeout:
        return True, f"idle for {int(now - updated)}s > {int(idle_timeout)}s"
    return False, "idle"


def _atomic_write_json(path: str, data: dict[str, Any], mode: int = 0o600) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    with os.fdopen(fd, "w") as fh:
        json.dump(data, fh)
    os.replace(tmp, path)


def _read_json(path: str) -> dict[str, Any] | None:
    try:
        with open(path) as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _pid_alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------------------
# Heartbeat + watchdog
# ---------------------------------------------------------------------------------------

_IDLE_TIMEOUT_S = 20 * 60.0


def write_heartbeat(state: str, busy_seconds: float | None = None) -> None:
    now = time.time()
    _atomic_write_json(
        HEARTBEAT,
        {
            "state": state,
            "updated_at": now,
            "busy_deadline": (now + busy_seconds) if busy_seconds else None,
            "idle_timeout_s": _IDLE_TIMEOUT_S,
            "pid": os.getpid(),
        },
    )


def unassign_runtime(log: Any = None) -> bool:
    """Release this VM. Uses google.colab.runtime.unassign(), then a direct POST fallback."""
    say = log or (lambda msg: None)
    outcome: dict[str, Any] = {}

    def _official() -> None:
        try:
            from google.colab import runtime  # type: ignore[import-not-found]

            runtime.unassign()
            outcome["ok"] = True
        except Exception as exc:  # eval_js fails outside a kernel even after the POST succeeded
            outcome["error"] = repr(exc)

    worker = threading.Thread(target=_official, daemon=True)
    worker.start()
    worker.join(60)
    if outcome.get("ok"):
        say("runtime.unassign() completed")
        return True
    say(f"runtime.unassign() not confirmed ({outcome.get('error', 'timeout')}); trying direct POST")
    addr = os.environ.get("TBE_RUNTIME_ADDR")
    if not addr:
        say("TBE_RUNTIME_ADDR missing; cannot POST /unassign")
        return False
    try:
        req = urllib.request.Request(f"http://{addr}/unassign", data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - VM-local endpoint
            ok = 200 <= resp.status < 300
        say(f"POST /unassign -> {'ok' if ok else 'failed'}")
        return ok
    except Exception as exc:
        say(f"POST /unassign failed: {exc!r}")
        return False


def watchdog_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="trellis2-watchdog")
    parser.add_argument("--heartbeat", default=HEARTBEAT)
    parser.add_argument("--idle-timeout", type=float, default=_IDLE_TIMEOUT_S)
    parser.add_argument("--interval", type=float, default=15.0)
    args = parser.parse_args(argv)
    started = time.time()

    def log(msg: str) -> None:
        sys.stdout.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {scrub(msg)}\n")
        sys.stdout.flush()

    log(f"watchdog started pid={os.getpid()} idle_timeout={int(args.idle_timeout)}s")
    attempts = 0
    while True:
        hb = _read_json(args.heartbeat)
        alive = _pid_alive(hb.get("pid")) if hb else True
        fire, reason = watchdog_decision(hb, time.time(), args.idle_timeout, started, alive)
        if fire:
            attempts += 1
            log(f"releasing VM: {reason} (attempt {attempts})")
            unassign_runtime(log)
            time.sleep(60)  # if we are still alive, the release did not happen yet: retry
            continue
        time.sleep(args.interval)


def start_watchdog(idle_timeout_s: float) -> int:
    """Start (once) the detached watchdog process; returns its pid."""
    os.makedirs(LOGS_DIR, exist_ok=True)
    existing = _read_json(WATCHDOG_PID)
    if existing and _pid_alive(existing.get("pid")):
        return int(existing["pid"])
    env = {k: v for k, v in os.environ.items() if k not in SECRET_ENV}
    log_fh = open(WATCHDOG_LOG, "a")  # noqa: SIM115 - handed to the child process
    proc = subprocess.Popen(
        [sys.executable, os.path.abspath(__file__), "watchdog", "--idle-timeout", str(int(idle_timeout_s))],
        stdin=subprocess.DEVNULL,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
        env=env,
        cwd=UPLOAD_DIR if os.path.isdir(UPLOAD_DIR) else "/",
    )
    _atomic_write_json(WATCHDOG_PID, {"pid": proc.pid, "started_at": time.time()})
    return proc.pid


# ---------------------------------------------------------------------------------------
# Tasks executed in kernel background threads
# ---------------------------------------------------------------------------------------


class TaskFailed(Exception):
    def __init__(self, code: str, message: str, next_action: str) -> None:
        super().__init__(message)
        self.code, self.message, self.next_action = code, message, next_action


class Task:
    def __init__(self, task_id: str, kind: str) -> None:
        self.id = task_id
        self.kind = kind
        self.state = "running"
        self.phase = "queued"
        self.error: dict[str, str] | None = None
        self.result: dict[str, Any] | None = None
        self.started = time.time()
        self.finished: float | None = None
        os.makedirs(LOGS_DIR, exist_ok=True)
        self.log_path = os.path.join(LOGS_DIR, f"{task_id}.log")

    def log(self, msg: str) -> None:
        with open(self.log_path, "a") as fh:
            for line in scrub(str(msg)).splitlines() or [""]:
                fh.write(f"{time.strftime('%H:%M:%S')} {line}\n")

    def set_phase(self, phase: str) -> None:
        self.phase = phase
        self.log(f"== phase: {phase}")

    def _output_since(self, offset: int, limit: int = 4_000_000) -> str:
        """Text the current command appended to the log (last ``limit`` bytes at most)."""
        try:
            with open(self.log_path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                end = fh.tell()
                fh.seek(max(offset, end - limit))
                return fh.read().decode("utf-8", "replace")
        except OSError:
            return ""

    def run(
        self,
        cmd: list[str],
        *,
        timeout: float,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        label: str | None = None,
    ) -> None:
        """Run a command with output appended to the task log (never to the kernel stdout).

        On failure the extracted compiler/linker error lines of *this* command are put
        into the TaskFailed message, so they reach ``trellis2_status`` before the VM is gone.
        """
        name = label or " ".join(os.path.basename(part) for part in cmd[:3])
        self.log("$ " + " ".join(cmd))
        try:
            offset = os.path.getsize(self.log_path)
        except OSError:
            offset = 0
        self._last_output_offset = offset  # output of this command starts here
        with open(self.log_path, "a") as fh:
            proc = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=cwd
            )
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise TaskFailed(
                    "command_timeout",
                    failure_message(name, f"timed out after {int(timeout)}s", self._output_since(offset)),
                    "Retry; if it repeats, see the remote log saved next to the job log.",
                ) from None
        if rc != 0:
            raise TaskFailed(
                "command_failed",
                failure_message(name, f"exit {rc}", self._output_since(offset)),
                "See the error lines above and the remote log saved next to the job log.",
            )

    def run_and_read(self, cmd: list[str], **kwargs: Any) -> str:
        """``run`` and return only what the command printed (not the ``$ cmd`` log line)."""
        self.run(cmd, **kwargs)
        return self._output_since(self._last_output_offset)


_TASKS: dict[str, Task] = {}
_STATE: dict[str, Any] = {"inference_proc": None, "config": None, "setup_task": None, "env": None, "attn": None}
_GPU_LOCK = threading.Lock()


def _spawn(task: Task, target: Any, *args: Any) -> None:
    def runner() -> None:
        try:
            task.result = target(task, *args)
            task.state = "succeeded"
        except TaskFailed as exc:
            task.error = {"code": exc.code, "message": scrub(exc.message), "next_action": exc.next_action}
            task.state = "failed"
            task.log(f"FAILED: {exc.code}: {exc.message}")
        except Exception as exc:  # report everything; the local side decides what to do
            task.error = {
                "code": "remote_error",
                "message": scrub(f"{type(exc).__name__}: {exc}")[:800],
                "next_action": "See the log tail; retry, or stop the session and start a new one.",
            }
            task.state = "failed"
            task.log(scrub(traceback.format_exc()))
        finally:
            task.finished = time.time()

    _TASKS[task.id] = task
    threading.Thread(target=runner, name=f"t2w-{task.id}", daemon=True).start()


def _pip(task: Any, python: str, args: list[str], timeout: float = 1800, env: dict[str, str] | None = None) -> None:
    task.run([python, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", *args], timeout=timeout, env=env)


def _load_token(task: Task) -> None:
    if not os.path.exists(TOKEN_UPLOAD):
        if not os.environ.get("HF_TOKEN"):
            raise TaskFailed("missing_hf_token", "HF token was not delivered to the VM.", "Set HF_TOKEN for the MCP server and restart the session.")
        return
    with open(TOKEN_UPLOAD) as fh:
        token = fh.read().strip()
    os.remove(TOKEN_UPLOAD)
    if not token:
        raise TaskFailed("missing_hf_token", "Uploaded HF token was empty.", "Check HF_TOKEN and restart the session.")
    os.environ["HF_TOKEN"] = token
    hf_home = os.path.expanduser("~/.cache/huggingface")
    os.makedirs(hf_home, mode=0o700, exist_ok=True)
    fd = os.open(os.path.join(hf_home, "token"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(token)
    task.log("HF token installed (value hidden)")


PROBE_MARKER = "@@PROBE@@"
# Runs in the pinned venv (never in the kernel): versions + the C++ standard torch demands.
PROBE_CODE = (
    "import json, os, sys\n"
    "import torch\n"
    "info = {'python': '%d.%d' % sys.version_info[:2], 'torch': torch.__version__, 'cuda': torch.version.cuda,\n"
    "        'cuda_available': torch.cuda.is_available()}\n"
    "hdr = os.path.join(os.path.dirname(torch.__file__), 'include', 'torch', 'csrc', 'api', 'include', 'torch', 'all.h')\n"
    "try:\n"
    "    info['all_h'] = open(hdr, encoding='utf-8', errors='replace').read()[:4000]\n"
    "except OSError:\n"
    "    info['all_h'] = ''\n"
    "sys.stdout.write('" + PROBE_MARKER + "' + json.dumps(info) + '\\n')\n"
)


def parse_probe_output(text: str, gpu: dict[str, Any]) -> dict[str, Any]:
    """Merge the venv probe with nvidia-smi facts into the session environment description."""
    info: dict[str, Any] | None = None
    for line in text.splitlines():
        idx = line.find(PROBE_MARKER)
        if idx >= 0:
            try:
                info = json.loads(line[idx + len(PROBE_MARKER):])
            except ValueError:
                continue
    if info is None:
        raise TaskFailed("probe_failed", "The pinned runtime did not report its versions.", "See the log tail; start a new session.")
    if not str(info.get("torch", "")).startswith(PINNED_STACK["torch"]):
        raise TaskFailed(
            "pinned_runtime_mismatch",
            f"The venv has torch {info.get('torch')} instead of the pinned {PINNED_STACK['torch']}.",
            "Start a new session; if it repeats, report it with the remote log.",
        )
    if not info.get("cuda_available"):
        raise TaskFailed(
            "no_gpu",
            f"torch {info.get('torch')} in the pinned runtime cannot see the GPU ({gpu.get('gpu_name')}).",
            "Start a new session with a GPU type such as L4; report it if the problem persists.",
        )
    return {
        "python": info.get("python"),
        "torch": info.get("torch"),
        "cuda": info.get("cuda"),
        "sm": gpu["sm"],
        "arch": gpu["arch"],
        "gpu_name": gpu.get("gpu_name"),
        "vram_gb": gpu.get("vram_gb"),
        "torch_requires_cxx20": torch_requires_cxx20(info.get("all_h") or ""),
    }


def _gpu_info(task: Task) -> dict[str, Any]:
    try:
        gpu = parse_nvidia_smi(task.run_and_read(NVIDIA_SMI_QUERY, timeout=120, label="nvidia-smi"))
    except TaskFailed:
        gpu = None
    if gpu is None:
        raise TaskFailed("no_gpu", "No NVIDIA GPU is visible on the VM.", "Start the session with a GPU type such as L4 or A100.")
    task.log("gpu: " + json.dumps(gpu))
    return gpu


def _probe_env(task: Task, python: str, gpu: dict[str, Any]) -> dict[str, Any]:
    env = parse_probe_output(task.run_and_read([python, "-c", PROBE_CODE], timeout=600, label="runtime probe"), gpu)
    task.log("environment: " + json.dumps(env))
    return env


def _create_venv(task: Task) -> str:
    """uv (in TOOLS_DIR) -> Python 3.12 venv -> pinned torch -> dependencies. Returns its python."""
    env = {k: v for k, v in os.environ.items() if k not in SECRET_ENV}
    env["UV_NO_PROGRESS"] = "1"
    task.run(uv_bootstrap_command(sys.executable), timeout=600, env=env, label="uv install")
    task.run(venv_create_command(), timeout=900, env=env, label="python 3.12 venv")
    task.run(torch_install_command(), timeout=2400, env=env, label="torch install")
    constraints = os.path.join(BASE, "constraints.txt")
    with open(constraints, "w") as fh:
        fh.write(constraints_text())
    task.run(deps_install_command(constraints), timeout=1800, env=env, label="dependency install")
    return venv_python()


def _hf_api(token: str | None):
    from huggingface_hub import HfApi

    return HfApi(token=token)


def _safe_extract(archive: str, dest: str) -> None:
    with tarfile.open(archive, "r:gz") as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest, filter="data")
        else:  # pragma: no cover - Python < 3.12
            base = os.path.realpath(dest)
            for member in tar.getmembers():
                target = os.path.realpath(os.path.join(dest, member.name))
                if not target.startswith(base + os.sep) or member.issym() or member.islnk():
                    raise TaskFailed("unsafe_archive", "Cache archive contains unsafe paths.", "Delete the cache entry and rebuild.")
            tar.extractall(dest)


def _restore_cache(task: Task, cfg: dict[str, Any], key: str) -> dict[str, Any] | None:
    from huggingface_hub import hf_hub_download

    repo, repo_type = cfg["cache_repo"], cfg.get("cache_repo_type", "model")
    try:
        manifest_path = hf_hub_download(repo, f"{key}/{MANIFEST}", repo_type=repo_type)
        ext_path = hf_hub_download(repo, f"{key}/{EXT_ARCHIVE}", repo_type=repo_type)
        repo_path = hf_hub_download(repo, f"{key}/{REPO_ARCHIVE}", repo_type=repo_type)
    except Exception as exc:
        task.log(f"cache miss for {key} ({type(exc).__name__}); falling back to source build")
        return None
    manifest = _read_json(manifest_path) or {}
    shutil.rmtree(WHEELS_DIR, ignore_errors=True)
    shutil.rmtree(SRC_DIR, ignore_errors=True)
    os.makedirs(SRC_DIR, exist_ok=True)
    _safe_extract(ext_path, BASE)
    _safe_extract(repo_path, SRC_DIR)
    task.log(f"restored cache {key} (commit {manifest.get('trellis2_commit', '?')})")
    return manifest


def _clone(task: Task, url: str, dest: str, ref: str | None, recursive: bool) -> None:
    shutil.rmtree(dest, ignore_errors=True)
    is_sha = bool(ref and re.fullmatch(r"[0-9a-f]{7,40}", ref))
    cmd = ["git", "clone"]
    if not is_sha:
        cmd += ["--depth", "1"]
        if ref:
            cmd += ["--branch", ref]
        if recursive:
            cmd += ["--recursive", "--shallow-submodules"]
    elif recursive:
        cmd += ["--recursive"]
    task.run([*cmd, url, dest], timeout=900)
    if is_sha:
        task.run(["git", "-C", dest, "checkout", ref or "HEAD"], timeout=300)
        if recursive:
            task.run(["git", "-C", dest, "submodule", "update", "--init", "--recursive"], timeout=900)


_SEARCH_PATH_VARS = ("CPATH", "LIBRARY_PATH", "LD_LIBRARY_PATH")


def _build_env(
    env: dict[str, Any],
    python: str,
    cuda_home: str | None = None,
    base: dict[str, str] | None = None,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """Environment for building extensions against the pinned venv (and CUDA 12.8 toolkit)."""
    build = {k: v for k, v in (os.environ if base is None else base).items() if k not in SECRET_ENV}
    try:
        mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except (ValueError, OSError):
        mem_gb = 16.0
    jobs = max(1, min(os.cpu_count() or 2, int(mem_gb // 5)))
    build.update({"TORCH_CUDA_ARCH_LIST": env["arch"], "MAX_JOBS": str(jobs)})
    path = [os.path.dirname(python)]  # venv bin: ninja for torch.utils.cpp_extension
    if cuda_home:
        build["CUDA_HOME"] = cuda_home
        path.insert(0, os.path.join(cuda_home, "bin"))
    build["PATH"] = os.pathsep.join([*path, build.get("PATH", "")])
    for key, value in (extra or {}).items():
        if key in _SEARCH_PATH_VARS and build.get(key):
            build[key] = os.pathsep.join([value, build[key]])  # prepend, never drop existing entries
        else:
            build[key] = value
    return build


def _apply_extension_patches(task: Any, repo: str, src_dir: str, env: dict[str, Any] | None = None) -> dict[str, str]:
    """Apply EXTENSION_PATCHES for ``repo`` inside ``src_dir``; log and return each outcome."""
    outcomes: dict[str, str] = {}
    patches = [p for p in EXTENSION_PATCHES if p["repo"] == repo]
    if not patches:
        task.log(f"{repo}: no compatibility patches defined; building upstream sources unchanged")
        return outcomes
    for patch in patches:
        condition = patch.get("when")
        if condition and not PATCH_CONDITIONS[condition](env or {}):
            outcomes[patch["id"]] = "not needed"
            task.log(f"{repo}: patch {patch['id']} not needed on this runtime ({condition} is false)")
            continue
        path = os.path.join(src_dir, patch["path"])
        try:
            with open(path, encoding="utf-8") as fh:
                original = fh.read()
        except OSError:
            outcomes[patch["id"]] = "not applicable"
            task.log(f"{repo}: patch {patch['id']} not applicable ({patch['path']} not found)")
            continue
        updated, status = apply_source_patch(original, patch)
        if status == "applied":
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(updated)
        outcomes[patch["id"]] = status
        task.log(f"{repo}: patch {patch['id']} {status} ({patch['path']})")
    return outcomes


def _wheel_command(python: str) -> list[str]:
    # -v: without it pip swallows the compiler output ("No available output").
    return [
        python, "-m", "pip", "wheel", "-v", "--no-build-isolation", "--no-deps",
        "--disable-pip-version-check", "-w", WHEELS_DIR,
    ]


def _build_extensions(
    task: Task, cfg: dict[str, Any], env: dict[str, Any], python: str, cuda_home: str | None, toolkit_env: dict[str, str] | None = None
) -> str:
    """Build all CUDA extensions as wheels into WHEELS_DIR; returns the attention backend."""
    build_env = _build_env(env, python, cuda_home, extra=toolkit_env)
    shutil.rmtree(WHEELS_DIR, ignore_errors=True)
    os.makedirs(WHEELS_DIR, exist_ok=True)
    wheel = _wheel_command(python)
    for name, url, ref, recursive in EXTENSION_SOURCES:
        src = os.path.join(EXT_SRC_DIR, name)
        _clone(task, url, src, ref, recursive)
        _apply_extension_patches(task, name, src, env)
        task.log(f"building {name} ...")
        task.run([*wheel, src], timeout=3600, env=build_env, label=f"{name} build")
    ovoxel = os.path.join(_repo_dir(), "o-voxel")
    _apply_extension_patches(task, "o-voxel", ovoxel, env)
    task.log("building o-voxel ...")
    task.run([*wheel, ovoxel], timeout=3600, env=build_env, label="o-voxel build")
    return _prepare_attention(task, build_env, env, python)


# A tiny varlen attention on the GPU: importing is not enough (xformers 0.0.36 imports fine
# but has no kernels without mslk). The xformers check uses BlockDiagonalMask like TRELLIS.2.
ATTN_OP_CHECK = {
    "flash_attn": (
        "import torch\n"
        "from flash_attn import flash_attn_varlen_func\n"
        "q = torch.randn(16, 4, 64, device='cuda', dtype=torch.float16)\n"
        "cu = torch.tensor([0, 8, 16], dtype=torch.int32, device='cuda')\n"
        "out = flash_attn_varlen_func(q, q, q, cu, cu, 8, 8)\n"
        "torch.cuda.synchronize()\n"
        "assert out.shape == q.shape\n"
    ),
    "xformers": (
        "import torch\n"
        "import xformers.ops as xops\n"
        "from xformers.ops import fmha\n"
        "q = torch.randn(1, 16, 4, 64, device='cuda', dtype=torch.float16)\n"
        "bias = fmha.BlockDiagonalMask.from_seqlens([8, 8])\n"
        "out = xops.memory_efficient_attention(q, q, q, attn_bias=bias)\n"
        "torch.cuda.synchronize()\n"
        "assert out.shape == q.shape\n"
    ),
}
FLASH_ATTN_PREBUILT_TIMEOUT_S = 600


def choose_attention_backend(flash_attn_ok: bool, xformers_ok: bool) -> str | None:
    """Prefer flash-attn when a prebuilt wheel loaded, else xformers, else nothing."""
    if flash_attn_ok:
        return "flash_attn"
    if xformers_ok:
        return "xformers"
    return None


def _attention_works(task: Any, backend: str, python: str) -> bool:
    """Run a small attention computation on the GPU with ``backend`` in the pinned venv."""
    try:
        task.run([python, "-c", ATTN_OP_CHECK[backend]], timeout=600, label=f"{backend} attention op check")
        return True
    except TaskFailed as exc:
        task.log(f"{backend} is not usable: {exc.message}")
        return False


def _new_wheels(prefix: str) -> list[str]:
    return sorted(glob.glob(os.path.join(WHEELS_DIR, f"{prefix}-*.whl")))


def _prepare_attention(task: Any, build_env: dict[str, str], env: dict[str, Any], python: str) -> str:
    """Pick the attention backend WITHOUT ever compiling one from source."""
    wheel = _wheel_command(python)
    flash_ok = xformers_ok = False
    try:
        task.log("trying a prebuilt flash-attn wheel (source builds disabled) ...")
        task.run(
            [*wheel, f"flash-attn=={PINNED_STACK['flash_attn']}"],
            timeout=FLASH_ATTN_PREBUILT_TIMEOUT_S,
            env={**build_env, "FLASH_ATTENTION_SKIP_CUDA_BUILD": "TRUE"},
            label="flash-attn (prebuilt only)",
        )
        wheels = _new_wheels("flash_attn")
        if wheels:
            _pip(task, python, ["--no-deps", "--force-reinstall", *wheels])
            flash_ok = _attention_works(task, "flash_attn", python)
    except TaskFailed as exc:
        task.log(f"prebuilt flash-attn unavailable: {exc.message}")

    if not flash_ok:
        # Without a prebuilt wheel pip produced a CUDA-less stub: never install or cache it.
        for path in _new_wheels("flash_attn"):
            os.remove(path)
        try:
            task.run([python, "-m", "pip", "uninstall", "-y", "flash-attn"], timeout=300, label="flash-attn uninstall")
        except TaskFailed:
            pass
        try:
            task.log("using xformers (no compilation needed) ...")
            task.run([*wheel, f"xformers=={PINNED_STACK['xformers']}"], timeout=900, env=build_env, label="xformers wheel")
            wheels = _new_wheels("xformers")
            if wheels:
                _pip(task, python, ["--no-deps", "--force-reinstall", *wheels])
                xformers_ok = _attention_works(task, "xformers", python)
        except TaskFailed as exc:
            task.log(f"xformers unavailable: {exc.message}")

    backend = choose_attention_backend(flash_ok, xformers_ok)
    if backend is None:
        raise TaskFailed(
            "attention_unavailable",
            f"No usable attention backend for torch {env.get('torch')} / CUDA {env.get('cuda')} / Python "
            f"{env.get('python')}: neither a prebuilt flash-attn wheel nor xformers passed a GPU attention test.",
            "This Colab runtime is not supported by the automatic setup yet. Report it with the saved remote log.",
        )
    task.log(f"attention backend: {backend}")
    return backend


def _install_wheels(task: Any, python: str) -> None:
    wheels = sorted(glob.glob(os.path.join(WHEELS_DIR, "*.whl")))
    if not wheels:
        raise TaskFailed("no_wheels", "No extension wheels were produced.", "See the build log tail.")
    _pip(task, python, ["--no-deps", "--force-reinstall", *wheels])


def _verify_runtime(task: Any, attn: str, python: str) -> None:
    """Extensions import in the venv and the chosen attention really computes on the GPU."""
    modules = ["cumesh", "flex_gemm", "o_voxel", "nvdiffrast.torch"]
    code = "import importlib, sys\nfor m in %r:\n    importlib.import_module(m)\nsys.stdout.write('imports ok\\n')" % (modules,)
    task.run([python, "-c", code], timeout=600, label="extension imports")
    if attn not in ATTN_OP_CHECK or not _attention_works(task, attn, python):
        raise TaskFailed(
            "attention_unavailable",
            f"The cached attention backend '{attn}' failed its GPU test in the pinned runtime.",
            "Start a new session; if it repeats, delete the cache entry so the extensions are rebuilt.",
        )


def _upload_cache(task: Task, cfg: dict[str, Any], key: str, manifest: dict[str, Any]) -> None:
    staging = os.path.join(BASE, "cache_upload")
    shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging)
    with tarfile.open(os.path.join(staging, EXT_ARCHIVE), "w:gz") as tar:
        tar.add(WHEELS_DIR, arcname="wheels")
    with tarfile.open(os.path.join(staging, REPO_ARCHIVE), "w:gz") as tar:
        tar.add(_repo_dir(), arcname="TRELLIS.2", filter=lambda ti: None if "/.git" in ti.name or ti.name.endswith(".git") else ti)
    _atomic_write_json(os.path.join(staging, MANIFEST), manifest, mode=0o644)
    api = _hf_api(os.environ.get("HF_TOKEN"))
    api.create_repo(cfg["cache_repo"], repo_type=cfg.get("cache_repo_type", "model"), private=True, exist_ok=True)
    api.upload_folder(
        repo_id=cfg["cache_repo"],
        repo_type=cfg.get("cache_repo_type", "model"),
        folder_path=staging,
        path_in_repo=key,
        commit_message=f"trellis2-colab-mcp prebuilt extensions for {key}",
    )
    shutil.rmtree(staging, ignore_errors=True)
    task.log(f"uploaded prebuilt extension cache to {cfg['cache_repo']}:{key}")


# CUDA 12.8 toolkit for building extensions against torch 2.8 (validated in task 1.1 on Colab):
# micromamba/conda-forge first (~1 min, self-contained), NVIDIA apt repository as a fallback.
MICROMAMBA_URL = "https://micro.mamba.pm/api/micromamba/linux-64/latest"
MAMBA_CUDA_PACKAGES = [
    "cuda-version=12.8", "cuda-nvcc", "cuda-cudart-dev", "cuda-cccl", "libcublas-dev", "libcusparse-dev",
    "libcusolver-dev", "libcurand-dev", "cuda-nvrtc-dev", "cuda-nvtx-dev", "cuda-profiler-api",
    "cuda-driver-dev",  # libcuda.so link stub (nvdiffrec links -lcuda)
]
APT_CUDA_PACKAGES = [
    "cuda-nvcc-12-8", "cuda-cudart-dev-12-8", "cuda-cccl-12-8", "libcublas-dev-12-8", "libcusparse-dev-12-8",
    "libcusolver-dev-12-8", "libcurand-dev-12-8", "cuda-nvrtc-dev-12-8", "cuda-nvtx-12-8", "cuda-profiler-api-12-8",
    "cuda-driver-dev-12-8",  # libcuda.so link stub (nvdiffrec links -lcuda)
]


def ubuntu_repo_id(os_release: str) -> str | None:
    """``VERSION_ID="24.04"`` -> ``ubuntu2404`` (NVIDIA's apt repository naming)."""
    match = re.search(r'^VERSION_ID="?(\d+)\.(\d+)"?', os_release, re.MULTILINE)
    return f"ubuntu{match.group(1)}{match.group(2)}" if match and "ubuntu" in os_release.lower() else None


def nvcc_release(text: str) -> str | None:
    match = re.search(r"release (\d+\.\d+)", text)
    return match.group(1) if match else None


def micromamba_create_command(micromamba: str) -> list[str]:
    return [micromamba, "create", "-y", "-q", "-p", CUDA_PREFIX, "-c", "conda-forge", *MAMBA_CUDA_PACKAGES]


def toolkit_build_env(cuda_home: str) -> dict[str, str]:
    """Search paths to PREPEND for building: headers/libs and the libcuda.so link stubs.

    conda-forge keeps headers/libs under ``targets/x86_64-linux``; both layouts keep the
    driver stub in ``.../stubs``. Only existing directories are returned.
    """
    target = os.path.join(cuda_home, "targets", "x86_64-linux")
    include_dirs = [os.path.join(target, "include")]
    lib_dirs = [
        os.path.join(target, "lib"),
        os.path.join(target, "lib", "stubs"),
        os.path.join(cuda_home, "lib", "stubs"),
        os.path.join(cuda_home, "lib64", "stubs"),
    ]
    extra = {}
    includes = [d for d in include_dirs if os.path.isdir(d)]
    libs = [d for d in lib_dirs if os.path.isdir(d)]
    if includes:
        extra["CPATH"] = os.pathsep.join(includes)
    if libs:
        extra["LIBRARY_PATH"] = os.pathsep.join(libs)
    return extra


def _download(url: str, dest: str, timeout: float = 120) -> None:
    with urllib.request.urlopen(url, timeout=timeout) as resp, open(dest, "wb") as fh:  # noqa: S310 - fixed https URL
        shutil.copyfileobj(resp, fh)


def _fetch_micromamba() -> str:
    """Download the static micromamba binary into TOOLS_DIR (stdlib only, no shell pipes)."""
    os.makedirs(os.path.join(TOOLS_DIR, "bin"), exist_ok=True)
    target = os.path.join(TOOLS_DIR, "bin", "micromamba")
    archive = os.path.join(TOOLS_DIR, "micromamba.tar.bz2")
    _download(MICROMAMBA_URL, archive)
    with tarfile.open(archive, "r:bz2") as tar:
        member = tar.extractfile("bin/micromamba")
        if member is None:
            raise TaskFailed("cuda_toolkit_unavailable", "micromamba archive has no bin/micromamba.", "Retry later.")
        with open(target, "wb") as fh:
            shutil.copyfileobj(member, fh)
    os.chmod(target, 0o755)
    os.remove(archive)
    return target


def _check_nvcc(task: Any, cuda_home: str) -> None:
    out = task.run_and_read([os.path.join(cuda_home, "bin", "nvcc"), "--version"], timeout=120, label="nvcc version")
    if nvcc_release(out) != PINNED_STACK["cuda"]:
        raise TaskFailed("cuda_toolkit_mismatch", f"nvcc in {cuda_home} is not CUDA {PINNED_STACK['cuda']}.", "Retry; report it if it repeats.")


def _toolkit_via_micromamba(task: Any) -> tuple[str, dict[str, str]]:
    task.log("installing CUDA 12.8 toolkit with micromamba (conda-forge) ...")
    micromamba = _fetch_micromamba()
    env = {k: v for k, v in os.environ.items() if k not in SECRET_ENV}
    env["MAMBA_ROOT_PREFIX"] = MAMBA_ROOT
    task.run(micromamba_create_command(micromamba), timeout=1800, env=env, label="CUDA 12.8 (micromamba)")
    _check_nvcc(task, CUDA_PREFIX)
    return CUDA_PREFIX, toolkit_build_env(CUDA_PREFIX)


def _toolkit_via_apt(task: Any) -> tuple[str, dict[str, str]]:
    task.log("installing CUDA 12.8 toolkit from NVIDIA's apt repository ...")
    env = {k: v for k, v in os.environ.items() if k not in SECRET_ENV}
    env["DEBIAN_FRONTEND"] = "noninteractive"
    task.run(["apt-get", "update", "-qq"], timeout=600, env=env, label="apt-get update")
    policy = task.run_and_read(["apt-cache", "policy", "cuda-nvcc-12-8"], timeout=120, env=env, label="apt-cache policy")
    if "Candidate:" not in policy or "Candidate: (none)" in policy:
        with open("/etc/os-release") as fh:
            repo = ubuntu_repo_id(fh.read())
        if not repo:
            raise TaskFailed("cuda_toolkit_unavailable", "Unsupported OS for NVIDIA's apt repository.", "Report it.")
        keyring = os.path.join(TOOLS_DIR, "cuda-keyring.deb")
        os.makedirs(TOOLS_DIR, exist_ok=True)
        _download(f"https://developer.download.nvidia.com/compute/cuda/repos/{repo}/x86_64/cuda-keyring_1.1-1_all.deb", keyring)
        task.run(["dpkg", "-i", keyring], timeout=300, env=env, label="cuda-keyring")
        task.run(["apt-get", "update", "-qq"], timeout=600, env=env, label="apt-get update")
    task.run(["apt-get", "install", "-y", "-qq", "--no-install-recommends", *APT_CUDA_PACKAGES], timeout=1800, env=env, label="CUDA 12.8 (apt)")
    _check_nvcc(task, APT_CUDA_HOME)
    return APT_CUDA_HOME, toolkit_build_env(APT_CUDA_HOME)


def _ensure_cuda_toolkit(task: Any) -> tuple[str, dict[str, str]]:
    """Provide a CUDA 12.8 toolkit for building extensions (only called on a cache miss)."""
    failures = []
    for provider in (_toolkit_via_micromamba, _toolkit_via_apt):
        try:
            cuda_home, extra = provider(task)
            task.log(f"CUDA toolkit ready at {cuda_home}")
            return cuda_home, extra
        except TaskFailed as exc:
            failures.append(exc.message)
        except Exception as exc:  # network / archive problems: try the next provider
            failures.append(scrub(f"{type(exc).__name__}: {exc}")[:300])
        task.log(f"toolkit provider {provider.__name__} failed: {failures[-1]}")
    raise TaskFailed(
        "cuda_toolkit_unavailable",
        "Could not install a CUDA 12.8 toolkit (micromamba and apt both failed): " + " | ".join(failures)[:700],
        "Retry later; or configure TRELLIS2_CACHE_REPO so prebuilt extensions are used (no toolkit needed).",
    )


def _repo_dir() -> str:
    return os.path.join(SRC_DIR, "TRELLIS.2")


# ---------------------------------------------------------------------------------------
# Inference process ("serve" mode, runs in the pinned venv). Only ``_serve*`` / ``serve*``
# functions may import torch, numpy, PIL, trellis2 or o_voxel.
# ---------------------------------------------------------------------------------------


def _write_status(path: str, **fields: Any) -> None:
    _atomic_write_json(path, {**fields, "pid": os.getpid(), "updated_at": time.time()})


class _JobLog:
    """Appends scrubbed, timestamped lines to a job's task log (shared with the kernel)."""

    def __init__(self, path: str | None) -> None:
        self.path = path

    def __call__(self, msg: str) -> None:
        if not self.path:
            return
        with open(self.path, "a") as fh:
            for line in scrub(str(msg)).splitlines() or [""]:
                fh.write(f"{time.strftime('%H:%M:%S')} {line}\n")


def claim_next_job(jobs_dir: str) -> str | None:
    """Atomically claim the oldest ``<id>.queued`` job (rename to ``.claimed``)."""
    try:
        names = [n for n in os.listdir(jobs_dir) if n.endswith(".queued")]
    except OSError:
        return None
    names.sort(key=lambda n: (os.path.getmtime(os.path.join(jobs_dir, n)), n))
    for name in names:
        job_id = name[: -len(".queued")]
        try:
            os.rename(os.path.join(jobs_dir, name), os.path.join(jobs_dir, f"{job_id}.claimed"))
            return job_id
        except OSError:
            continue
    return None


def handle_job(job_id: str, runner: Any, jobs_dir: str) -> dict[str, Any]:
    """Run one claimed job and publish its outcome in ``<id>_status.json``."""
    status_path = os.path.join(jobs_dir, f"{job_id}_status.json")
    req = _read_json(os.path.join(jobs_dir, f"{job_id}_job.json")) or {}
    log = _JobLog(req.get("log_path"))

    def set_phase(phase: str) -> None:
        _write_status(status_path, state="running", phase=phase)
        log(f"== phase: {phase}")

    set_phase("inferring")
    try:
        result = runner(req, log, set_phase)
        final = {"state": "succeeded", "phase": "done", "result": result}
    except TaskFailed as exc:
        final = {"state": "failed", "phase": "failed", "error": {"code": exc.code, "message": scrub(exc.message), "next_action": exc.next_action}}
        log(f"FAILED: {exc.code}: {exc.message}")
    except Exception as exc:  # report everything to the kernel
        log(traceback.format_exc())
        final = {
            "state": "failed",
            "phase": "failed",
            "error": {
                "code": "remote_error",
                "message": scrub(f"{type(exc).__name__}: {exc}")[:800],
                "next_action": "See the log tail; retry, or stop the session and start a new one.",
            },
        }
    _write_status(status_path, **final)
    return final


def serve_loop(runner: Any, jobs_dir: str, stop: Any = None, idle_sleep: float = 0.5) -> None:
    while not (stop and stop()):
        job_id = claim_next_job(jobs_dir)
        if job_id is None:
            time.sleep(idle_sleep)
            continue
        handle_job(job_id, runner, jobs_dir)


def _serve_download_weights(cfg: dict[str, Any], say: Any) -> None:
    from huggingface_hub import hf_hub_download, snapshot_download

    try:
        snapshot_download(cfg["dinov3_id"])
    except Exception as exc:
        name = type(exc).__name__
        if "Gated" in name or "401" in str(exc) or "403" in str(exc):
            raise TaskFailed(
                "dinov3_access_denied",
                f"Access to the gated model {cfg['dinov3_id']} was refused ({name}).",
                f"Open https://huggingface.co/{cfg['dinov3_id']} while logged in, accept Meta's license, wait for approval, then start a new session.",
            ) from exc
        raise
    model_id = cfg["model_id"]
    pipeline_json = hf_hub_download(model_id, "pipeline.json")
    spec = _read_json(pipeline_json) or {}
    models = (spec.get("args") or {}).get("models") or {}
    for value in models.values():
        parts = str(value).split("/")
        if len(parts) >= 3 and parts[0] != "ckpts":  # checkpoint hosted in another repo
            repo = "/".join(parts[:2])
            sub = "/".join(parts[2:])
            snapshot_download(repo, allow_patterns=[f"{sub}*"])
    snapshot_download(model_id, ignore_patterns=["*_enc_*"])
    say("weights downloaded")


class _DisabledRembg:
    """Stand-in for TRELLIS.2's BiRefNet wrapper so briaai/RMBG-2.0 is never downloaded."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def to(self, *args: Any, **kwargs: Any) -> "_DisabledRembg":
        return self

    def cpu(self) -> "_DisabledRembg":
        return self

    def cuda(self) -> "_DisabledRembg":
        return self

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Background removal is disabled on the VM; send an RGBA image prepared locally.")


def _serve_load_pipeline(cfg: dict[str, Any], attn: str, say: Any) -> Any:
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["ATTN_BACKEND"] = attn
    os.environ["SPARSE_ATTN_BACKEND"] = attn
    if _repo_dir() not in sys.path:
        sys.path.insert(0, _repo_dir())
    import trellis2.pipelines.rembg as rembg_module  # type: ignore[import-not-found]

    rembg_module.BiRefNet = _DisabledRembg  # pipeline.json names RMBG-2.0 (CC BY-NC): never load it
    from trellis2.pipelines import Trellis2ImageTo3DPipeline  # type: ignore[import-not-found]

    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(cfg["model_id"])
    pipeline.cuda()
    import o_voxel  # noqa: F401  # type: ignore[import-not-found]  - fail early if broken

    say("pipeline loaded")
    return pipeline


def _serve_generate(pipeline: Any, req: dict[str, Any], log: Any, set_phase: Any) -> dict[str, Any]:
    import numpy as np
    import o_voxel  # type: ignore[import-not-found]
    import torch
    from PIL import Image

    mesh = glb = None
    try:
        image = Image.open(req["input_path"])
        image.load()
        image = image.convert("RGBA")
        alpha = np.asarray(image)[:, :, 3]
        if bool((alpha == 255).all()):
            raise TaskFailed("not_transparent", "The uploaded image has no transparent background.", "Run trellis2_prepare_image with force=true and retry.")
        if not bool((alpha > 204).any()):
            raise TaskFailed("no_foreground", "The uploaded image has no opaque foreground.", "Use an image with a visible subject.")
        seed = int(req["seed"])
        mesh = pipeline.run(image, seed=seed)[0]
        set_phase("exporting_glb")
        mesh.simplify(16777216)  # nvdiffrast limit
        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices,
            faces=mesh.faces,
            attr_volume=mesh.attrs,
            coords=mesh.coords,
            attr_layout=mesh.layout,
            voxel_size=mesh.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=int(req["target_faces"]),
            texture_size=int(req["texture_size"]),
            remesh=True,
            remesh_band=1,
            remesh_project=0,
            verbose=False,
        )
        out_path = req["output_path"]
        glb.export(out_path, extension_webp=True)
        log(f"exported {out_path}")
        return {
            "remote_path": out_path,
            "file_size_bytes": os.path.getsize(out_path),
            "vertices": int(len(glb.vertices)),
            "triangles": int(len(glb.faces)),
            "seed": seed,
        }
    finally:
        del mesh, glb
        torch.cuda.empty_cache()


def serve_main(argv: list[str]) -> int:
    """Entry point of the inference process (``python worker.py serve``) in the pinned venv."""
    parser = argparse.ArgumentParser(prog="trellis2-serve")
    parser.add_argument("--config", required=True)
    parser.add_argument("--attn", required=True)
    args = parser.parse_args(argv)
    os.makedirs(INFER_DIR, exist_ok=True)

    def say(msg: str) -> None:  # stdout is redirected to INFER_LOG by the kernel
        sys.stdout.write(f"{time.strftime('%H:%M:%S')} {scrub(str(msg))}\n")
        sys.stdout.flush()

    _write_status(INFER_STATUS, state="starting")
    try:
        cfg = _read_json(args.config) or {}
        _write_status(INFER_STATUS, state="downloading_weights")
        _serve_download_weights(cfg, say)
        _write_status(INFER_STATUS, state="loading_model")
        pipeline = _serve_load_pipeline(cfg, args.attn, say)
    except TaskFailed as exc:
        say(f"FAILED: {exc.code}: {exc.message}")
        _write_status(INFER_STATUS, state="failed", error={"code": exc.code, "message": scrub(exc.message), "next_action": exc.next_action})
        return 1
    except Exception as exc:
        say(traceback.format_exc())
        _write_status(
            INFER_STATUS,
            state="failed",
            error={
                "code": "inference_load_failed",
                "message": scrub(f"{type(exc).__name__}: {exc}")[:800],
                "next_action": "See the remote log; stop the session and start a new one.",
            },
        )
        return 1
    _write_status(INFER_STATUS, state="ready")
    say("ready")
    serve_loop(lambda req, log, set_phase: _serve_generate(pipeline, req, log, set_phase), JOBS_DIR)
    return 0


# ---------------------------------------------------------------------------------------
# Kernel side: supervise the inference process
# ---------------------------------------------------------------------------------------

INFER_LOAD_TIMEOUT_S = 60 * 60
_MIRRORED_LOAD_STATES = ("downloading_weights", "loading_model")


def _tail(path: str, limit: int = 200_000) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - limit))
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return ""


def _died(proc: Any, infer_log: str) -> TaskFailed:
    rc = proc.poll()
    return TaskFailed(
        "inference_process_died",
        failure_message("inference process", f"exit {rc}", _tail(infer_log)),
        "Stop the session and start a new one; the saved remote log has the full output.",
    )


def wait_for_inference(
    task: Any,
    proc: Any,
    *,
    timeout: float = INFER_LOAD_TIMEOUT_S,
    interval: float = 1.0,
    status_path: str | None = None,
    infer_log: str | None = None,
) -> dict[str, Any]:
    """Mirror the inference process' load into ``task`` until it is ready (or fails / dies)."""
    status_path = status_path or INFER_STATUS
    infer_log = infer_log or INFER_LOG
    deadline = time.monotonic() + timeout
    last_state = None
    while True:
        st = _read_json(status_path) or {}
        state = st.get("state")
        if state != last_state:
            last_state = state
            if state in _MIRRORED_LOAD_STATES:
                task.set_phase(state)
        if state == "ready":
            return st
        if state == "failed":
            err = st.get("error") or {}
            raise TaskFailed(
                str(err.get("code") or "inference_load_failed"),
                str(err.get("message") or "The inference process failed to start."),
                str(err.get("next_action") or "See the remote log; start a new session."),
            )
        if proc.poll() is not None:
            raise _died(proc, infer_log)
        if time.monotonic() > deadline:
            raise TaskFailed("inference_timeout", f"The model did not load within {int(timeout // 60)} minutes.", "Stop the session and retry.")
        time.sleep(interval)


def run_inference_job(
    task: Any,
    proc: Any,
    req: dict[str, Any],
    *,
    timeout: float,
    interval: float = 1.0,
    jobs_dir: str | None = None,
    infer_log: str | None = None,
) -> dict[str, Any]:
    """Hand one job to the inference process via files and mirror its progress."""
    jobs_dir = jobs_dir or JOBS_DIR
    infer_log = infer_log or INFER_LOG
    job_id = task.id
    status_path = os.path.join(jobs_dir, f"{job_id}_status.json")
    _atomic_write_json(os.path.join(jobs_dir, f"{job_id}_job.json"), {**req, "log_path": task.log_path})
    with open(os.path.join(jobs_dir, f"{job_id}.queued"), "w"):
        pass  # the marker is created last: the job file is complete when the daemon sees it
    task.set_phase("queued_for_inference")
    deadline = time.monotonic() + timeout
    last_phase = None
    while True:
        st = _read_json(status_path) or {}
        phase = st.get("phase")
        if st.get("state") == "running" and phase and phase != last_phase:
            last_phase = phase
            task.phase = phase  # the daemon already logged the phase line
        if st.get("state") == "succeeded":
            return st.get("result") or {}
        if st.get("state") == "failed":
            err = st.get("error") or {}
            raise TaskFailed(
                str(err.get("code") or "remote_error"),
                str(err.get("message") or "Generation failed."),
                str(err.get("next_action") or "See the log tail."),
            )
        if proc.poll() is not None:
            raise _died(proc, infer_log)
        if time.monotonic() > deadline:
            raise TaskFailed("job_timeout", f"Generation did not finish within {int(timeout // 60)} minutes.", "Stop the session and retry.")
        time.sleep(interval)


def _inference_ready() -> bool:
    proc = _STATE.get("inference_proc")
    if proc is None or proc.poll() is not None:
        return False
    return (_read_json(INFER_STATUS) or {}).get("state") == "ready"


def _start_inference_process(task: Task, cfg_path: str, attn: str, python: str) -> Any:
    os.makedirs(INFER_DIR, exist_ok=True)
    try:
        os.remove(INFER_STATUS)
    except OSError:
        pass
    env = dict(os.environ)  # keeps HF_TOKEN: the process downloads the gated DINOv3 weights
    env.update({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONUNBUFFERED": "1"})
    log_fh = open(INFER_LOG, "a")  # noqa: SIM115 - handed to the child process
    proc = subprocess.Popen(
        [python, os.path.abspath(__file__), "serve", "--config", cfg_path, "--attn", attn],
        stdin=subprocess.DEVNULL,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
        env=env,
        cwd=_repo_dir() if os.path.isdir(_repo_dir()) else BASE,
    )
    task.log(f"inference process pid {proc.pid}")
    return proc


def _run_setup(task: Task, cfg: dict[str, Any]) -> dict[str, Any]:
    global _IDLE_TIMEOUT_S
    _IDLE_TIMEOUT_S = float(cfg.get("idle_timeout_s") or _IDLE_TIMEOUT_S)
    write_heartbeat("busy", busy_seconds=float(cfg.get("setup_max_s", 6000)))
    task.set_phase("starting_watchdog")
    pid = start_watchdog(_IDLE_TIMEOUT_S)
    task.log(f"watchdog pid {pid}")
    for directory in (JOBS_DIR, LOGS_DIR, SRC_DIR, INFER_DIR):
        os.makedirs(directory, exist_ok=True)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    _load_token(task)

    task.set_phase("probing_gpu")
    gpu = _gpu_info(task)
    key = cache_key(gpu["sm"], cfg["trellis2_ref"])
    task.log(f"cache key {key}")

    manifest = None
    if cfg.get("cache_repo"):
        task.set_phase("restoring_cache")
        manifest = _restore_cache(task, cfg, key)

    task.set_phase("creating_environment")
    python = _create_venv(task)
    env = _probe_env(task, python, gpu)
    _STATE["env"] = env

    if manifest:
        attn = manifest.get("attn_backend", "flash_attn")
        if not os.path.isdir(_repo_dir()):
            _clone(task, cfg["trellis2_repo_url"], _repo_dir(), cfg["trellis2_ref"], True)
        _install_wheels(task, python)
    else:
        task.set_phase("installing_cuda_toolkit")
        cuda_home, toolkit_env = _ensure_cuda_toolkit(task)
        task.set_phase("building_extensions")
        _clone(task, cfg["trellis2_repo_url"], _repo_dir(), cfg["trellis2_ref"], True)
        attn = _build_extensions(task, cfg, env, python, cuda_home, toolkit_env)
        _install_wheels(task, python)

    task.set_phase("verifying_extensions")
    _verify_runtime(task, attn, python)
    _STATE["attn"] = attn

    if not manifest and cfg.get("cache_repo") and cfg.get("cache_auto_upload"):
        task.set_phase("uploading_cache")
        commit = subprocess.run(["git", "-C", _repo_dir(), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        wheels = [os.path.basename(p) for p in glob.glob(os.path.join(WHEELS_DIR, "*.whl"))]
        try:
            _upload_cache(task, cfg, key, build_manifest(key, env, attn, cfg["trellis2_ref"], commit, wheels))
        except Exception as exc:  # cache upload must never break the session
            task.log(f"cache upload skipped: {type(exc).__name__}: {scrub(str(exc))[:300]}")

    task.set_phase("starting_inference_process")
    proc = _start_inference_process(task, SETUP_UPLOAD, attn, python)
    _STATE["inference_proc"] = proc
    wait_for_inference(task, proc, timeout=float(cfg.get("load_max_s", INFER_LOAD_TIMEOUT_S)))
    write_heartbeat("idle")
    task.set_phase("ready")
    session_env = {k: env.get(k) for k in ("python", "torch", "cuda", "gpu_name", "vram_gb")}
    return {"env": session_env, "cache_key": key, "restored_from_cache": bool(manifest), "attn_backend": attn}


def _run_generate(task: Task, req: dict[str, Any]) -> dict[str, Any]:
    proc = _STATE.get("inference_proc")
    if not _inference_ready():
        raise TaskFailed("not_ready", "The inference process is not running on this VM.", "Start a new session.")
    with _GPU_LOCK:
        write_heartbeat("busy", busy_seconds=float(req.get("job_max_s", 2400)))
        try:
            return run_inference_job(task, proc, req, timeout=float(req.get("job_max_s", 2400)))
        finally:
            write_heartbeat("idle")


# ---------------------------------------------------------------------------------------
# Kernel entry point
# ---------------------------------------------------------------------------------------


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write("\n" + MARKER + json.dumps(payload, default=str) + "\n")
    sys.stdout.flush()


def _poll(args: dict[str, Any]) -> dict[str, Any]:
    task = _TASKS.get(str(args.get("task_id")))
    ready = _inference_ready()
    if task is None:
        return {"ok": True, "found": False, "ready": ready}
    offset = int(args.get("offset") or 0)
    lines: list[str] = []
    new_offset = offset
    try:
        with open(task.log_path, "rb") as fh:
            fh.seek(offset)
            chunk = fh.read(48_000)
        cut = chunk.rfind(b"\n") + 1
        new_offset = offset + cut
        lines = [scrub(x)[:300] for x in chunk[:cut].decode("utf-8", "replace").splitlines()][-150:]
    except OSError:
        pass
    return {
        "ok": True,
        "found": True,
        "ready": ready,
        "state": task.state,
        "phase": task.phase,
        "error": task.error,
        "result": task.result,
        "lines": lines,
        "offset": new_offset,
    }


def _shutdown() -> dict[str, Any]:
    try:
        _atomic_write_json(HEARTBEAT, {"state": "shutdown", "updated_at": time.time(), "pid": os.getpid()})
    except OSError:
        pass

    def later() -> None:
        time.sleep(2)  # let this exec call return before the VM disappears
        unassign_runtime()

    threading.Thread(target=later, daemon=True).start()
    return {"ok": True, "unassign_requested": True}


def entry(action: str, args_json: str = "{}") -> None:
    try:
        args = json.loads(args_json or "{}")
        if action == "ping":
            out = {"ok": True, "ready": _inference_ready(), "tasks": len(_TASKS)}
        elif action == "begin_setup":
            task_id = str(args["task_id"])
            if not _ID_RE.match(task_id):
                raise ValueError("bad task id")
            current = _STATE.get("setup_task")
            if current is not None and _TASKS[current].state in ("running", "succeeded"):
                out = {"ok": True, "task_id": current, "already": True}
            else:
                cfg = _read_json(SETUP_UPLOAD)
                if not cfg:
                    raise ValueError("setup config was not uploaded")
                _STATE["config"] = cfg
                _STATE["setup_task"] = task_id
                _spawn(Task(task_id, "setup"), _run_setup, cfg)
                out = {"ok": True, "task_id": task_id, "already": False}
        elif action == "begin_generate":
            job_id = str(args["job_id"])
            if not _ID_RE.match(job_id):
                raise ValueError("bad job id")
            req = _read_json(os.path.join(JOBS_DIR, f"{job_id}_request.json"))
            if not req:
                raise ValueError("job request was not uploaded")
            req["input_path"] = os.path.join(JOBS_DIR, f"{job_id}_input.png")
            req["output_path"] = os.path.join(JOBS_DIR, f"{job_id}.glb")
            cfg = _STATE.get("config") or {}
            req.setdefault("job_max_s", cfg.get("job_max_s", 2400))
            if job_id not in _TASKS:
                _spawn(Task(job_id, "generate"), _run_generate, req)
            out = {"ok": True, "task_id": job_id}
        elif action == "poll":
            out = _poll(args)
        elif action == "shutdown":
            out = _shutdown()
        else:
            out = {"ok": False, "error": f"unknown action {action!r}"}
    except Exception as exc:
        out = {"ok": False, "error": scrub(f"{type(exc).__name__}: {exc}")[:500]}
    _emit(out)


def new_id() -> str:
    return uuid.uuid4().hex[:12]


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "watchdog":
        sys.exit(watchdog_main(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        sys.exit(serve_main(sys.argv[2:]))
    sys.stderr.write("usage: trellis2_mcp_worker.py watchdog|serve [options]\n")
    sys.exit(2)
