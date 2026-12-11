"""Shared fixtures: isolated settings, a fake Colab backend and synthetic images."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from trellis2_colab_mcp.colab_backend import RemotePoll
from trellis2_colab_mcp.colab_cli import ColabSession, CuUsage
from trellis2_colab_mcp.config import load_settings
from trellis2_colab_mcp.errors import SessionLostError, Trellis2Error
from trellis2_colab_mcp.service import Trellis2Service

# Looks like a real token so that pattern-based masking is exercised too.
FAKE_TOKEN = "hf_" + "Zq9" * 12


def make_image(path: Path, *, transparent: bool, size: int = 64, mode: str | None = None) -> Path:
    """A red disc on white (opaque) or on a transparent background."""
    if transparent:
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        ImageDraw.Draw(img).ellipse((size // 4, size // 4, 3 * size // 4, 3 * size // 4), fill=(200, 30, 30, 255))
    else:
        img = Image.new("RGB", (size, size), (255, 255, 255))
        ImageDraw.Draw(img).ellipse((size // 4, size // 4, 3 * size // 4, 3 * size // 4), fill=(200, 30, 30))
    if mode:
        img = img.convert(mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


class FakePredictor:
    """Stand-in for BiRefNet: a centred disc mask (or an empty one)."""

    def __init__(self, empty: bool = False) -> None:
        self.calls = 0
        self.empty = empty

    def __call__(self, rgb: Any) -> Any:
        self.calls += 1
        w, h = rgb.size
        mask = Image.new("L", (w, h), 0)
        if not self.empty:
            ImageDraw.Draw(mask).ellipse((w // 4, h // 4, 3 * w // 4, 3 * h // 4), fill=255)
        return mask


class FakeBackend:
    """In-memory Colab: no network, no compute units."""

    def __init__(self) -> None:
        self.active: dict[str, ColabSession] = {}
        self.foreign: list[ColabSession] = []
        self.calls: list[tuple[Any, ...]] = []
        self.tasks: dict[str, dict[str, Any]] = {}
        self.setup_polls_before_ready = 2
        self.setup_phase = "loading_model"  # phase reported while setup is running
        self.fail_allocate = False
        self.fail_setup = False
        self.fail_fetch_log = False
        self.lose_on_generate = False
        self.block_setup = threading.Event()  # set() = do not block
        self.block_setup.set()
        self.token_seen: str | None = None
        self.uploaded: list[Path] = []
        self._lock = threading.Lock()

    def allocate(self, name: str, gpu: str, joblog: Any) -> None:
        self.calls.append(("allocate", name, gpu))
        if self.fail_allocate:
            raise Trellis2Error("gpu_unavailable", "no L4 for you", "try later")
        self.active[name] = ColabSession(name=name, endpoint=f"ep-{name}", hardware=gpu)

    def bootstrap(self, name: str, cfg: dict[str, Any], token: str, task_id: str, joblog: Any) -> None:
        self.calls.append(("bootstrap", name, task_id))
        self.token_seen = token
        self.last_cfg = cfg
        self.tasks[task_id] = {"kind": "setup", "polls": 0}

    def poll(self, name: str, task_id: str, offset: int, joblog: Any) -> RemotePoll:
        if name not in self.active:
            raise SessionLostError(name, "gone")
        task = self.tasks[task_id]
        task["polls"] += 1
        if task["kind"] == "setup":
            self.block_setup.wait(10)
            if self.fail_setup:
                return RemotePoll(
                    found=True,
                    state="failed",
                    phase="building_extensions",
                    error={"code": "command_failed", "message": "nvcc exploded", "next_action": "retry"},
                    lines=["building CuMesh", f"token {FAKE_TOKEN} must be masked"],
                    offset=offset + 10,
                )
            if task["polls"] < self.setup_polls_before_ready:
                return RemotePoll(found=True, state="running", phase=self.setup_phase, lines=["loading"], offset=offset + 5)
            return RemotePoll(
                found=True,
                ready=True,
                state="succeeded",
                phase="ready",
                result={
                    "cache_key": "v1/py312-torch2.8.0-cu126-sm89/main",
                    "restored_from_cache": True,
                    "attn_backend": "flash_attn",
                    "env": {"gpu_name": "NVIDIA L4", "vram_gb": 22.5, "torch": "2.8.0+cu128", "cuda": "12.8", "python": "3.12"},
                },
                offset=offset + 5,
            )
        if task["polls"] < 2:
            return RemotePoll(found=True, ready=True, state="running", phase="inferring", lines=["sampling"], offset=offset + 1)
        return RemotePoll(
            found=True,
            ready=True,
            state="succeeded",
            phase="exporting_glb",
            result={"vertices": 1234, "triangles": 2345, "seed": task["seed"], "file_size_bytes": 108},
            offset=offset + 1,
        )

    def submit_generate(self, name: str, job_id: str, image: Path, request: dict[str, Any], joblog: Any) -> None:
        self.calls.append(("submit_generate", name, job_id, dict(request)))
        assert image.is_file()
        self.uploaded.append(image)
        if self.lose_on_generate:
            self.active.pop(name, None)
        self.tasks[job_id] = {"kind": "generate", "polls": 0, "seed": request["seed"]}

    def fetch_output(self, name: str, job_id: str, local_path: Path, joblog: Any) -> None:
        self.calls.append(("fetch_output", name, job_id))
        local_path.write_bytes(b"glTF" + b"\x02\x00\x00\x00" + b"\x00" * 100)

    def fetch_task_log(self, name: str, task_id: str, local_path: Path, joblog: Any) -> bool:
        self.calls.append(("fetch_task_log", name, task_id))
        if self.fail_fetch_log:
            raise Trellis2Error("colab_timeout", "download timed out", "retry")
        local_path.write_text(
            "pip wheel -v output...\nsrc/clean_up.cu(250): error: expected a declaration\n"
            f"env dump {FAKE_TOKEN}\n"
        )
        return True

    def shutdown_vm(self, name: str, joblog: Any) -> bool:
        self.calls.append(("shutdown_vm", name))
        return name in self.active

    def release(self, ref: str, joblog: Any) -> bool:
        self.calls.append(("release", ref))
        with self._lock:
            for key, sess in list(self.active.items()):
                if ref in (sess.name, sess.endpoint):
                    del self.active[key]
            self.foreign = [s for s in self.foreign if ref not in (s.name, s.endpoint)]
        return True

    def list_sessions(self, *, lock_timeout: float | None = None) -> list[ColabSession]:
        return list(self.active.values()) + list(self.foreign)

    def usage(self, *, lock_timeout: float | None = None) -> CuUsage:
        return CuUsage(balance=42.5, rate_per_hour=1.7, active_assignments=len(self.list_sessions()))

    def count(self, op: str) -> int:
        return sum(1 for c in self.calls if c[0] == op)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    values = {
        "HF_TOKEN": FAKE_TOKEN,
        "TRELLIS2_LOCAL_CACHE_DIR": str(tmp_path / "cache"),
        "TRELLIS2_COLAB_CLI": str(tmp_path / "no-such-colab"),
    }
    for key in list(values):
        monkeypatch.setenv(key, values[key])
    for key in ("TRELLIS2_ALLOWED_DIR", "TRELLIS2_CACHE_REPO", "TRELLIS2_CACHE_AUTO_UPLOAD"):
        monkeypatch.delenv(key, raising=False)
    return values


@pytest.fixture
def settings(env: dict[str, str]):
    return load_settings(env)


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def predictor() -> FakePredictor:
    return FakePredictor()


@pytest.fixture
def make_service(settings, backend, predictor):
    created: list[Trellis2Service] = []

    def factory(settings_override: Any = None, **overrides: Any) -> Trellis2Service:
        kwargs: dict[str, Any] = {
            "backend": backend,
            "hf_preflight": lambda token: [],
            "mask_predictor": predictor,
            "sleep": lambda seconds: None,
            "start_reaper": False,
        }
        kwargs.update(overrides)
        svc = Trellis2Service(settings_override or settings, **kwargs)
        svc.poll_interval_setup = 0.01
        svc.poll_interval_generate = 0.01
        created.append(svc)
        return svc

    yield factory
    for svc in created:
        for worker in list(svc.workers.values()):
            worker.shutdown()


def wait_job(svc: Trellis2Service, job_id: str, timeout: float = 15.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = svc.status(None, job_id)
        if status["job_state"] in ("succeeded", "failed"):
            return status
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish: {svc.status(None, job_id)}")


def alpha_of(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"))[:, :, 3]
