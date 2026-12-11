"""Business logic behind the five MCP tools.

Cost-safety layers implemented here:
1. explicit teardown (in-VM unassign + ``colab stop`` + ``colab sessions`` verification), and
   automatic release of the VM whenever session initialisation fails (try/finally);
2. the VM-side watchdog is configured from here (see remote worker);
3. process-exit cleanup (atexit/signals, wired in server.py) + persisted state so a restarted
   server can see and stop leftovers, plus a local idle reaper while the server is alive.
"""

from __future__ import annotations

import os
import re
import secrets
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from trellis2_colab_mcp import config as C
from trellis2_colab_mcp.birefnet import (
    ENGINE,
    BiRefNetRemover,
    _open_image,
    analyze_alpha,
    default_prepared_path,
    prepare_image,
)
from trellis2_colab_mcp.colab_backend import Backend, ColabBackend
from trellis2_colab_mcp.colab_cli import ColabCli, ColabSession
from trellis2_colab_mcp.config import Settings
from trellis2_colab_mcp.errors import SessionLostError, Trellis2Error
from trellis2_colab_mcp.jobs import (
    BILLABLE_SESSION_STATES,
    JOB_FAILED,
    JOB_QUEUED,
    JOB_RUNNING,
    JOB_SUCCEEDED,
    LIVE_SESSION_STATES,
    S_FAILED,
    S_LOST,
    S_ORPHANED,
    S_READY,
    S_STARTING,
    S_STOPPED,
    S_STOPPING,
    Job,
    JobRecord,
    SessionRecord,
    SessionWorker,
)
from trellis2_colab_mcp.logs import JobLog, get_logger
from trellis2_colab_mcp.security import PathPolicy, mask, register_secret, secure_mkdir, secure_write_text
from trellis2_colab_mcp.state import StateStore

log = get_logger("service")

_SESSION_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_LABEL_RE = re.compile(r"[^A-Za-z0-9 ._-]+")
SESSIONS_CACHE_TTL = 20.0
USAGE_CACHE_TTL = 60.0
IDLE_REAPER_GRACE = 120.0
POLL_FAILURE_LIMIT = 6

HfPreflight = Callable[[str], list[str]]


def _now() -> float:
    return time.time()


def _brief_error(exc: BaseException) -> dict[str, Any]:
    if isinstance(exc, Trellis2Error):
        return {k: mask(v) if isinstance(v, str) else v for k, v in exc.to_dict().items()}
    return {
        "code": "internal_error",
        "message": mask(f"{type(exc).__name__}: {exc}")[:500],
        "next_action": "Check log_file for details; retry, or stop the session and start a new one.",
    }


def hf_preflight(token: str, *, auto_upload: bool = False) -> list[str]:
    """0-CU check before renting a GPU: token validity and DINOv3 gate approval."""
    warnings: list[str] = []
    try:
        from huggingface_hub import HfApi, auth_check
        from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

        api = HfApi(token=token)
        try:
            who = api.whoami()
        except HfHubHTTPError as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status in (401, 403):
                raise Trellis2Error(
                    "invalid_hf_token",
                    "Hugging Face rejected HF_TOKEN (invalid or revoked).",
                    "Create a new token at https://huggingface.co/settings/tokens, update HF_TOKEN and restart the server.",
                ) from None
            raise
        role = (((who or {}).get("auth") or {}).get("accessToken") or {}).get("role")
        if auto_upload and role == "read":
            warnings.append(
                "TRELLIS2_CACHE_AUTO_UPLOAD=true but HF_TOKEN is read-only: the cache upload will be skipped."
            )
        try:
            auth_check(C.DINOV3_MODEL_ID, token=token)
        except GatedRepoError:
            raise Trellis2Error(
                "dinov3_not_approved",
                f"Your Hugging Face account has not been granted access to the gated model {C.DINOV3_MODEL_ID}.",
                f"Open https://huggingface.co/{C.DINOV3_MODEL_ID}, accept Meta's DINOv3 license with the same "
                "account as HF_TOKEN, wait for the approval e-mail, then call trellis2_start_session again.",
            ) from None
        except RepositoryNotFoundError:
            raise Trellis2Error(
                "dinov3_not_visible",
                f"{C.DINOV3_MODEL_ID} is not visible with this token.",
                "Make sure HF_TOKEN belongs to the account that requested DINOv3 access.",
            ) from None
    except Trellis2Error:
        raise
    except Exception as exc:  # offline HF, API change...: do not block, but say so
        warnings.append(f"Could not verify Hugging Face access before allocating the VM ({type(exc).__name__}).")
    return warnings


class Trellis2Service:
    def __init__(
        self,
        settings: Settings,
        backend: Backend | None = None,
        *,
        hf_preflight: HfPreflight | None = None,
        mask_predictor: Callable[[Any], Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        start_reaper: bool = True,
    ) -> None:
        self.settings = settings
        register_secret(settings.hf_token)  # mask it even when it came from the HF login cache
        self.paths = PathPolicy(settings.allowed_dir)
        for directory in (settings.local_cache_dir, settings.logs_dir, settings.jobs_log_dir, settings.tmp_dir):
            secure_mkdir(directory)
        self.store = StateStore(settings.state_path)
        self._backend = backend
        self._hf_preflight = hf_preflight or self._default_hf_preflight
        self._mask_predictor = mask_predictor
        self._remover: BiRefNetRemover | None = None
        self._sleep = sleep
        self._lock = threading.RLock()
        self.sessions: dict[str, SessionRecord] = {}
        self.jobs: dict[str, Job] = {}
        self.workers: dict[str, SessionWorker] = {}
        self.stop_events: dict[str, threading.Event] = {}
        self._sessions_cache: tuple[float, list[ColabSession] | None] = (0.0, None)
        self._usage_cache: tuple[float, Any] = (0.0, None)
        self._shutdown_started = False
        self.poll_interval_setup = 10.0
        self.poll_interval_generate = 5.0
        self._pid = os.getpid()
        self._load_persisted()
        self._reaper_stop = threading.Event()
        if start_reaper:
            threading.Thread(target=self._idle_reaper, name="trellis2-idle-reaper", daemon=True).start()

    # ------------------------------------------------------------------------------
    # infrastructure
    # ------------------------------------------------------------------------------

    @property
    def backend(self) -> Backend:
        if self._backend is None:
            cli = ColabCli(self.settings.require_colab_cli(), self.settings.colab_auth)
            self._backend = ColabBackend(cli, self.settings.tmp_dir)
        return self._backend

    def _load_persisted(self) -> None:
        for sid, data in self.store.sessions().items():
            rec = SessionRecord.from_dict(data)
            if rec.state in BILLABLE_SESSION_STATES and rec.state != S_ORPHANED and rec.owner_pid != self._pid:
                rec.state = S_ORPHANED
                self.store.put_session(sid, rec.to_dict())
            self.sessions[sid] = rec
        for jid, data in self.store.jobs().items():
            if data.get("state") in (JOB_QUEUED, JOB_RUNNING) and data.get("owner_pid") != self._pid:
                data["state"] = JOB_FAILED
                data["phase"] = "interrupted"
                data["error"] = {
                    "code": "server_restarted",
                    "message": "The MCP server process ended while this job was active.",
                    "next_action": "Stop leftover sessions with trellis2_stop_session, then start again.",
                }
                data["finished_at"] = data.get("finished_at") or _now()
                self.store.put_job(jid, data)

    def _save_session(self, rec: SessionRecord) -> None:
        self.store.put_session(rec.id, rec.to_dict())

    def _save_job(self, job: Job) -> None:
        self.store.put_job(job.record.id, job.record.to_dict())

    def _is_managed(self, rec: SessionRecord) -> bool:
        return rec.owner_pid == self._pid

    def _new_job(self, kind: str, session_id: str, params: dict[str, Any]) -> Job:
        job_id = f"job-{secrets.token_hex(6)}"
        path = self.settings.jobs_log_dir / f"{job_id}.log"
        record = JobRecord(
            id=job_id, kind=kind, session_id=session_id, params=params, log_path=str(path), owner_pid=self._pid
        )
        job = Job(record=record, log=JobLog(path))
        self.jobs[job_id] = job
        self._save_job(job)
        return job

    def _session_log(self, rec: SessionRecord) -> JobLog:
        if rec.start_job_id and rec.start_job_id in self.jobs:
            return self.jobs[rec.start_job_id].log
        return JobLog(self.settings.jobs_log_dir / f"session-{rec.id}.log")

    def _predict(self, rgb: Any) -> Any:
        if self._mask_predictor is not None:
            return self._mask_predictor(rgb)
        if self._remover is None:
            self._remover = BiRefNetRemover(self.settings.models_dir, self.settings.birefnet_model)
        return self._remover.predict_mask(rgb)

    # ------------------------------------------------------------------------------
    # tool 1: prepare image (local, synchronous)
    # ------------------------------------------------------------------------------

    def prepare_image(self, input_path: str, output_path: str | None, force: bool) -> dict[str, Any]:
        src = self.paths.input_image(input_path, "input_path")
        if output_path:
            dst = self.paths.output_file(output_path, suffix=".png", what="output_path")
        else:
            dst = self.paths.check_allowed(default_prepared_path(src), "output_path")
        self.paths.ensure_parent(dst, "output_path")
        res = prepare_image(src, dst, force=force, predictor=self._predict, model_label=f"BiRefNet-{self.settings.birefnet_model}")
        return {
            "prepared_path": str(res.prepared_path),
            "was_already_transparent": res.was_already_transparent,
            "width": res.width,
            "height": res.height,
            "foreground_ratio": res.foreground_ratio,
            "engine": res.engine,
            "model": res.model,
            "elapsed_seconds": res.elapsed_seconds,
            "message": (
                "Input already had a transparent background; copied as RGBA PNG without inference."
                if res.engine == "passthrough"
                else "Background removed locally with BiRefNet (MIT) on onnxruntime."
            ),
        }

    # ------------------------------------------------------------------------------
    # tool 2: start session (async job)
    # ------------------------------------------------------------------------------

    def _default_hf_preflight(self, token: str) -> list[str]:
        return hf_preflight(token, auto_upload=self.settings.cache_auto_upload)

    def _live_session(self) -> SessionRecord | None:
        live = [s for s in self.sessions.values() if self._is_managed(s) and s.state in LIVE_SESSION_STATES]
        return max(live, key=lambda s: s.created_at) if live else None

    def _remote_sessions(self, *, max_age: float = SESSIONS_CACHE_TTL, lock_timeout: float | None = 8.0) -> tuple[list[ColabSession] | None, str | None]:
        stamp, cached = self._sessions_cache
        if cached is not None and _now() - stamp < max_age:
            return cached, None
        try:
            fresh = self.backend.list_sessions(lock_timeout=lock_timeout)
        except Trellis2Error as exc:
            return cached, exc.message
        self._sessions_cache = (_now(), fresh)
        return fresh, None

    def start_session(self, gpu_type: str, idle_timeout_minutes: int, session_name: str | None) -> dict[str, Any]:
        gpu = (gpu_type or "").strip().upper()
        if gpu not in C.GPU_VRAM_GB:
            raise Trellis2Error(
                "invalid_gpu_type",
                f"Unsupported gpu_type '{gpu_type}'.",
                f"Use one of: {', '.join(C.GPU_VRAM_GB)} (L4 is the default and recommended).",
            )
        if not (C.IDLE_TIMEOUT_MIN <= int(idle_timeout_minutes) <= C.IDLE_TIMEOUT_MAX):
            raise Trellis2Error(
                "invalid_idle_timeout",
                f"idle_timeout_minutes must be between {C.IDLE_TIMEOUT_MIN} and {C.IDLE_TIMEOUT_MAX}.",
                "Retry with a value in range (default 20).",
            )
        token = self.settings.require_hf_token()
        _ = self.backend  # fail fast if the colab CLI is missing

        with self._lock:
            existing = self._live_session()
        if existing:
            return self._already_running(existing, "A session is already starting/running; reuse it instead of renting a second VM.")

        warnings: list[str] = []
        orphans = [s for s in self.sessions.values() if s.state == S_ORPHANED]
        if orphans:
            remote, note = self._remote_sessions(max_age=0, lock_timeout=30)
            if remote is None:
                warnings.append(f"Could not check leftover sessions from a previous run: {note}")
            else:
                active = {r.name for r in remote}
                for orphan in orphans:
                    if orphan.id in active:
                        return self._already_running(
                            orphan,
                            "A session created by a previous server process is still running on Colab. "
                            "Stop it with trellis2_stop_session(session_id=...) before starting a new one.",
                        )
                    orphan.state = S_STOPPED
                    self._save_session(orphan)

        warnings.extend(self._hf_preflight(token))
        vram = C.GPU_VRAM_GB[gpu]
        if vram < C.MIN_RECOMMENDED_VRAM_GB:
            warnings.append(f"{gpu} has {vram} GB VRAM; TRELLIS.2 is validated on >= 24 GB and may run out of memory.")

        with self._lock:
            existing = self._live_session()
            if existing:
                return self._already_running(existing, "A session was started concurrently; reusing it.")
            session_id = f"trellis2-{secrets.token_hex(4)}"
            label = _LABEL_RE.sub("-", (session_name or "").strip())[:64].strip("-") or session_id
            rec = SessionRecord(
                id=session_id,
                label=label,
                gpu_type=gpu,
                idle_timeout_minutes=int(idle_timeout_minutes),
                owner_pid=self._pid,
            )
            self.sessions[session_id] = rec
            self.stop_events[session_id] = threading.Event()
            job = self._new_job("start_session", session_id, {"gpu_type": gpu, "idle_timeout_minutes": int(idle_timeout_minutes)})
            rec.start_job_id = job.record.id
            self._save_session(rec)
            worker = SessionWorker(session_id, self._handle_job)
            self.workers[session_id] = worker
            worker.submit(job)

        return {
            "session_id": session_id,
            "session_name": label,
            "job_id": job.record.id,
            "status": "starting",
            "session_state": S_STARTING,
            "gpu_type": gpu,
            "idle_timeout_minutes": int(idle_timeout_minutes),
            "warnings": warnings,
            "poll_hint": "Setup takes ~1-10 min with a warm cache (longer on the first source build). Poll "
            "trellis2_status(job_id=...) every 20-30 s. You may queue trellis2_generate calls right away.",
            "message": f"Allocating a Colab {gpu} VM and loading TRELLIS.2-4B in the background.",
        }

    def _already_running(self, rec: SessionRecord, message: str) -> dict[str, Any]:
        return {
            "session_id": rec.id,
            "session_name": rec.label,
            "job_id": rec.start_job_id,
            "status": "already_running",
            "session_state": rec.state,
            "gpu_type": rec.gpu_type,
            "idle_timeout_minutes": rec.idle_timeout_minutes,
            "warnings": [],
            "poll_hint": "Use trellis2_status(session_id=...) to see its state.",
            "message": message,
        }

    # ------------------------------------------------------------------------------
    # tool 3: generate (async job)
    # ------------------------------------------------------------------------------

    def generate(
        self,
        session_id: str,
        image_path: str,
        output_path: str,
        seed: int | None,
        texture_size: int,
        target_faces: int,
        overwrite: bool,
        keep_prepared_image: bool,
    ) -> dict[str, Any]:
        with self._lock:
            rec = self.sessions.get(session_id)
        if rec is None:
            raise Trellis2Error(
                "unknown_session",
                f"No session with id '{session_id}' is known to this server.",
                "Call trellis2_status() to list sessions, or trellis2_start_session to create one.",
            )
        if not self._is_managed(rec) or rec.state not in LIVE_SESSION_STATES:
            raise Trellis2Error(
                "session_not_usable",
                f"Session '{session_id}' is {rec.state} and cannot accept jobs.",
                "Start a new session with trellis2_start_session (stop leftovers with trellis2_stop_session).",
            )
        if not (C.TEXTURE_SIZE_MIN <= texture_size <= C.TEXTURE_SIZE_MAX):
            raise Trellis2Error("invalid_texture_size", "texture_size must be 512-4096.", "Retry with e.g. 1024, 2048 or 4096.")
        if not (C.TARGET_FACES_MIN <= target_faces <= C.TARGET_FACES_MAX):
            raise Trellis2Error("invalid_target_faces", "target_faces must be 5000-1000000.", "Retry with a value in range.")
        if seed is not None and not (0 <= seed <= C.SEED_MAX):
            raise Trellis2Error("invalid_seed", f"seed must be 0-{C.SEED_MAX}.", "Retry with a smaller non-negative seed.")

        image = self.paths.input_image(image_path, "image_path")
        out = self.paths.output_file(output_path, suffix=".glb", what="output_path")
        if out.exists() and not overwrite:
            raise Trellis2Error(
                "output_exists",
                f"output_path already exists: {out}",
                "Choose a new output_path, or pass overwrite=true to replace it deliberately.",
            )
        self.paths.ensure_parent(out, "output_path")

        info = analyze_alpha(_open_image(image))
        needs_prep = not info.is_transparent
        planned_prepared: str | None
        if not needs_prep:
            planned_prepared = str(image)
        elif keep_prepared_image:
            planned_prepared = str(self.paths.check_allowed(default_prepared_path(image), "prepared image"))
        else:
            planned_prepared = None

        effective_seed = seed if seed is not None else secrets.randbelow(C.SEED_MAX + 1)
        params = {
            "image_path": str(image),
            "output_path": str(out),
            "seed": effective_seed,
            "texture_size": int(texture_size),
            "target_faces": int(target_faces),
            "overwrite": bool(overwrite),
            "keep_prepared_image": bool(keep_prepared_image),
            "needs_prep": needs_prep,
            "prepared_image_path": planned_prepared,
        }
        with self._lock:
            for other in self.jobs.values():
                r = other.record
                if r.kind == "generate" and r.state in (JOB_QUEUED, JOB_RUNNING) and r.params.get("output_path") == str(out):
                    raise Trellis2Error(
                        "output_in_use",
                        f"Job {r.id} is already writing to {out}.",
                        "Wait for it (trellis2_status) or choose another output_path.",
                    )
            job = self._new_job("generate", rec.id, params)
            position = self.workers[rec.id].submit(job)

        running_now = position == 0 and rec.state == S_READY
        return {
            "job_id": job.record.id,
            "session_id": rec.id,
            "status": "running" if running_now else "queued",
            "queue_position": position,
            "prepared_image_path": planned_prepared,
            "will_remove_background": needs_prep,
            "effective_params": {"seed": effective_seed, "texture_size": int(texture_size), "target_faces": int(target_faces)},
            "output_path": str(out),
            "poll_hint": "Generation takes ~2-3 min once the session is ready. Poll trellis2_status(job_id=...) every 15-20 s.",
            "message": "Job accepted." + ("" if rec.state == S_READY else " It will start when the session finishes setting up."),
        }

    # ------------------------------------------------------------------------------
    # job execution (worker thread)
    # ------------------------------------------------------------------------------

    def _handle_job(self, job: Job) -> None:
        record = job.record
        rec = self.sessions[record.session_id]
        record.state, record.started_at, record.phase = JOB_RUNNING, _now(), "starting"
        self._save_job(job)
        job.log.write(f"job {record.id} ({record.kind}) started")
        try:
            if record.kind == "start_session":
                record.result = self._run_start(job, rec)
            else:
                record.result = self._run_generate(job, rec)
            record.state, record.phase = JOB_SUCCEEDED, "done"
            job.log.write("job succeeded")
        except BaseException as exc:  # record everything; never crash the worker thread
            record.state, record.phase = JOB_FAILED, "failed"
            record.error = _brief_error(exc)
            job.log.write(f"job failed: {record.error['code']}: {record.error['message']}")
            if not isinstance(exc, Exception):
                raise
        finally:
            record.finished_at = _now()
            self._save_job(job)

    def _check_stop(self, rec: SessionRecord) -> None:
        event = self.stop_events.get(rec.id)
        if event is not None and event.is_set():
            raise Trellis2Error("session_stopped", "The session was stopped.", "Start a new session if needed.")

    def _setup_config(self, rec: SessionRecord) -> dict[str, Any]:
        s = self.settings
        return {
            "session_id": rec.id,
            "idle_timeout_s": rec.idle_timeout_minutes * 60,
            "setup_max_s": C.SETUP_MAX_SECONDS,
            "job_max_s": C.JOB_MAX_SECONDS,
            "cache_repo": s.cache_repo,
            "cache_repo_type": s.cache_repo_type,
            "cache_auto_upload": bool(s.cache_auto_upload and s.cache_repo),
            "trellis2_repo_url": C.TRELLIS2_REPO_URL,
            "trellis2_ref": s.trellis2_ref,
            "model_id": C.TRELLIS2_MODEL_ID,
            "dinov3_id": C.DINOV3_MODEL_ID,
        }

    def _run_start(self, job: Job, rec: SessionRecord) -> dict[str, Any]:
        record = job.record
        ok = False
        try:
            self._check_stop(rec)
            record.phase = "allocating_vm"
            self._save_job(job)
            self.backend.allocate(rec.id, rec.gpu_type, job.log)
            rec.allocated = True
            self._sessions_cache = (0.0, None)
            self._save_session(rec)
            self._check_stop(rec)

            record.phase = "uploading_worker"
            self._save_job(job)
            self.backend.bootstrap(rec.id, self._setup_config(rec), self.settings.require_hf_token(), record.id, job.log)
            rec.bootstrapped = True
            self._save_session(rec)

            result = self._await_remote(job, rec, record.id, C.SETUP_MAX_SECONDS + 600, self.poll_interval_setup)
            with self._lock:
                self._check_stop(rec)
                rec.state = S_READY
                rec.ready_at = rec.last_activity_at = _now()
                rec.remote_info = {
                    k: result.get(k) for k in ("cache_key", "restored_from_cache", "attn_backend") if k in result
                }
                env = result.get("env") or {}
                rec.remote_info.update({k: env.get(k) for k in ("gpu_name", "vram_gb", "torch", "cuda", "python") if k in env})
                self._save_session(rec)
                self._sessions_cache = (0.0, None)
            ok = True
            return {"session_id": rec.id, **rec.remote_info}
        except BaseException as exc:
            # Keep the full VM-side build log: it disappears with the VM released below.
            if (
                isinstance(exc, Exception)
                and not isinstance(exc, SessionLostError)
                and rec.bootstrapped
                and rec.state not in (S_STOPPING, S_STOPPED)
            ):
                remote_log = self._save_remote_log(rec, job)
                if remote_log is not None and isinstance(exc, Trellis2Error):
                    exc.details["remote_log"] = str(remote_log)
            with self._lock:
                if rec.state not in (S_STOPPING, S_STOPPED):
                    rec.state = S_LOST if isinstance(exc, SessionLostError) else S_FAILED
                rec.error = _brief_error(exc)
                self._save_session(rec)
            raise
        finally:
            if not ok:
                # First line of defence: never leave a VM behind after a failed initialisation.
                if rec.allocated and rec.state != S_STOPPED:
                    job.log.write("initialisation failed: releasing the VM")
                    self._release_vm(rec, job.log)
                self._fail_pending(rec, "The session failed to start.")

    def _save_remote_log(self, rec: SessionRecord, job: Job) -> Path | None:
        """Download the VM task log to ``<job_id>.remote.log`` (masked, 0600). Best effort."""
        target = self.settings.jobs_log_dir / f"{job.record.id}.remote.log"
        try:
            if not self.backend.fetch_task_log(rec.id, job.record.id, target, job.log) or not target.is_file():
                return None
            secure_write_text(target, mask(target.read_text(encoding="utf-8", errors="replace")))
        except Exception as exc:  # never let log collection block the VM release
            job.log.write(f"could not save the VM log ({type(exc).__name__})")
            return None
        job.log.write(f"saved the full VM log to {target}")
        return target

    def _await_remote(self, job: Job, rec: SessionRecord, task_id: str, timeout: float, interval: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        offset, failures = 0, 0
        stop_event = self.stop_events.setdefault(rec.id, threading.Event())
        while True:
            self._check_stop(rec)
            if time.monotonic() > deadline:
                raise Trellis2Error(
                    "remote_timeout",
                    f"The VM task did not finish within {int(timeout // 60)} minutes.",
                    "Stop the session (trellis2_stop_session) and retry; check the log tail for the stuck step.",
                )
            try:
                poll = self.backend.poll(rec.id, task_id, offset, job.log)
                failures = 0
            except SessionLostError:
                raise
            except Trellis2Error as exc:
                failures += 1
                job.log.write(f"poll failed ({exc.code}), retry {failures}/{POLL_FAILURE_LIMIT}")
                if failures >= POLL_FAILURE_LIMIT:
                    raise
                stop_event.wait(interval)
                continue
            if not poll.found:
                raise Trellis2Error(
                    "remote_state_lost",
                    "The VM kernel no longer knows this task (it probably crashed or restarted, e.g. out of memory).",
                    "Stop the session with trellis2_stop_session and start a new one.",
                )
            if poll.lines:
                job.log.write("\n".join(poll.lines))
            offset = poll.offset
            if poll.phase and poll.phase != job.record.phase and poll.state == "running":
                job.record.phase = poll.phase
                self._save_job(job)
            if poll.state == "succeeded":
                return poll.result or {}
            if poll.state == "failed":
                err = poll.error or {}
                raise Trellis2Error(
                    str(err.get("code") or "remote_failed"),
                    str(err.get("message") or "The VM task failed."),
                    str(err.get("next_action") or "See recent_log_tail / log_file for details."),
                )
            stop_event.wait(interval)

    def _prepare_for_generate(self, job: Job) -> tuple[Path, Path | None]:
        p = job.record.params
        image = Path(p["image_path"])
        if not p.get("needs_prep"):
            return image, None
        if p.get("keep_prepared_image"):
            target = self.paths.check_allowed(default_prepared_path(image), "prepared image")
        else:
            target = self.settings.tmp_dir / f"{job.record.id}_rgba.png"
        res = prepare_image(image, target, force=True, predictor=self._predict, model_label=f"BiRefNet-{self.settings.birefnet_model}")
        job.log.write(f"background removed locally ({ENGINE}, foreground ratio {res.foreground_ratio})")
        return target, target

    def _run_generate(self, job: Job, rec: SessionRecord) -> dict[str, Any]:
        p = job.record.params
        out = Path(p["output_path"])
        keep = bool(p.get("keep_prepared_image"))
        generated: Path | None = None
        part = out.with_name(f".{out.name}.{job.record.id}.part")
        try:
            job.record.phase = "preparing_image"
            self._save_job(job)
            upload, generated = self._prepare_for_generate(job)
            if rec.state != S_READY:
                raise Trellis2Error(
                    "session_not_ready",
                    f"Session {rec.id} is {rec.state}; the job cannot run.",
                    "Check trellis2_status for the session error, then start a new session and resubmit.",
                )
            self._check_stop(rec)
            job.record.phase = "uploading"
            self._save_job(job)
            rec.last_activity_at = _now()
            request = {
                "seed": int(p["seed"]),
                "texture_size": int(p["texture_size"]),
                "target_faces": int(p["target_faces"]),
                "job_max_s": C.JOB_MAX_SECONDS,
            }
            self.backend.submit_generate(rec.id, job.record.id, upload, request, job.log)
            if generated is not None and not keep:
                generated.unlink(missing_ok=True)
                generated = None
            remote = self._await_remote(job, rec, job.record.id, C.JOB_MAX_SECONDS + 300, self.poll_interval_generate)

            job.record.phase = "downloading"
            self._save_job(job)
            part.unlink(missing_ok=True)
            self.backend.fetch_output(rec.id, job.record.id, part, job.log)
            with part.open("rb") as fh:
                magic = fh.read(4)
            if magic != b"glTF" or part.stat().st_size < 20:
                raise Trellis2Error("invalid_glb", "The downloaded file is not a valid binary glTF.", "Retry the generation.")
            if out.exists() and not p.get("overwrite"):
                raise Trellis2Error(
                    "output_exists",
                    f"output_path was created by something else while the job ran: {out}",
                    "Choose another output_path or pass overwrite=true.",
                )
            os.replace(part, out)
            rec.last_activity_at = _now()
            return {
                "output_path": str(out),
                "file_size_bytes": out.stat().st_size,
                "vertices": remote.get("vertices"),
                "triangles": remote.get("triangles"),
                "seed": int(p["seed"]),
                "texture_size": int(p["texture_size"]),
                "target_faces": int(p["target_faces"]),
                "prepared_image_path": p.get("prepared_image_path") if (keep or not p.get("needs_prep")) else None,
            }
        except SessionLostError:
            with self._lock:
                if rec.state in LIVE_SESSION_STATES:
                    rec.state = S_LOST
                    self._save_session(rec)
            raise
        finally:
            part.unlink(missing_ok=True)
            if generated is not None and not keep:
                generated.unlink(missing_ok=True)
            rec.last_activity_at = _now()

    def _fail_pending(self, rec: SessionRecord, reason: str) -> None:
        worker = self.workers.get(rec.id)
        if not worker:
            return
        for job in worker.cancel_pending():
            job.record.state, job.record.phase = JOB_FAILED, "cancelled"
            job.record.error = {
                "code": "session_unavailable",
                "message": reason,
                "next_action": "Start a new session with trellis2_start_session and resubmit the job.",
            }
            job.record.finished_at = _now()
            job.log.write(f"cancelled: {reason}")
            self._save_job(job)

    # ------------------------------------------------------------------------------
    # teardown
    # ------------------------------------------------------------------------------

    def _release_vm(self, rec: SessionRecord, joblog: JobLog | None) -> bool:
        vm = self.backend.shutdown_vm(rec.id, joblog) if rec.bootstrapped else False
        released = self.backend.release(rec.id, joblog)
        return released or vm

    def _teardown(self, rec: SessionRecord, reason: str) -> bool:
        with self._lock:
            if rec.state == S_STOPPED:
                return True
            previous = rec.state
            rec.state = S_STOPPING
            self._save_session(rec)
            self.stop_events.setdefault(rec.id, threading.Event()).set()
        joblog = self._session_log(rec)
        joblog.write(f"stopping session ({reason})")
        self._fail_pending(rec, f"The session was stopped ({reason}).")
        if previous in (S_FAILED, S_LOST) and not rec.allocated:
            released = True
        else:
            released = self._release_vm(rec, joblog)
        with self._lock:
            rec.state = S_STOPPED
            self._save_session(rec)
            worker = self.workers.pop(rec.id, None)
        if worker:
            worker.shutdown()
        self._sessions_cache = (0.0, None)
        return released

    def stop_session(self, session_id: str | None, stop_all: bool) -> dict[str, Any]:
        failures: list[str] = []
        stopped: list[str] = []
        with self._lock:
            if session_id:
                if not _SESSION_REF_RE.match(session_id):
                    raise Trellis2Error("invalid_session_id", "session_id has unsupported characters.", "Copy the id from trellis2_status.")
                rec = self.sessions.get(session_id)
                targets = [rec] if rec else []
            elif stop_all:
                targets = [s for s in self.sessions.values() if s.state in BILLABLE_SESSION_STATES]
            else:
                live = self._live_session()
                targets = [live] if live else [s for s in self.sessions.values() if s.state == S_ORPHANED]

        for rec in targets:
            if self._teardown(rec, "stop requested"):
                stopped.append(rec.id)
            else:
                failures.append(f"{rec.id}: colab stop did not confirm (verify below)")

        names_to_check = {r.id for r in targets}
        if (session_id and not targets) or stop_all:
            remote, note = self._remote_sessions(max_age=0, lock_timeout=60)
            if remote is None:
                failures.append(f"could not list Colab sessions: {note}")
            else:
                for r in remote:
                    if r.name in stopped:
                        continue
                    if stop_all or session_id in (r.name, r.endpoint):
                        ref = r.name if r.name not in ("", "?") else r.endpoint
                        names_to_check.add(r.name if r.name != "?" else r.endpoint)
                        if self.backend.release(ref, None):
                            stopped.append(ref)
                        else:
                            failures.append(f"{ref}: colab stop failed")
            if session_id and not targets and session_id not in stopped and not failures:
                failures.append(f"{session_id}: not found among managed or active Colab sessions")

        remaining: list[ColabSession] | None = None
        note: str | None = None
        for attempt in range(3):
            remaining, note = self._remote_sessions(max_age=0, lock_timeout=60)
            if remaining is not None:
                still = [r for r in remaining if r.name in names_to_check or r.endpoint in names_to_check]
                if not still and (not stop_all or not remaining):
                    break
            if attempt < 2:
                self._sleep(4)
        if remaining is None:
            failures.append(f"verification failed: {note}")

        usage = self._usage(max_age=0)
        verified = remaining is not None and len(remaining) == 0
        brief = [{"name": r.name, "endpoint": r.endpoint, "hardware": r.hardware} for r in (remaining or [])][:10]
        if verified:
            message = "All Colab sessions are stopped (0 active, verified with `colab sessions`)."
        elif remaining is None:
            message = "Stop commands were sent, but the remaining session count could not be verified. Run `colab sessions` manually."
        else:
            message = (
                f"{len(remaining)} Colab session(s) are still active. Use stop_all=true to stop every session on the "
                "account, or check `colab sessions` manually."
            )
        return {
            "stopped_session_ids": stopped,
            "remaining_active_sessions": None if remaining is None else len(remaining),
            "remaining_sessions": brief,
            "verified_zero_sessions": verified,
            "cu_balance": getattr(usage, "balance", None),
            "failures": failures,
            "message": message,
        }

    # ------------------------------------------------------------------------------
    # tool 4: status
    # ------------------------------------------------------------------------------

    def _usage(self, max_age: float = USAGE_CACHE_TTL) -> Any:
        stamp, cached = self._usage_cache
        if cached is not None and _now() - stamp < max_age:
            return cached
        try:
            fresh = self.backend.usage(lock_timeout=3.0)
        except Trellis2Error:
            return cached
        if fresh is not None:
            self._usage_cache = (_now(), fresh)
        return fresh or cached

    def _job_view(self, job_id: str) -> tuple[JobRecord, JobLog | None] | None:
        if job_id in self.jobs:
            job = self.jobs[job_id]
            return job.record, job.log
        data = self.store.jobs().get(job_id)
        if not data:
            return None
        record = JobRecord.from_dict(data)
        joblog = JobLog(Path(record.log_path)) if record.log_path and Path(record.log_path).exists() else None
        return record, joblog

    def _latest_job_id(self, session_id: str | None) -> str | None:
        candidates = {jid: j.record.to_dict() for jid, j in self.jobs.items()}
        for jid, data in self.store.jobs().items():
            candidates.setdefault(jid, data)
        rows = [d for d in candidates.values() if session_id is None or d.get("session_id") == session_id]
        if not rows:
            return None
        return max(rows, key=lambda d: d.get("created_at", 0))["id"]

    def status(self, session_id: str | None, job_id: str | None) -> dict[str, Any]:
        with self._lock:
            view = None
            if job_id:
                view = self._job_view(job_id)
                if view is None:
                    raise Trellis2Error("unknown_job", f"No job with id '{job_id}'.", "Call trellis2_status() without job_id to see the latest job.")
            if session_id and session_id not in self.sessions:
                raise Trellis2Error("unknown_session", f"No session with id '{session_id}'.", "Call trellis2_status() to list known sessions.")
            sid = session_id or (view[0].session_id if view else None)
            if sid is None:
                live = self._live_session()
                if live:
                    sid = live.id
                else:
                    billable = [s for s in self.sessions.values() if s.state in BILLABLE_SESSION_STATES]
                    sid = max(billable, key=lambda s: s.created_at).id if billable else None
            if view is None:
                latest = self._latest_job_id(sid)
                view = self._job_view(latest) if latest else None
            rec = self.sessions.get(sid) if sid else None
            known = sorted(self.sessions.values(), key=lambda s: s.created_at, reverse=True)
            brief = [
                {"session_id": s.id, "state": s.state, "gpu_type": s.gpu_type, "label": s.label}
                for s in known
                if s.state in BILLABLE_SESSION_STATES or s is rec
            ][:5]

        # Short lock waits: status must stay responsive while a long `colab new`/download runs.
        remote, remote_note = self._remote_sessions(lock_timeout=3.0)
        usage = self._usage()
        now = _now()
        record, joblog = view if view else (None, None)
        idle_in = None
        if rec and rec.state == S_READY and rec.last_activity_at:
            worker = self.workers.get(rec.id)
            if not (worker and worker.busy()):
                idle_in = max(0, int(rec.last_activity_at + rec.idle_timeout_minutes * 60 - now))

        hint = None
        if record and record.state in (JOB_QUEUED, JOB_RUNNING):
            hint = "Still working: call trellis2_status again in ~20-30 s."
        elif rec and rec.state == S_READY:
            hint = "Session is ready: submit trellis2_generate, and call trellis2_stop_session when finished to stop billing."

        result = record.result if record and record.state == JOB_SUCCEEDED else None
        if result and record and record.kind == "generate":
            result = {k: result.get(k) for k in ("output_path", "file_size_bytes", "vertices", "triangles", "seed", "prepared_image_path", "texture_size", "target_faces")}

        return {
            "active_sessions_count": None if remote is None else len(remote),
            "active_sessions_note": remote_note,
            "managed_sessions": brief,
            "session_id": rec.id if rec else None,
            "session_state": rec.state if rec else "none",
            "session_error": rec.error if rec and rec.state in (S_FAILED, S_LOST) else None,
            "session_info": rec.remote_info if rec else None,
            "idle_shutdown_in_seconds": idle_in,
            "job_id": record.id if record else None,
            "job_kind": record.kind if record else None,
            "job_state": record.state if record else None,
            "phase": record.phase if record else None,
            "elapsed_seconds": record.elapsed_seconds(now) if record else None,
            "result": result,
            "error": record.error if record and record.state == JOB_FAILED else None,
            "recent_log_tail": joblog.tail() if joblog else [],
            "log_file": record.log_path if record else None,
            "cu_balance": getattr(usage, "balance", None),
            "cu_usage_rate_per_hour": getattr(usage, "rate_per_hour", None),
            "poll_hint": hint,
        }

    # ------------------------------------------------------------------------------
    # background safety nets
    # ------------------------------------------------------------------------------

    def _idle_reaper(self) -> None:
        """Local mirror of the VM watchdog while the server is alive."""
        while not self._reaper_stop.wait(30):
            try:
                self.reap_idle_sessions()
            except Exception:
                log.exception("idle reaper iteration failed")

    def reap_idle_sessions(self, now: float | None = None) -> list[str]:
        now = now or _now()
        reaped: list[str] = []
        with self._lock:
            candidates = [
                s
                for s in self.sessions.values()
                if self._is_managed(s)
                and s.state == S_READY
                and s.last_activity_at
                and now - s.last_activity_at > s.idle_timeout_minutes * 60 + IDLE_REAPER_GRACE
                and not (self.workers.get(s.id) and self.workers[s.id].busy())
            ]
        for rec in candidates:
            log.warning("Session %s idle for more than %d min: stopping it to save compute units.", rec.id, rec.idle_timeout_minutes)
            self._teardown(rec, "local idle timeout")
            reaped.append(rec.id)
        return reaped

    def shutdown(self, reason: str, budget_seconds: float = 150.0) -> None:
        """Best-effort cleanup on process exit (idempotent, bounded in time)."""
        with self._lock:
            if self._shutdown_started:
                return
            self._shutdown_started = True
            self._reaper_stop.set()
            targets = [
                s for s in self.sessions.values() if self._is_managed(s) and s.state in (S_STARTING, S_READY, S_STOPPING)
            ]
        if targets:
            log.warning("Server exiting (%s): releasing %d Colab session(s).", reason, len(targets))

            def work() -> None:
                for rec in targets:
                    try:
                        self._teardown(rec, f"server exit: {reason}")
                    except Exception:
                        log.exception("cleanup of %s failed", rec.id)

            thread = threading.Thread(target=work, name="trellis2-exit-cleanup", daemon=True)
            thread.start()
            thread.join(budget_seconds)
            if thread.is_alive():
                log.error("Exit cleanup timed out; the VM watchdog will release remaining VMs after the idle timeout.")
        for worker in list(self.workers.values()):
            worker.shutdown()
