"""Session lifecycle with a fake Colab backend: async jobs, double-start guard, teardown."""

from __future__ import annotations

import json
import time
import os
from pathlib import Path

import pytest

from tests.conftest import FAKE_TOKEN, make_image, wait_job
from trellis2_colab_mcp.colab_cli import ColabSession
from trellis2_colab_mcp.errors import Trellis2Error


def _start_ready(svc, **kwargs):
    started = svc.start_session(kwargs.get("gpu", "L4"), kwargs.get("idle", 20), kwargs.get("name"))
    status = wait_job(svc, started["job_id"])
    assert status["job_state"] == "succeeded", status
    return started


def test_start_session_is_async_and_reaches_ready(make_service, backend) -> None:
    svc = make_service()
    backend.block_setup.clear()  # keep setup "running" until we look at it
    started = svc.start_session("l4", 20, "my run")
    assert started["status"] == "starting"
    assert started["session_id"].startswith("trellis2-")
    assert started["session_name"] == "my run"
    assert started["job_id"]

    early = svc.status(started["session_id"], None)
    assert early["session_state"] == "starting"
    assert early["job_state"] in ("queued", "running")
    backend.block_setup.set()

    done = wait_job(svc, started["job_id"])
    assert done["job_state"] == "succeeded"
    assert done["session_state"] == "ready"
    assert done["session_info"]["attn_backend"] == "flash_attn"
    assert done["cu_balance"] == 42.5
    assert done["active_sessions_count"] == 1
    assert backend.token_seen == FAKE_TOKEN
    assert backend.last_cfg["idle_timeout_s"] == 1200
    assert FAKE_TOKEN not in json.dumps(backend.last_cfg)


def test_double_start_is_prevented(make_service, backend) -> None:
    svc = make_service()
    first = svc.start_session("L4", 20, None)
    second = svc.start_session("A100", 30, None)
    assert second["status"] == "already_running"
    assert second["session_id"] == first["session_id"]
    wait_job(svc, first["job_id"])
    third = svc.start_session("L4", 20, None)
    assert third["status"] == "already_running"
    assert backend.count("allocate") == 1


def test_invalid_gpu_and_missing_token(make_service, settings) -> None:
    svc = make_service()
    with pytest.raises(Trellis2Error) as exc:
        svc.start_session("RTX4090", 20, None)
    assert exc.value.code == "invalid_gpu_type"

    from dataclasses import replace

    no_token = make_service(settings_override=replace(settings, hf_token=None))
    with pytest.raises(Trellis2Error) as exc:
        no_token.start_session("L4", 20, None)
    assert exc.value.code == "missing_hf_token"


def test_t4_warns_about_vram(make_service) -> None:
    out = make_service().start_session("T4", 20, None)
    assert any("16 GB" in w for w in out["warnings"])


def test_preflight_failure_allocates_nothing(make_service, backend) -> None:
    def deny(token: str) -> list[str]:
        raise Trellis2Error("dinov3_not_approved", "not approved", "accept the license")

    svc = make_service(hf_preflight=deny)
    with pytest.raises(Trellis2Error) as exc:
        svc.start_session("L4", 20, None)
    assert exc.value.code == "dinov3_not_approved"
    assert backend.calls == []


def test_setup_failure_releases_vm_and_cancels_queue(make_service, backend, tmp_path: Path) -> None:
    backend.fail_setup = True
    backend.block_setup.clear()
    svc = make_service()
    started = svc.start_session("L4", 20, None)
    img = make_image(tmp_path / "a.png", transparent=True)
    queued = svc.generate(started["session_id"], str(img), str(tmp_path / "a.glb"), 1, 2048, 120000, False, True)
    assert queued["status"] == "queued"
    backend.block_setup.set()

    failed = wait_job(svc, started["job_id"])
    assert failed["job_state"] == "failed"
    assert failed["error"]["code"] == "command_failed"
    assert failed["session_state"] == "failed"
    assert ("release", started["session_id"]) in backend.calls, "VM must be released after a failed setup"
    assert backend.active == {}
    assert FAKE_TOKEN not in json.dumps(failed)

    cancelled = wait_job(svc, queued["job_id"])
    assert cancelled["job_state"] == "failed"
    assert cancelled["error"]["code"] == "session_unavailable"


def test_allocation_failure(make_service, backend) -> None:
    backend.fail_allocate = True
    svc = make_service()
    started = svc.start_session("L4", 20, None)
    status = wait_job(svc, started["job_id"])
    assert status["job_state"] == "failed"
    assert status["error"]["code"] == "gpu_unavailable"
    assert status["error"]["next_action"]
    assert backend.count("release") == 0  # nothing was allocated


def test_generate_job_lifecycle(make_service, backend, predictor, tmp_path: Path) -> None:
    svc = make_service()
    started = _start_ready(svc)
    src = make_image(tmp_path / "imgs" / "robot.jpg", transparent=False)
    out_path = tmp_path / "out" / "robot.glb"

    accepted = svc.generate(started["session_id"], str(src), str(out_path), None, 1024, 50000, False, True)
    assert accepted["status"] in ("running", "queued")
    assert accepted["will_remove_background"] is True
    assert accepted["prepared_image_path"] == str(tmp_path / "imgs" / "robot_rgba.png")
    seed = accepted["effective_params"]["seed"]
    assert 0 <= seed <= 2**31 - 1
    assert accepted["effective_params"]["texture_size"] == 1024

    done = wait_job(svc, accepted["job_id"])
    assert done["job_state"] == "succeeded", done
    result = done["result"]
    assert result["output_path"] == str(out_path)
    assert out_path.read_bytes()[:4] == b"glTF"
    assert result["file_size_bytes"] == out_path.stat().st_size
    assert (result["vertices"], result["triangles"], result["seed"]) == (1234, 2345, seed)
    assert result["prepared_image_path"] == accepted["prepared_image_path"]
    assert Path(result["prepared_image_path"]).is_file()
    assert predictor.calls == 1
    assert not list(out_path.parent.glob(".*.part"))
    submit = next(c for c in backend.calls if c[0] == "submit_generate")
    assert submit[3]["target_faces"] == 50000 and submit[3]["seed"] == seed

    # Retake on the same VM with another seed: no new allocation.
    retake = svc.generate(started["session_id"], str(src), str(tmp_path / "out" / "robot_v2.glb"), 7, 2048, 120000, False, True)
    assert retake["effective_params"]["seed"] == 7
    assert wait_job(svc, retake["job_id"])["result"]["seed"] == 7
    assert backend.count("allocate") == 1


def test_generate_transparent_input_skips_background_removal(make_service, predictor, tmp_path: Path) -> None:
    svc = make_service()
    started = _start_ready(svc)
    src = make_image(tmp_path / "cut.png", transparent=True)
    accepted = svc.generate(started["session_id"], str(src), str(tmp_path / "cut.glb"), 3, 2048, 120000, False, True)
    assert accepted["will_remove_background"] is False
    assert accepted["prepared_image_path"] == str(src)
    assert wait_job(svc, accepted["job_id"])["job_state"] == "succeeded"
    assert predictor.calls == 0


def test_generate_discards_prepared_image_when_asked(make_service, settings, tmp_path: Path) -> None:
    svc = make_service()
    started = _start_ready(svc)
    src = make_image(tmp_path / "p.jpg", transparent=False)
    accepted = svc.generate(started["session_id"], str(src), str(tmp_path / "p.glb"), 1, 2048, 120000, False, False)
    assert accepted["prepared_image_path"] is None
    done = wait_job(svc, accepted["job_id"])
    assert done["job_state"] == "succeeded"
    assert done["result"]["prepared_image_path"] is None
    assert not (tmp_path / "p_rgba.png").exists()
    assert not list(settings.tmp_dir.glob("*_rgba.png"))


def test_generate_refuses_to_overwrite(make_service, tmp_path: Path) -> None:
    svc = make_service()
    started = _start_ready(svc)
    src = make_image(tmp_path / "a.png", transparent=True)
    existing = tmp_path / "exists.glb"
    existing.write_bytes(b"keep me")
    with pytest.raises(Trellis2Error) as exc:
        svc.generate(started["session_id"], str(src), str(existing), 1, 2048, 120000, False, True)
    assert exc.value.code == "output_exists"
    assert existing.read_bytes() == b"keep me"

    accepted = svc.generate(started["session_id"], str(src), str(existing), 1, 2048, 120000, True, True)
    assert wait_job(svc, accepted["job_id"])["job_state"] == "succeeded"
    assert existing.read_bytes()[:4] == b"glTF"


def test_generate_validation(make_service, tmp_path: Path) -> None:
    svc = make_service()
    src = make_image(tmp_path / "a.png", transparent=True)
    with pytest.raises(Trellis2Error) as exc:
        svc.generate("trellis2-unknown", str(src), str(tmp_path / "a.glb"), None, 2048, 120000, False, True)
    assert exc.value.code == "unknown_session"
    started = _start_ready(svc)
    with pytest.raises(Trellis2Error) as exc:
        svc.generate(started["session_id"], str(src), str(tmp_path / "a.obj"), None, 2048, 120000, False, True)
    assert exc.value.code == "invalid_output_extension"
    with pytest.raises(Trellis2Error) as exc:
        svc.generate(started["session_id"], str(src), str(tmp_path / "a.glb"), None, 8192, 120000, False, True)
    assert exc.value.code == "invalid_texture_size"


def test_session_lost_during_generate(make_service, backend, tmp_path: Path) -> None:
    svc = make_service()
    started = _start_ready(svc)
    backend.lose_on_generate = True
    src = make_image(tmp_path / "a.png", transparent=True)
    accepted = svc.generate(started["session_id"], str(src), str(tmp_path / "a.glb"), 1, 2048, 120000, False, True)
    done = wait_job(svc, accepted["job_id"])
    assert done["job_state"] == "failed"
    assert done["error"]["code"] == "session_lost"
    assert done["session_state"] == "lost"
    assert "trellis2_start_session" in done["error"]["next_action"]


def test_stop_session_verifies_zero(make_service, backend) -> None:
    svc = make_service()
    started = _start_ready(svc)
    out = svc.stop_session(None, False)
    assert out["stopped_session_ids"] == [started["session_id"]]
    assert out["verified_zero_sessions"] is True
    assert out["remaining_active_sessions"] == 0
    assert out["cu_balance"] == 42.5
    assert ("shutdown_vm", started["session_id"]) in backend.calls  # in-VM runtime.unassign()
    assert ("release", started["session_id"]) in backend.calls  # colab stop
    assert svc.status(started["session_id"], None)["session_state"] == "stopped"
    # idempotent
    again = svc.stop_session(None, False)
    assert again["verified_zero_sessions"] is True and again["stopped_session_ids"] == []


def test_stop_reports_foreign_sessions_and_stop_all(make_service, backend) -> None:
    backend.foreign = [ColabSession(name="?", endpoint="orphan-endpoint", hardware="T4"), ColabSession(name="manual", endpoint="ep-manual", hardware="CPU")]
    svc = make_service()
    _start_ready(svc)
    out = svc.stop_session(None, False)
    assert out["verified_zero_sessions"] is False
    assert out["remaining_active_sessions"] == 2
    assert {s["endpoint"] for s in out["remaining_sessions"]} == {"orphan-endpoint", "ep-manual"}

    out = svc.stop_session(None, True)
    assert out["verified_zero_sessions"] is True
    assert ("release", "orphan-endpoint") in backend.calls  # nameless leftovers are stopped by endpoint
    assert ("release", "manual") in backend.calls


def test_stop_while_starting_cancels_setup(make_service, backend) -> None:
    backend.block_setup.clear()
    svc = make_service()
    started = svc.start_session("L4", 20, None)
    out = svc.stop_session(started["session_id"], False)
    backend.block_setup.set()
    assert out["verified_zero_sessions"] is True
    status = wait_job(svc, started["job_id"])
    assert status["job_state"] == "failed"
    assert status["session_state"] == "stopped"


def test_orphans_survive_restart_and_can_be_stopped(make_service, backend, settings) -> None:
    first = make_service()
    started = _start_ready(first)
    # Simulate a crash: the state file still says "ready", owned by a dead process.
    data = json.loads(settings.state_path.read_text())
    data["sessions"][started["session_id"]]["owner_pid"] = 999_999_999
    settings.state_path.write_text(json.dumps(data))

    second = make_service()
    status = second.status(None, None)
    assert status["session_state"] == "orphaned"
    assert status["session_id"] == started["session_id"]

    blocked = second.start_session("L4", 20, None)
    assert blocked["status"] == "already_running"
    assert blocked["session_id"] == started["session_id"]

    out = second.stop_session(None, False)
    assert started["session_id"] in out["stopped_session_ids"]
    assert out["verified_zero_sessions"] is True


def test_state_file_and_dirs_are_private(make_service, settings) -> None:
    svc = make_service()
    _start_ready(svc)
    assert oct(settings.state_path.stat().st_mode & 0o777) == oct(0o600)
    for directory in (settings.local_cache_dir, settings.logs_dir, settings.jobs_log_dir, settings.tmp_dir):
        assert oct(directory.stat().st_mode & 0o777) == oct(0o700)
    for log_file in settings.jobs_log_dir.glob("*.log"):
        assert oct(log_file.stat().st_mode & 0o777) == oct(0o600)


def test_idle_reaper_stops_forgotten_sessions(make_service, backend) -> None:
    svc = make_service()
    started = _start_ready(svc, idle=5)
    assert svc.reap_idle_sessions() == []
    rec = svc.sessions[started["session_id"]]
    reaped = svc.reap_idle_sessions(now=rec.last_activity_at + 5 * 60 + 121)
    assert reaped == [started["session_id"]]
    assert rec.state == "stopped"
    assert backend.active == {}


def test_shutdown_hook_releases_managed_sessions(make_service, backend) -> None:
    svc = make_service()
    started = _start_ready(svc)
    svc.shutdown("SIGTERM")
    assert ("release", started["session_id"]) in backend.calls
    assert backend.active == {}
    svc.shutdown("atexit")  # idempotent
    assert backend.count("release") == 1


def test_status_without_anything(make_service) -> None:
    out = make_service().status(None, None)
    assert out["session_state"] == "none"
    assert out["job_state"] is None
    with pytest.raises(Trellis2Error):
        make_service().status(None, "job-nope")


def test_status_log_tail_is_bounded(make_service, backend) -> None:
    backend.fail_setup = True
    svc = make_service()
    started = svc.start_session("L4", 20, None)
    status = wait_job(svc, started["job_id"])
    assert 0 < len(status["recent_log_tail"]) <= 20
    assert all(len(line) <= 240 for line in status["recent_log_tail"])
    log_text = Path(status["log_file"]).read_text()
    assert FAKE_TOKEN not in log_text and "must be masked" in log_text and "***" in log_text
    assert os.path.basename(status["log_file"]).startswith("job-")


# -- colab-cuda13-compat task 1.3: keep the VM log before releasing the VM ----------------

def test_failed_setup_saves_remote_log_before_release(make_service, backend, settings) -> None:
    backend.fail_setup = True
    svc = make_service()
    started = svc.start_session("L4", 20, None)
    status = wait_job(svc, started["job_id"])
    assert status["job_state"] == "failed"

    remote_log = Path(status["error"]["details"]["remote_log"])
    assert remote_log == settings.jobs_log_dir / f"{started['job_id']}.remote.log"
    content = remote_log.read_text()
    assert "clean_up.cu(250): error" in content
    assert FAKE_TOKEN not in content  # masked on save
    assert oct(remote_log.stat().st_mode & 0o777) == oct(0o600)
    assert status["session_error"]["details"]["remote_log"] == str(remote_log)

    ops = [c[0] for c in backend.calls]
    assert ops.index("fetch_task_log") < ops.index("release"), "log must be saved before the VM is released"


def test_remote_log_failure_does_not_block_release(make_service, backend) -> None:
    backend.fail_setup = True
    backend.fail_fetch_log = True
    svc = make_service()
    started = svc.start_session("L4", 20, None)
    status = wait_job(svc, started["job_id"])
    assert status["job_state"] == "failed"
    assert "remote_log" not in (status["error"].get("details") or {})
    assert ("release", started["session_id"]) in backend.calls
    assert backend.active == {}


def test_no_remote_log_when_vm_was_never_bootstrapped(make_service, backend) -> None:
    backend.fail_allocate = True
    svc = make_service()
    started = svc.start_session("L4", 20, None)
    wait_job(svc, started["job_id"])
    assert backend.count("fetch_task_log") == 0


# -- colab-pinned-runtime 7.1: new phases and pinned versions reach trellis2_status ----------

@pytest.mark.parametrize("phase", ["creating_environment", "installing_cuda_toolkit", "starting_inference_process"])
def test_new_setup_phases_are_shown(make_service, backend, phase) -> None:
    backend.setup_phase = phase
    backend.setup_polls_before_ready = 10_000  # stay in the running state
    svc = make_service()
    started = svc.start_session("L4", 20, None)
    deadline = time.time() + 10
    while time.time() < deadline and svc.status(None, started["job_id"])["phase"] != phase:
        time.sleep(0.02)
    assert svc.status(None, started["job_id"])["phase"] == phase
    svc.stop_session(None, False)


def test_session_info_reports_the_pinned_versions(make_service) -> None:
    svc = make_service()
    started = svc.start_session("L4", 20, None)
    info = wait_job(svc, started["job_id"])["session_info"]
    assert (info["python"], info["torch"], info["cuda"]) == ("3.12", "2.8.0+cu128", "12.8")
