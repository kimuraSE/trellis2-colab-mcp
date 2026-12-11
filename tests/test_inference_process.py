"""colab-pinned-runtime: venv probe, the inference process and its file protocol.

Fake inference processes are real subprocesses that speak the same file protocol,
so crash detection is tested end to end (without torch or a GPU).
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import textwrap
import time
from importlib import resources
from pathlib import Path

import pytest

from tests.conftest import FAKE_TOKEN
from trellis2_colab_mcp.remote import trellis2_mcp_worker as w

GPU = {"arch": "8.9", "sm": "89", "gpu_name": "NVIDIA L4", "vram_gb": 22.5}


def _probe_line(**info) -> str:
    base = {"python": "3.12", "torch": "2.8.0+cu128", "cuda": "12.8", "cuda_available": True, "all_h": ""}
    base.update(info)
    return "noise\n" + w.PROBE_MARKER + json.dumps(base) + "\n"


# -- 4.2: probe ------------------------------------------------------------------------------

def test_parse_probe_output_merges_venv_and_gpu_facts() -> None:
    env = w.parse_probe_output(_probe_line(), GPU)
    assert env == {
        "python": "3.12", "torch": "2.8.0+cu128", "cuda": "12.8", "sm": "89", "arch": "8.9",
        "gpu_name": "NVIDIA L4", "vram_gb": 22.5, "torch_requires_cxx20": False,
    }
    cxx20 = w.parse_probe_output(_probe_line(all_h="#error C++20 or later compatible compiler is required"), GPU)
    assert cxx20["torch_requires_cxx20"] is True


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("no marker at all", "probe_failed"),
        (_probe_line(torch="2.14.1+cu130"), "pinned_runtime_mismatch"),
        (_probe_line(cuda_available=False), "no_gpu"),
    ],
)
def test_parse_probe_output_rejects_bad_runtimes(text, code) -> None:
    with pytest.raises(w.TaskFailed) as exc:
        w.parse_probe_output(text, GPU)
    assert exc.value.code == code and exc.value.next_action


def test_kernel_code_never_imports_torch() -> None:
    """Only serve-mode functions (run in the venv) may import the heavy runtime."""
    heavy = {"torch", "numpy", "PIL", "trellis2", "o_voxel", "flash_attn", "xformers"}
    tree = ast.parse(resources.files("trellis2_colab_mcp.remote").joinpath("trellis2_mcp_worker.py").read_text())
    offenders = []
    for func in ast.walk(tree):
        if not isinstance(func, ast.FunctionDef):
            continue
        for node in ast.walk(func):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module.split(".")[0]]
            if heavy & set(mods) and not func.name.startswith(("_serve", "serve")):
                offenders.append(func.name)
    assert offenders == []


# -- 5.1: serve side (queue + job status) ------------------------------------------------------

def test_claim_next_job_takes_the_oldest_once(tmp_path: Path) -> None:
    for i, job in enumerate(["job-b", "job-a"]):
        marker = tmp_path / f"{job}.queued"
        marker.write_text("")
        t = time.time() - 100 + i
        import os

        os.utime(marker, (t, t))
    assert w.claim_next_job(str(tmp_path)) == "job-b"  # older mtime first
    assert (tmp_path / "job-b.claimed").exists() and not (tmp_path / "job-b.queued").exists()
    assert w.claim_next_job(str(tmp_path)) == "job-a"
    assert w.claim_next_job(str(tmp_path)) is None


def test_handle_job_writes_status_and_log(tmp_path: Path) -> None:
    log = tmp_path / "job.log"
    (tmp_path / "job-1_job.json").write_text(json.dumps({"seed": 7, "log_path": str(log)}))

    def runner(req, say, set_phase):
        set_phase("exporting_glb")
        say(f"token {FAKE_TOKEN} must not leak")
        return {"seed": req["seed"], "vertices": 10}

    final = w.handle_job("job-1", runner, str(tmp_path))
    assert final["state"] == "succeeded" and final["result"] == {"seed": 7, "vertices": 10}
    assert json.loads((tmp_path / "job-1_status.json").read_text())["state"] == "succeeded"
    text = log.read_text()
    assert "== phase: exporting_glb" in text and FAKE_TOKEN not in text

    (tmp_path / "job-2_job.json").write_text(json.dumps({"log_path": str(log)}))
    failed = w.handle_job("job-2", lambda r, s, p: (_ for _ in ()).throw(w.TaskFailed("not_transparent", "no alpha", "prepare it")), str(tmp_path))
    assert failed["error"] == {"code": "not_transparent", "message": "no alpha", "next_action": "prepare it"}

    (tmp_path / "job-3_job.json").write_text(json.dumps({"log_path": str(log)}))
    crashed = w.handle_job("job-3", lambda r, s, p: 1 / 0, str(tmp_path))
    assert crashed["error"]["code"] == "remote_error" and "ZeroDivisionError" in crashed["error"]["message"]


def test_serve_loop_processes_queue_until_stopped(tmp_path: Path) -> None:
    done: list[str] = []
    for job in ("job-1", "job-2"):
        (tmp_path / f"{job}_job.json").write_text(json.dumps({"id": job}))
        (tmp_path / f"{job}.queued").write_text("")
    w.serve_loop(lambda req, say, set_phase: done.append(req["id"]) or {}, str(tmp_path), stop=lambda: len(done) >= 2, idle_sleep=0.01)
    assert sorted(done) == ["job-1", "job-2"]


# -- 5.2 / 5.3: kernel side against fake inference processes ------------------------------------

def _fake_process(tmp_path: Path, body: str) -> subprocess.Popen:
    script = tmp_path / "fake_serve.py"
    script.write_text(textwrap.dedent(body))
    log = open(tmp_path / "inference.log", "a")
    return subprocess.Popen([sys.executable, str(script), str(tmp_path)], stdout=log, stderr=subprocess.STDOUT)


STATUS_HELPERS = """
import json, os, sys, time
d = sys.argv[1]
def status(**f):
    tmp = os.path.join(d, 'status.json.tmp')
    json.dump(dict(f, pid=os.getpid()), open(tmp, 'w'))
    os.replace(tmp, os.path.join(d, 'status.json'))
"""


@pytest.fixture
def task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> w.Task:
    monkeypatch.setattr(w, "LOGS_DIR", str(tmp_path / "logs"))
    return w.Task("job-test", "setup")


def _wait(task, proc, tmp_path, timeout=30):
    return w.wait_for_inference(
        task, proc, timeout=timeout, interval=0.05,
        status_path=str(tmp_path / "status.json"), infer_log=str(tmp_path / "inference.log"),
    )


def test_wait_for_inference_mirrors_phases_until_ready(task, tmp_path: Path) -> None:
    proc = _fake_process(tmp_path, STATUS_HELPERS + """
status(state='starting'); time.sleep(0.2)
status(state='downloading_weights'); time.sleep(0.2)
status(state='loading_model'); time.sleep(0.2)
status(state='ready'); time.sleep(30)
""")
    try:
        assert _wait(task, proc, tmp_path)["state"] == "ready"
        log = Path(task.log_path).read_text()
        assert "== phase: downloading_weights" in log and "== phase: loading_model" in log
    finally:
        proc.kill()
        proc.wait()


def test_inference_process_crash_during_load_is_reported_fast(task, tmp_path: Path) -> None:
    proc = _fake_process(tmp_path, STATUS_HELPERS + """
status(state='loading_model')
print('RuntimeError: CUDA error: out of memory', flush=True)
sys.exit(3)
""")
    started = time.monotonic()
    with pytest.raises(w.TaskFailed) as exc:
        _wait(task, proc, tmp_path)
    assert time.monotonic() - started < 60
    assert exc.value.code == "inference_process_died"
    assert "exit 3" in exc.value.message and "CUDA error: out of memory" in exc.value.message


def test_inference_process_reported_failure_wins(task, tmp_path: Path) -> None:
    proc = _fake_process(tmp_path, STATUS_HELPERS + """
status(state='failed', error={'code': 'dinov3_access_denied', 'message': 'gated', 'next_action': 'accept the license'})
sys.exit(1)
""")
    with pytest.raises(w.TaskFailed) as exc:
        _wait(task, proc, tmp_path)
    assert exc.value.code == "dinov3_access_denied" and exc.value.next_action == "accept the license"


JOB_DAEMON = STATUS_HELPERS + """
mode = open(os.path.join(d, 'mode')).read().strip()
while True:
    queued = [n for n in os.listdir(d) if n.endswith('.queued')]
    if not queued:
        time.sleep(0.05); continue
    job = queued[0][:-7]
    os.rename(os.path.join(d, job + '.queued'), os.path.join(d, job + '.claimed'))
    req = json.load(open(os.path.join(d, job + '_job.json')))
    def js(**f):
        json.dump(f, open(os.path.join(d, job + '_status.json.tmp'), 'w'))
        os.replace(os.path.join(d, job + '_status.json.tmp'), os.path.join(d, job + '_status.json'))
    js(state='running', phase='inferring'); time.sleep(0.2)
    if mode == 'crash':
        print('torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB', flush=True)
        os._exit(9)
    if mode == 'fail':
        js(state='failed', phase='failed', error={'code': 'not_transparent', 'message': 'no alpha', 'next_action': 'prepare'})
    else:
        js(state='running', phase='exporting_glb'); time.sleep(0.2)
        js(state='succeeded', phase='done', result={'seed': req['seed'], 'triangles': 5})
"""


@pytest.mark.parametrize("mode", ["ok", "fail", "crash"])
def test_run_inference_job(task, tmp_path: Path, mode: str) -> None:
    (tmp_path / "mode").write_text(mode)
    proc = _fake_process(tmp_path, JOB_DAEMON)
    try:
        call = lambda: w.run_inference_job(  # noqa: E731
            task, proc, {"seed": 42}, timeout=30, interval=0.05,
            jobs_dir=str(tmp_path), infer_log=str(tmp_path / "inference.log"),
        )
        job = json.loads((tmp_path / f"{task.id}_job.json").read_text()) if False else None  # noqa: F841
        if mode == "ok":
            assert call() == {"seed": 42, "triangles": 5}
            assert json.loads((tmp_path / f"{task.id}_job.json").read_text())["log_path"] == task.log_path
        elif mode == "fail":
            with pytest.raises(w.TaskFailed) as exc:
                call()
            assert exc.value.code == "not_transparent"
        else:
            started = time.monotonic()
            with pytest.raises(w.TaskFailed) as exc:
                call()
            assert time.monotonic() - started < 60
            assert exc.value.code == "inference_process_died"
            assert "CUDA out of memory" in exc.value.message
            assert "start a new one" in exc.value.next_action
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


# -- 5.4: ready semantics --------------------------------------------------------------------------

def test_ready_means_live_process_and_ready_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(w, "INFER_STATUS", str(tmp_path / "status.json"))
    monkeypatch.setitem(w._STATE, "inference_proc", None)
    assert w._inference_ready() is False

    class _Proc:
        def __init__(self, rc):
            self.rc = rc

        def poll(self):
            return self.rc

    (tmp_path / "status.json").write_text(json.dumps({"state": "ready"}))
    monkeypatch.setitem(w._STATE, "inference_proc", _Proc(None))
    assert w._inference_ready() is True
    monkeypatch.setitem(w._STATE, "inference_proc", _Proc(1))  # died
    assert w._inference_ready() is False
    (tmp_path / "status.json").write_text(json.dumps({"state": "loading_model"}))
    monkeypatch.setitem(w._STATE, "inference_proc", _Proc(None))
    assert w._inference_ready() is False


def test_generate_without_inference_process_is_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(w, "LOGS_DIR", str(tmp_path))
    monkeypatch.setitem(w._STATE, "inference_proc", None)
    with pytest.raises(w.TaskFailed) as exc:
        w._run_generate(w.Task("job-x", "generate"), {"seed": 1})
    assert exc.value.code == "not_ready"


# -- 3.1: CUDA 12.8 toolkit provisioning --------------------------------------------------------

class _ToolkitTask:
    def __init__(self, *, mamba_ok: bool, apt_ok: bool, nvcc: str = "Cuda compilation tools, release 12.8, V12.8.93") -> None:
        self.mamba_ok, self.apt_ok, self.nvcc = mamba_ok, apt_ok, nvcc
        self.commands: list[list[str]] = []
        self.lines: list[str] = []

    def log(self, msg):
        self.lines.append(msg)

    def run(self, cmd, **kwargs):
        self.commands.append(list(cmd))
        joined = " ".join(cmd)
        if "create" in cmd and not self.mamba_ok:
            raise w.TaskFailed("command_failed", "CUDA 12.8 (micromamba) failed (exit 1): conda-forge unreachable", "x")
        if cmd[:2] == ["apt-get", "install"] and not self.apt_ok:
            raise w.TaskFailed("command_failed", "CUDA 12.8 (apt) failed (exit 100): E: Unable to locate package", "x")
        return joined

    def run_and_read(self, cmd, **kwargs):
        self.run(cmd, **kwargs)
        if cmd[-1] == "--version":
            return self.nvcc
        return "cuda-nvcc-12-8:\n  Candidate: 12.8.93-1\n"


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(w, "TOOLS_DIR", str(tmp_path / "tools"))
    monkeypatch.setattr(w, "CUDA_PREFIX", str(tmp_path / "cuda12"))
    monkeypatch.setattr(w, "_fetch_micromamba", lambda: str(tmp_path / "tools" / "bin" / "micromamba"))
    monkeypatch.setattr(w, "_download", lambda url, dest, timeout=120: Path(dest).write_bytes(b"deb"))


def test_toolkit_prefers_micromamba(no_network, tmp_path: Path) -> None:
    for d in ("include", "lib", "lib/stubs"):
        (tmp_path / "cuda12" / "targets" / "x86_64-linux" / d).mkdir(parents=True, exist_ok=True)
    task = _ToolkitTask(mamba_ok=True, apt_ok=True)
    cuda_home, extra = w._ensure_cuda_toolkit(task)
    assert cuda_home == str(tmp_path / "cuda12")
    target = tmp_path / "cuda12/targets/x86_64-linux"
    assert extra == {"CPATH": str(target / "include"), "LIBRARY_PATH": f"{target / 'lib'}:{target / 'lib/stubs'}"}
    assert not any(c[0] == "apt-get" for c in task.commands)
    create = next(c for c in task.commands if "create" in c)
    assert "cuda-version=12.8" in create and create[create.index("-p") + 1] == str(tmp_path / "cuda12")


def test_toolkit_falls_back_to_apt(no_network) -> None:
    task = _ToolkitTask(mamba_ok=False, apt_ok=True)
    cuda_home, extra = w._ensure_cuda_toolkit(task)
    assert (cuda_home, extra) == ("/usr/local/cuda-12.8", {})
    assert any(c[:2] == ["apt-get", "install"] for c in task.commands)
    assert any("micromamba" in line and "failed" in line for line in task.lines)


def test_toolkit_both_fail_is_actionable(no_network) -> None:
    with pytest.raises(w.TaskFailed) as exc:
        w._ensure_cuda_toolkit(_ToolkitTask(mamba_ok=False, apt_ok=False))
    assert exc.value.code == "cuda_toolkit_unavailable"
    assert "conda-forge unreachable" in exc.value.message and "Unable to locate package" in exc.value.message
    assert "TRELLIS2_CACHE_REPO" in exc.value.next_action


def test_toolkit_rejects_wrong_nvcc(no_network) -> None:
    with pytest.raises(w.TaskFailed) as exc:
        w._ensure_cuda_toolkit(_ToolkitTask(mamba_ok=True, apt_ok=True, nvcc="release 13.0, V13.0.48"))
    assert exc.value.code == "cuda_toolkit_unavailable"  # both providers yield the wrong version


def test_toolkit_helpers() -> None:
    assert w.ubuntu_repo_id('NAME="Ubuntu"\nVERSION_ID="24.04"\n') == "ubuntu2404"
    assert w.ubuntu_repo_id('NAME="Debian"\nVERSION_ID="12"\n') is None
    assert w.nvcc_release("Cuda compilation tools, release 12.8, V12.8.93") == "12.8"
    env = w._build_env({"arch": "8.9"}, "/v/bin/python", "/m/cuda12", base={"PATH": "/usr/bin"}, extra={"CPATH": "/m/inc"})
    assert env["CPATH"] == "/m/inc" and env["CUDA_HOME"] == "/m/cuda12"


def test_toolkit_is_only_needed_on_a_cache_miss() -> None:
    import inspect

    setup = inspect.getsource(w._run_setup)
    miss_branch = setup[setup.index("    else:\n        task.set_phase(\"installing_cuda_toolkit\")"):]
    hit_branch = setup[setup.index("    if manifest:\n        attn ="):setup.index("    else:\n        task.set_phase(\"installing_cuda_toolkit\")")]
    assert "_ensure_cuda_toolkit" in miss_branch and "_ensure_cuda_toolkit" not in hit_branch
    assert "_build_extensions" not in hit_branch


# -- regression (full verification run 1): nvidia-smi output read through the real Task -----

def test_gpu_info_through_the_real_task_path(task, monkeypatch: pytest.MonkeyPatch) -> None:
    # The first L4 run failed with "no_gpu" although nvidia-smi printed the GPU, because the
    # command's own "$ ..." log line was parsed as its output.
    monkeypatch.setattr(w, "NVIDIA_SMI_QUERY", [sys.executable, "-c", "print('8.9, NVIDIA L4, 23034')"])
    assert w._gpu_info(task) == {"arch": "8.9", "sm": "89", "gpu_name": "NVIDIA L4", "vram_gb": 22.5}


def test_run_and_read_returns_only_the_command_output(task) -> None:
    task.log("earlier line, error: unrelated")
    out = task.run_and_read([sys.executable, "-c", "print('hello'); print('world')"], timeout=60)
    assert out.splitlines() == ["hello", "world"]


def test_parse_nvidia_smi_skips_noise_lines() -> None:
    assert w.parse_nvidia_smi("16:59:16 $ nvidia-smi --query-gpu=compute_cap,name,memory.total\n8.9, NVIDIA L4, 23034\n")["sm"] == "89"


# -- regression (full verification run 2): "ld: cannot find -lcuda" -------------------------

def test_toolkit_env_includes_driver_stubs(tmp_path: Path) -> None:
    home = tmp_path / "cuda12"
    for d in ("targets/x86_64-linux/include", "targets/x86_64-linux/lib/stubs", "lib/stubs"):
        (home / d).mkdir(parents=True)
    extra = w.toolkit_build_env(str(home))
    libs = extra["LIBRARY_PATH"].split(":")
    assert str(home / "targets/x86_64-linux/lib") in libs
    assert str(home / "targets/x86_64-linux/lib/stubs") in libs and str(home / "lib/stubs") in libs
    apt_home = tmp_path / "cuda-12.8"
    (apt_home / "lib64/stubs").mkdir(parents=True)
    assert w.toolkit_build_env(str(apt_home)) == {"LIBRARY_PATH": str(apt_home / "lib64/stubs")}
    assert "cuda-driver-dev" in w.MAMBA_CUDA_PACKAGES and "cuda-driver-dev-12-8" in w.APT_CUDA_PACKAGES


def test_build_env_prepends_search_paths_instead_of_overwriting() -> None:
    # Colab's kernel sets LIBRARY_PATH=/usr/local/cuda/lib64/stubs; dropping it broke -lcuda.
    env = w._build_env(
        {"arch": "8.9"}, "/v/bin/python", "/m/cuda12",
        base={"PATH": "/usr/bin", "LIBRARY_PATH": "/usr/local/cuda/lib64/stubs"},
        extra={"LIBRARY_PATH": "/m/cuda12/lib/stubs", "CPATH": "/m/inc"},
    )
    assert env["LIBRARY_PATH"] == "/m/cuda12/lib/stubs:/usr/local/cuda/lib64/stubs"
    assert env["CPATH"] == "/m/inc"


def test_linker_errors_are_extracted() -> None:
    text = (
        "  /usr/bin/ld: cannot find -lcuda: No such file or directory\n"
        "  collect2: error: ld returned 1 exit status\n"
    )
    assert w.extract_error_lines(text)[0] == "/usr/bin/ld: cannot find -lcuda: No such file or directory"
