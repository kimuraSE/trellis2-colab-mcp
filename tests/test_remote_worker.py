"""VM-side worker: watchdog decisions, cache keys, scrubbing and the entry protocol.

The worker's top level is stdlib-only, so it can be imported and tested anywhere.
"""

from __future__ import annotations

import ast
import json
from importlib import resources

import pytest

from tests.conftest import FAKE_TOKEN
from trellis2_colab_mcp.remote import trellis2_mcp_worker as w

T0 = 1_000_000.0
IDLE = 20 * 60


@pytest.mark.parametrize(
    ("hb", "now", "alive", "fire"),
    [
        ({"state": "idle", "updated_at": T0, "idle_timeout_s": IDLE}, T0 + IDLE - 1, True, False),
        ({"state": "idle", "updated_at": T0, "idle_timeout_s": IDLE}, T0 + IDLE + 1, True, True),
        ({"state": "busy", "updated_at": T0, "busy_deadline": T0 + 3600}, T0 + 3000, True, False),
        ({"state": "busy", "updated_at": T0, "busy_deadline": T0 + 3600}, T0 + 3601, True, True),
        ({"state": "busy", "updated_at": T0, "busy_deadline": T0 + 9999, "idle_timeout_s": IDLE}, T0 + IDLE + 1, False, True),
        ({"state": "shutdown", "updated_at": T0}, T0, True, True),
        (None, T0 + IDLE - 5, True, False),  # no heartbeat yet: counted from watchdog start
        (None, T0 + IDLE + 5, True, True),
        ({"state": "idle", "updated_at": "garbage"}, T0 + IDLE + 5, True, True),
    ],
)
def test_watchdog_decision(hb, now, alive, fire) -> None:
    decided, reason = w.watchdog_decision(hb, now, IDLE, started_at=T0, kernel_alive=alive)
    assert decided is fire, reason


def test_watchdog_uses_heartbeat_timeout_over_default() -> None:
    hb = {"state": "idle", "updated_at": T0, "idle_timeout_s": 300}
    assert w.watchdog_decision(hb, T0 + 301, 3600, T0)[0] is True


def test_cache_key_comes_from_the_pinned_stack_only() -> None:
    # colab-pinned-runtime 4.1: the key cannot see Colab's preinstalled torch at all.
    assert w.cache_key("89", "main") == "v2/py312-torch2.8.0-cu128-sm89/main"
    assert w.cache_key("80", "feature/x y") == "v2/py312-torch2.8.0-cu128-sm80/feature_x_y"
    import inspect

    assert list(inspect.signature(w.cache_key).parameters) == ["sm", "ref", "stack"]


def test_parse_nvidia_smi() -> None:
    assert w.parse_nvidia_smi("8.9, NVIDIA L4, 23034\n") == {"arch": "8.9", "sm": "89", "gpu_name": "NVIDIA L4", "vram_gb": 22.5}
    assert w.parse_nvidia_smi("8.0, NVIDIA A100-SXM4-40GB, 40960")["sm"] == "80"
    assert w.parse_nvidia_smi("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver") is None
    assert w.parse_nvidia_smi("") is None


def test_scrub_removes_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "plain-secret-value-123")
    assert w.scrub(f"a {FAKE_TOKEN} b plain-secret-value-123") == "a hf_*** b ***"


def test_entry_protocol_for_unknown_task(capsys: pytest.CaptureFixture[str]) -> None:
    w.entry("poll", json.dumps({"task_id": "nope", "offset": 0}))
    line = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith(w.MARKER)][-1]
    payload = json.loads(line[len(w.MARKER):])
    assert payload == {"ok": True, "found": False, "ready": False}

    w.entry("explode")
    line = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith(w.MARKER)][-1]
    assert json.loads(line[len(w.MARKER):])["ok"] is False

    w.entry("begin_generate", json.dumps({"job_id": "../../etc/passwd"}))
    line = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith(w.MARKER)][-1]
    assert "bad job id" in json.loads(line[len(w.MARKER):])["error"]


def test_worker_never_loads_rmbg_and_has_stdlib_only_top_level() -> None:
    source = resources.files("trellis2_colab_mcp.remote").joinpath("trellis2_mcp_worker.py").read_text()
    tree = ast.parse(source)
    top_imports = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            top_imports.add(node.module.split(".")[0])
    assert top_imports <= {
        "__future__", "argparse", "glob", "json", "os", "re", "shutil", "subprocess", "sys",
        "tarfile", "threading", "time", "traceback", "urllib", "uuid", "typing",
    }
    assert "drive.mount" not in source and "drivemount" not in source
    # RMBG-2.0 may only appear in comments/messages explaining why it is disabled.
    assert "rembg_module.BiRefNet = _DisabledRembg" in source
    assert "from_pretrained(\"briaai" not in source


# -- build failure diagnostics (colab-cuda13-compat, task 1.1) ----------------------------

PIP_FAILURE = """\
Building wheels for collected packages: cumesh
  Building wheel for cumesh (pyproject.toml): started
  error: subprocess-exited-with-error
  × Building wheel for cumesh (pyproject.toml) did not run successfully.
[3/12] /usr/local/cuda/bin/nvcc -c src/clean_up.cu -o clean_up.o
src/clean_up.cu(250): error: expected a declaration
src/clean_up.cu(253): error: incomplete type is not allowed
src/clean_up.cu(253): error: incomplete type is not allowed
ninja: build stopped: subcommand failed.
  note: This error originates from a subprocess, and is likely not a problem with pip.
  ERROR: Failed building wheel for cumesh
Failed to build cumesh
ERROR: Failed to build one or more wheels
"""


def test_extract_error_lines_skips_pip_boilerplate_and_duplicates() -> None:
    assert w.extract_error_lines(PIP_FAILURE) == [
        "src/clean_up.cu(250): error: expected a declaration",
        "src/clean_up.cu(253): error: incomplete type is not allowed",
    ]


def test_extract_error_lines_caps_count_and_length() -> None:
    text = "\n".join(f"a.cu({i}): error: problem number {i} " + "x" * 400 for i in range(50))
    lines = w.extract_error_lines(text)
    assert len(lines) == w.MAX_ERROR_LINES
    assert all(len(line) <= w.MAX_ERROR_LINE_CHARS for line in lines)
    message = w.failure_message("CuMesh build", "exit 1", text * 20)
    assert len(message) <= w.MAX_ERROR_MESSAGE_CHARS


def test_failure_message_masks_tokens_and_detects_oom() -> None:
    text = f"fatal error: cannot open {FAKE_TOKEN}.h\ng++: fatal error: Killed signal terminated program cc1plus\n"
    message = w.failure_message("CuMesh build", "exit 1", text)
    assert FAKE_TOKEN not in message and "hf_***" in message
    assert "likely out of memory" in message
    assert w.failure_message("x", "exit 2", "nothing useful here").endswith("no compiler error lines were found in its output")


def test_extract_error_lines_catches_linker_and_nvcc_errors() -> None:
    text = "nvcc fatal   : Unsupported gpu architecture 'compute_50'\nfoo.o: undefined reference to `bar'\n"
    assert len(w.extract_error_lines(text)) == 2


def test_task_run_reports_error_lines_of_the_failed_command(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setattr(w, "LOGS_DIR", str(tmp_path))
    task = w.Task("job-test", "setup")
    task.log("earlier step: error: this belongs to a previous command")
    script = (
        "import sys\n"
        "print('  error: subprocess-exited-with-error')\n"
        "print('src/clean_up.cu(250): error: expected a declaration')\n"
        "sys.exit(1)\n"
    )
    with pytest.raises(w.TaskFailed) as exc:
        task.run([sys.executable, "-c", script], timeout=60, label="CuMesh build")
    message = exc.value.message
    assert message.startswith("CuMesh build failed (exit 1): ")
    assert "src/clean_up.cu(250): error: expected a declaration" in message
    assert "previous command" not in message  # only this command's output is scanned
    assert "subprocess-exited-with-error" not in message
    assert "clean_up.cu(250)" in (tmp_path / "job-test.log").read_text()  # full output stays in the log

    task.run([sys.executable, "-c", "print('fine')"], timeout=60)  # success raises nothing


def test_task_run_timeout_is_reported(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setattr(w, "LOGS_DIR", str(tmp_path))
    task = w.Task("job-timeout", "setup")
    with pytest.raises(w.TaskFailed) as exc:
        task.run([sys.executable, "-c", "import time; print('a.cu(1): error: slow', flush=True); time.sleep(30)"], timeout=1, label="slow build")
    assert exc.value.code == "command_timeout"
    assert "slow build failed (timed out after 1s)" in exc.value.message
    assert "a.cu(1): error: slow" in exc.value.message


def test_wheel_builds_are_verbose() -> None:
    cmd = w._wheel_command(VENV_PY)
    assert "-v" in cmd and cmd[0] == VENV_PY


# -- attention backend selection (colab-cuda13-compat, tasks 2.1 / 2.2) -------------------

@pytest.mark.parametrize(
    ("flash", "xformers", "expected"),
    [(True, True, "flash_attn"), (True, False, "flash_attn"), (False, True, "xformers"), (False, False, None)],
)
def test_choose_attention_backend(flash, xformers, expected) -> None:
    assert w.choose_attention_backend(flash, xformers) == expected


class _FakeAttnTask:
    """Simulates pip / import results on the VM without running anything."""

    def __init__(self, wheels_dir, *, prebuilt_flash: bool, xformers_computes: bool) -> None:
        self.wheels_dir = wheels_dir
        self.prebuilt_flash = prebuilt_flash
        self.xformers_computes = xformers_computes
        self.commands: list[tuple[list[str], float, dict | None]] = []
        self.lines: list[str] = []

    def log(self, msg: str) -> None:
        self.lines.append(msg)

    def run(self, cmd, *, timeout, env=None, cwd=None, label=None) -> None:
        self.commands.append((list(cmd), timeout, env))
        joined = " ".join(cmd)
        if "wheel" in cmd and cmd[-1].startswith("flash-attn"):
            # Without a prebuilt wheel, SKIP_CUDA_BUILD yields a CUDA-less stub wheel.
            (self.wheels_dir / "flash_attn-2.8.3-cp313-cp313-linux_x86_64.whl").write_bytes(b"stub")
        elif "wheel" in cmd and cmd[-1].startswith("xformers"):
            (self.wheels_dir / "xformers-0.0.36-py3-none-any.whl").write_bytes(b"pure")
        elif "flash_attn_varlen_func" in joined and not self.prebuilt_flash:
            raise w.TaskFailed("command_failed", "flash_attn attention op check failed (exit 1): ModuleNotFoundError: flash_attn_2_cuda", "x")
        elif "memory_efficient_attention" in joined and not self.xformers_computes:
            # e.g. xformers 0.0.36 without mslk: imports fine, fails when the op is used
            raise w.TaskFailed("command_failed", "xformers attention op check failed (exit 1): AttributeError: mslk could not be imported", "x")


ENV = {"torch": "2.14.1+cu130", "cuda": "13.0", "python": "3.13"}
VENV_PY = "/content/trellis2_mcp/venv/bin/python"


def test_prepare_attention_uses_prebuilt_flash_attn_when_available(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(w, "WHEELS_DIR", str(tmp_path))
    task = _FakeAttnTask(tmp_path, prebuilt_flash=True, xformers_computes=True)
    assert w._prepare_attention(task, {"PATH": "/bin"}, ENV, VENV_PY) == "flash_attn"
    flash_cmd = next(c for c in task.commands if c[0][-1].startswith("flash-attn"))
    assert flash_cmd[0][-1] == "flash-attn==2.8.3" and flash_cmd[0][0] == VENV_PY
    assert flash_cmd[2]["FLASH_ATTENTION_SKIP_CUDA_BUILD"] == "TRUE"  # source builds disabled
    assert flash_cmd[1] <= 600
    assert not any(c[0][-1].startswith("xformers") for c in task.commands)
    assert list(tmp_path.glob("flash_attn-*.whl"))  # kept for the cache


def test_prepare_attention_falls_back_to_xformers_without_compiling(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(w, "WHEELS_DIR", str(tmp_path))
    task = _FakeAttnTask(tmp_path, prebuilt_flash=False, xformers_computes=True)
    assert w._prepare_attention(task, {}, ENV, VENV_PY) == "xformers"
    assert any(c[0][-1] == "xformers==0.0.32.post2" for c in task.commands)  # torch 2.8 build, no mslk
    assert not list(tmp_path.glob("flash_attn-*.whl")), "the CUDA-less stub must not be installed or cached"
    assert list(tmp_path.glob("xformers-*.whl"))
    wheel_steps = [c for c in task.commands if "wheel" in c[0]]
    assert wheel_steps and all(c[1] <= 900 for c in wheel_steps), "no long-running (source build) step may be started"
    assert any("pip" in c[0] and "uninstall" in c[0] for c in task.commands)


def test_prepare_attention_fails_with_actionable_error(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(w, "WHEELS_DIR", str(tmp_path))
    task = _FakeAttnTask(tmp_path, prebuilt_flash=False, xformers_computes=False)
    with pytest.raises(w.TaskFailed) as exc:
        w._prepare_attention(task, {}, ENV, VENV_PY)
    assert exc.value.code == "attention_unavailable"
    assert "torch 2.14.1+cu130 / CUDA 13.0 / Python 3.13" in exc.value.message
    assert exc.value.next_action


def test_verify_runtime_uses_a_real_gpu_attention_op() -> None:
    # colab-pinned-runtime 6.1: importing is not enough, the op itself must run.
    seen: list[list[str]] = []

    class _T:
        def __init__(self, fail_on: str | None = None) -> None:
            self.fail_on = fail_on

        def run(self, cmd, **kwargs):
            seen.append(cmd)
            if self.fail_on and self.fail_on in cmd[-1]:
                raise w.TaskFailed("command_failed", "op failed", "x")

        def log(self, msg):
            pass

    w._verify_runtime(_T(), "xformers", VENV_PY)
    assert "cumesh" in seen[-2][-1] and seen[-2][0] == VENV_PY  # extension imports in the venv
    assert "BlockDiagonalMask" in seen[-1][-1] and "memory_efficient_attention" in seen[-1][-1]
    w._verify_runtime(_T(), "flash_attn", VENV_PY)
    assert "flash_attn_varlen_func" in seen[-1][-1]
    with pytest.raises(w.TaskFailed) as exc:
        w._verify_runtime(_T(fail_on="memory_efficient_attention"), "xformers", VENV_PY)
    assert exc.value.code == "attention_unavailable"


# -- extension compatibility patches (colab-cuda13-compat, tasks 3.1 / 3.2) ---------------

PATCH = {
    "id": "cumesh-demo",
    "repo": "CuMesh",
    "path": "src/clean_up.cu",
    "find": "std::tuple<int&, int&, int&> operator()",
    "replace": "::cuda::std::tuple<int&, int&, int&> operator()",
}
SOURCE = "struct int3_decomposer {\n  __host__ __device__ std::tuple<int&, int&, int&> operator()(int3& k) const;\n};\n"


def test_apply_source_patch_is_idempotent_and_skips_when_absent() -> None:
    once, status = w.apply_source_patch(SOURCE, PATCH)
    assert status == "applied"
    assert "::cuda::std::tuple<int&, int&, int&> operator()" in once
    assert once.startswith("/* trellis2-colab-mcp compatibility patch: cumesh-demo */")

    twice, status = w.apply_source_patch(once, PATCH)
    assert (twice, status) == (once, "already applied")

    untouched, status = w.apply_source_patch("int main() {}\n", PATCH)
    assert (untouched, status) == ("int main() {}\n", "not applicable")


def test_patch_marker_uses_hash_comments_for_python() -> None:
    assert w.patch_marker("x", "setup.py").startswith("# ")
    assert w.patch_marker("x", "src/a.cu").startswith("/* ")


class _LogTask:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def log(self, msg: str) -> None:
        self.lines.append(msg)


def test_apply_extension_patches_writes_files_and_logs_outcomes(tmp_path, monkeypatch) -> None:
    (tmp_path / "src").mkdir()
    target = tmp_path / "src" / "clean_up.cu"
    target.write_text(SOURCE)
    missing = dict(PATCH, id="cubvh-demo", path="third_party/cubvh/src/bvh.cu")
    monkeypatch.setattr(w, "EXTENSION_PATCHES", [PATCH, missing])
    task = _LogTask()

    assert w._apply_extension_patches(task, "CuMesh", str(tmp_path)) == {"cumesh-demo": "applied", "cubvh-demo": "not applicable"}
    assert "::cuda::std::tuple" in target.read_text()
    assert w._apply_extension_patches(task, "CuMesh", str(tmp_path))["cumesh-demo"] == "already applied"
    assert any("not applicable" in line for line in task.lines)

    w._apply_extension_patches(task, "FlexGEMM", str(tmp_path))
    assert task.lines[-1] == "FlexGEMM: no compatibility patches defined; building upstream sources unchanged"


# -- task 5.3: C++20 patches derived from verification run 1 ------------------------------
# Excerpts copied verbatim from upstream setup.py files (CuMesh main, FlexGEMM main,
# TRELLIS.2 o-voxel main) as fetched on 2026-12-11.

CUMESH_SETUP = '''if IS_WINDOWS:
    nvcc_flags += [
        "-O3",
        "-std=c++17",
        "--expt-relaxed-constexpr",
        "-Xcompiler=/std:c++17",
    ]
else:
    cxx_flags += [
        "-O3", 
        "-std=c++17"
    ]    
    nvcc_flags += [
        "-O3",
        "-std=c++17"
    ]
'''
FLEXGEMM_SETUP = '''    extra_compile_args = {
        "cxx": ["-O3", "-std=c++17", "-fopenmp", f"-D_GLIBCXX_USE_CXX11_ABI={cxx11_abi}"],
        "nvcc": ["-O3", "-std=c++17"] + cc_flag,
    }
'''
OVOXEL_SETUP = '''            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3","-std=c++17"] + cc_flag,
            }
'''
TORCH_214_ALL_H = "#if !defined(_MSC_VER) && __cplusplus < 202002L\n#error C++20 or later compatible compiler is required to use PyTorch.\n#endif\n"


def test_torch_requires_cxx20_detection() -> None:
    assert w.torch_requires_cxx20(TORCH_214_ALL_H) is True
    assert w.torch_requires_cxx20("#if __cplusplus < 201703L\n#error C++17 or later compatible compiler is required to use PyTorch.\n#endif\n") is False


@pytest.mark.parametrize(
    ("repo", "source"),
    [("CuMesh", CUMESH_SETUP), ("FlexGEMM", FLEXGEMM_SETUP), ("o-voxel", OVOXEL_SETUP)],
)
def test_cxx20_patch_on_real_upstream_setup(tmp_path, repo, source) -> None:
    (tmp_path / "setup.py").write_text(source)
    task = _LogTask()
    outcomes = w._apply_extension_patches(task, repo, str(tmp_path), {"torch_requires_cxx20": True})
    assert list(outcomes.values()) == ["applied"]
    patched = (tmp_path / "setup.py").read_text()
    patch_id = next(iter(outcomes))
    # Exactly: a Python comment marker + every quoted -std=c++17 switched to c++20, nothing else.
    assert patched == f"# trellis2-colab-mcp compatibility patch: {patch_id}\n" + source.replace('"-std=c++17"', '"-std=c++20"')
    if repo == "CuMesh":
        assert '"-Xcompiler=/std:c++17"' in patched  # MSVC-only flags are left alone

    again = w._apply_extension_patches(task, repo, str(tmp_path), {"torch_requires_cxx20": True})
    assert list(again.values()) == ["already applied"]
    assert (tmp_path / "setup.py").read_text() == patched


def test_cxx20_patch_skipped_when_torch_accepts_cxx17(tmp_path) -> None:
    (tmp_path / "setup.py").write_text(CUMESH_SETUP)
    task = _LogTask()
    assert w._apply_extension_patches(task, "CuMesh", str(tmp_path), {"torch_requires_cxx20": False}) == {"cumesh-cxx20": "not needed"}
    assert (tmp_path / "setup.py").read_text() == CUMESH_SETUP
    assert "not needed on this runtime" in task.lines[-1]


# -- task 3.3: transformers pin (verification run 2) --------------------------------------

def test_transformers_is_pinned_below_5() -> None:
    specs = [p for p in w.BASIC_PACKAGES if p.startswith("transformers")]
    assert specs == ["transformers>=4.56,<5"]


def test_kernel_never_installs_into_system_python() -> None:
    # colab-pinned-runtime: Colab's own site-packages stay untouched; everything goes to the venv.
    import inspect

    source = inspect.getsource(w)
    assert "_pip(task, sys.executable" not in source
    setup = inspect.getsource(w._run_setup)
    assert setup.index("_restore_cache(") < setup.index("_create_venv(task)")
    assert setup.index("_create_venv(task)") < setup.index("_install_wheels(task, python)")


# -- colab-pinned-runtime 2.1 / 2.2: pinned stack and venv commands ------------------------

def test_pinned_stack_and_manifest() -> None:
    stack = w.PINNED_STACK
    assert (stack["python"], stack["torch"], stack["torchvision"], stack["cuda"]) == ("3.12", "2.8.0", "0.23.0", "12.8")
    assert stack["torch_index"] == "https://download.pytorch.org/whl/cu128"
    assert (stack["flash_attn"], stack["xformers"]) == ("2.8.3", "0.0.32.post2")
    assert "transformers" + stack["transformers"] in w.BASIC_PACKAGES
    manifest = w.build_manifest("v2/k", {"gpu_name": "NVIDIA L4"}, "flash_attn", "main", "abc123", ["b.whl", "a.whl"])
    assert manifest["schema"] == "v2" and manifest["pinned_stack"] == stack
    assert manifest["wheels"] == ["a.whl", "b.whl"] and manifest["attn_backend"] == "flash_attn"


def test_venv_commands_never_touch_system_site_packages(monkeypatch) -> None:
    monkeypatch.setattr(w, "TOOLS_DIR", "/content/trellis2_mcp/tools")
    monkeypatch.setattr(w, "VENV_DIR", "/content/trellis2_mcp/venv")
    boot = w.uv_bootstrap_command("/usr/bin/python3")
    assert boot[:4] == ["/usr/bin/python3", "-m", "pip", "install"]
    assert boot[boot.index("--target") + 1] == "/content/trellis2_mcp/tools" and boot[-1] == "uv"
    uv = "/content/trellis2_mcp/tools/bin/uv"
    assert w.venv_create_command() == [uv, "venv", "--python", "3.12", "--seed", "/content/trellis2_mcp/venv"]
    torch_cmd = w.torch_install_command()
    assert torch_cmd[:5] == [uv, "pip", "install", "--python", "/content/trellis2_mcp/venv/bin/python"]
    assert "torch==2.8.0" in torch_cmd and "torchvision==0.23.0" in torch_cmd
    assert torch_cmd[-2:] == ["--index-url", "https://download.pytorch.org/whl/cu128"]
    deps = w.deps_install_command("/content/trellis2_mcp/constraints.txt")
    assert deps[deps.index("--python") + 1] == "/content/trellis2_mcp/venv/bin/python"
    assert deps[deps.index("--constraint") + 1] == "/content/trellis2_mcp/constraints.txt"
    assert "torch==2.8.0" in w.constraints_text() and "torchvision==0.23.0" in w.constraints_text()


def test_build_env_puts_toolkit_and_venv_first() -> None:
    env = w._build_env({"arch": "8.9"}, "/v/bin/python", "/usr/local/cuda-12.8", base={"PATH": "/usr/bin", "HF_TOKEN": "x" * 20})
    assert env["CUDA_HOME"] == "/usr/local/cuda-12.8" and env["TORCH_CUDA_ARCH_LIST"] == "8.9"
    assert env["PATH"].split(":")[:2] == ["/usr/local/cuda-12.8/bin", "/v/bin"]
    assert "HF_TOKEN" not in env  # builds never see the token
    no_toolkit = w._build_env({"arch": "8.9"}, "/v/bin/python", None, base={"PATH": "/usr/bin"})
    assert "CUDA_HOME" not in no_toolkit and no_toolkit["PATH"].startswith("/v/bin:")


def test_extract_error_lines_catches_python_exceptions() -> None:
    text = (
        "Traceback (most recent call last):\n"
        '  File "x.py", line 1, in <module>\n'
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n"
        "AttributeError: 'DINOv3ViTModel' object has no attribute 'layer'\n"
    )
    lines = w.extract_error_lines(text)
    assert lines[0].startswith("torch.OutOfMemoryError: CUDA out of memory")
    assert lines[1].startswith("AttributeError:")


def test_venv_gets_build_tools_for_no_build_isolation() -> None:
    # `uv venv --seed` seeds only pip for Python >= 3.12; extension builds need these.
    for tool in ("setuptools>=64", "wheel", "packaging", "psutil", "ninja"):
        assert tool in w.BASIC_PACKAGES
