"""Secret masking, path jail, subprocess hygiene and response size limits."""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import FAKE_TOKEN, make_image
from trellis2_colab_mcp.colab_backend import ColabBackend
from trellis2_colab_mcp.colab_cli import CliResult, ColabCli
from trellis2_colab_mcp.config import load_settings
from trellis2_colab_mcp.errors import Trellis2Error
from trellis2_colab_mcp.logs import JobLog
from trellis2_colab_mcp.security import MaskingFilter, PathPolicy, mask, register_secret, scrubbed_env
from trellis2_colab_mcp.server import _error_result, fit_response


def test_mask_registered_and_pattern_secrets() -> None:
    custom = "SuperSecretValue-1234567"
    register_secret(custom)
    text = f"token={FAKE_TOKEN} other={custom} header: Authorization: Bearer abcdefghijklmnop12345 ya29.a0AfB_abcdefghijk"
    masked = mask(text)
    assert FAKE_TOKEN not in masked and custom not in masked
    assert "abcdefghijklmnop12345" not in masked
    assert "ya29.a0AfB_abcdefghijk" not in masked
    assert masked.startswith("token=") and "***" in masked.split()[0]


def test_logging_filter_masks_args_and_tracebacks() -> None:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(MaskingFilter())
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger = logging.getLogger("t2-mask-test")
    logger.addHandler(handler)
    logger.propagate = False
    try:
        logger.warning("using token %s", FAKE_TOKEN)
        try:
            raise RuntimeError(f"failed with {FAKE_TOKEN}")
        except RuntimeError:
            logger.exception("boom")
    finally:
        logger.removeHandler(handler)
    output = stream.getvalue()
    assert FAKE_TOKEN not in output
    assert output.count("***") >= 2


def test_joblog_masks_and_is_private(tmp_path: Path) -> None:
    joblog = JobLog(tmp_path / "logs" / "job.log")
    joblog.write(f"pip says {FAKE_TOKEN}\nsecond line")
    content = (tmp_path / "logs" / "job.log").read_text()
    assert FAKE_TOKEN not in content and "pip says ***" in content.replace("hf_***", "***")
    assert oct((tmp_path / "logs" / "job.log").stat().st_mode & 0o777) == oct(0o600)
    assert len(joblog.tail()) == 2


def test_error_results_are_masked_json() -> None:
    result = _error_result({"code": "x", "message": f"leak {FAKE_TOKEN}", "next_action": "retry"})
    assert result.isError
    text = result.content[0].text
    assert FAKE_TOKEN not in text
    assert json.loads(text)["error"]["code"] == "x"


def test_fit_response_keeps_payload_under_10_kib() -> None:
    data = {"job_id": "j", "recent_log_tail": ["x" * 239] * 200, "message": "m" * 5000, "failures": ["f" * 200] * 50}
    fitted = fit_response(data)
    compact = json.dumps(fitted, separators=(",", ":"))
    pretty = json.dumps(fitted, indent=2)
    assert len(compact.encode()) + len(pretty.encode()) < 10_240
    assert fitted["recent_log_tail"] and fitted["job_id"] == "j"


# -- path jail ---------------------------------------------------------------------------

def test_allowed_dir_boundary(tmp_path: Path) -> None:
    jail = tmp_path / "jail"
    outside = tmp_path / "outside"
    jail.mkdir()
    outside.mkdir()
    policy = PathPolicy(jail)
    inside_img = make_image(jail / "ok.png", transparent=True)
    outside_img = make_image(outside / "no.png", transparent=True)

    assert policy.input_image(str(inside_img)) == inside_img.resolve()
    for attempt in (str(outside_img), str(jail / ".." / "outside" / "no.png")):
        with pytest.raises(Trellis2Error) as exc:
            policy.input_image(attempt)
        assert exc.value.code == "path_not_allowed"

    link = jail / "escape.png"
    link.symlink_to(outside_img)
    with pytest.raises(Trellis2Error) as exc:
        policy.input_image(str(link))
    assert exc.value.code == "path_not_allowed"

    with pytest.raises(Trellis2Error) as exc:
        policy.output_file(str(outside / "x.glb"), suffix=".glb", what="output_path")
    assert exc.value.code == "path_not_allowed"
    assert policy.output_file(str(jail / "sub" / "x.glb"), suffix=".glb", what="output_path") == (jail / "sub" / "x.glb").resolve()

    with pytest.raises(Trellis2Error):
        policy.input_image("bad\x00path.png")


def test_allowed_dir_applies_to_tools(make_service, env, tmp_path: Path) -> None:
    jail = tmp_path / "jail"
    jail.mkdir()
    settings = load_settings({**env, "TRELLIS2_ALLOWED_DIR": str(jail)})
    svc = make_service(settings_override=settings)
    outside = make_image(tmp_path / "elsewhere" / "a.png", transparent=True)
    with pytest.raises(Trellis2Error) as exc:
        svc.prepare_image(str(outside), None, False)
    assert exc.value.code == "path_not_allowed"
    inside = make_image(jail / "a.png", transparent=True)
    with pytest.raises(Trellis2Error) as exc:
        svc.prepare_image(str(inside), str(tmp_path / "escape.png"), False)
    assert exc.value.code == "path_not_allowed"
    assert svc.prepare_image(str(inside), None, False)["prepared_path"].startswith(str(jail.resolve()))


def test_invalid_config_is_actionable(tmp_path: Path) -> None:
    iso = {"HF_HOME": str(tmp_path / "hf")}  # never read the developer's real token file
    with pytest.raises(Trellis2Error) as exc:
        load_settings({**iso, "TRELLIS2_CACHE_REPO": "not a repo id"})
    assert exc.value.code == "invalid_config"
    with pytest.raises(Trellis2Error) as exc:
        load_settings({**iso, "TRELLIS2_ALLOWED_DIR": str(tmp_path / "missing")})
    assert exc.value.code == "invalid_config"
    with pytest.raises(Trellis2Error):
        load_settings({**iso, "TRELLIS2_CACHE_AUTO_UPLOAD": "maybe"})
    s = load_settings({**iso, "TRELLIS2_CACHE_REPO": "someone/cache-repo", "TRELLIS2_CACHE_AUTO_UPLOAD": "TRUE"})
    assert s.cache_repo == "someone/cache-repo" and s.cache_auto_upload is True


def test_hf_token_falls_back_to_hf_login_cache(tmp_path: Path) -> None:
    hf_home = tmp_path / "hf"
    hf_home.mkdir()
    cached = "hf_" + "Cached9" * 6
    (hf_home / "token").write_text(cached + "\n")

    s = load_settings({"HF_HOME": str(hf_home)})
    assert (s.hf_token, s.hf_token_source) == (cached, "hf_login")

    s = load_settings({"HF_HOME": str(hf_home), "HF_TOKEN": FAKE_TOKEN})
    assert (s.hf_token, s.hf_token_source) == (FAKE_TOKEN, "env")  # explicit env var wins

    s = load_settings({"HF_TOKEN_PATH": str(hf_home / "token")})
    assert s.hf_token == cached

    s = load_settings({"HF_HOME": str(tmp_path / "empty")})
    assert s.hf_token is None and s.hf_token_source is None
    with pytest.raises(Trellis2Error) as exc:
        s.require_hf_token()
    assert exc.value.code == "missing_hf_token" and "hf auth login" in exc.value.next_action


def test_cached_token_is_masked_by_the_service(make_service, env, tmp_path: Path) -> None:
    hf_home = tmp_path / "hf"
    hf_home.mkdir()
    cached = "Opaque-cached-token-value-42"  # does not match the hf_ pattern: exact registration needed
    (hf_home / "token").write_text(cached)
    no_env = {k: v for k, v in env.items() if k != "HF_TOKEN"}
    make_service(settings_override=load_settings({**no_env, "HF_HOME": str(hf_home)}))
    assert cached not in mask(f"oops {cached}")


# -- subprocess hygiene ------------------------------------------------------------------

def test_colab_cli_never_uses_shell_or_leaks_token(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HF_TOKEN", FAKE_TOKEN)
    monkeypatch.setenv("TRELLIS2_CACHE_REPO", "someone/cache")
    seen: dict[str, Any] = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"], seen["kwargs"] = cmd, kwargs
        return subprocess.CompletedProcess(cmd, 0, stdout=f"echo {FAKE_TOKEN}", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    cli = ColabCli("/opt/bin/colab", auth="adc")
    result = cli.run(["exec", "-s", "trellis2-abc"], timeout=5, input_text="print('hi')")
    assert seen["cmd"] == ["/opt/bin/colab", "--auth=adc", "exec", "-s", "trellis2-abc"]
    assert seen["kwargs"]["shell"] is False
    assert seen["kwargs"]["input"] == "print('hi')"
    env = seen["kwargs"]["env"]
    assert "HF_TOKEN" not in env and "TRELLIS2_CACHE_REPO" not in env
    assert FAKE_TOKEN not in " ".join(seen["cmd"])
    assert FAKE_TOKEN not in result.stdout  # captured output is masked

    cli.run(["sessions"], timeout=5)
    assert seen["kwargs"]["stdin"] == subprocess.DEVNULL  # never inherit the MCP stdio pipe


def test_scrubbed_env_drops_secrets() -> None:
    env = scrubbed_env({"HF_TOKEN": FAKE_TOKEN, "HUGGING_FACE_HUB_TOKEN": "x" * 20, "TRELLIS2_X": "1", "PATH": "/bin"})
    assert env == {"PATH": "/bin"}


class _RecordingCli:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []
        self.uploaded: dict[str, bytes] = {}

    def upload(self, name: str, local: str, remote: str, joblog) -> None:
        self.calls.append(("upload", [name, local, remote]))
        self.uploaded[remote] = Path(local).read_bytes()
        assert oct(os.stat(local).st_mode & 0o777) == oct(0o600)

    def exec_code(self, name: str, code: str, joblog, timeout: float = 120) -> CliResult:
        self.calls.append(("exec", [name, code]))
        return CliResult(0, '[colab] noise\n@@T2W@@{"ok": true, "task_id": "job-1"}\n', "")


def test_token_travels_as_uploaded_file_only(tmp_path: Path) -> None:
    cli = _RecordingCli()
    backend = ColabBackend(cli, tmp_path / "tmp")  # type: ignore[arg-type]
    backend.bootstrap("trellis2-abc", {"idle_timeout_s": 600}, FAKE_TOKEN, "job-1", JobLog(tmp_path / "j.log"))

    assert cli.uploaded["/content/trellis2_mcp_token"] == FAKE_TOKEN.encode()
    for remote, content in cli.uploaded.items():
        if remote != "/content/trellis2_mcp_token":
            assert FAKE_TOKEN.encode() not in content, remote
    for _kind, args in cli.calls:
        assert FAKE_TOKEN not in " ".join(args)  # never in argv or in code sent to the kernel
    assert b"def watchdog_decision" in cli.uploaded["/content/trellis2_mcp_worker.py"]
    assert list((tmp_path / "tmp").iterdir()) == [], "local temp copies (token!) must be deleted"


# -- colab-cuda13-compat task 4.2: first exec on a fresh VM -------------------------------

class _FlakyCli(_RecordingCli):
    def __init__(self, failures: list) -> None:
        super().__init__()
        self.failures = list(failures)
        self.exec_timeouts: list[float] = []

    def exec_code(self, name: str, code: str, joblog, timeout: float = 120) -> CliResult:
        self.exec_timeouts.append(timeout)
        if self.failures:
            raise self.failures.pop(0)
        return super().exec_code(name, code, joblog, timeout)


def _timeout() -> Trellis2Error:
    return Trellis2Error("colab_timeout", "`colab exec` did not finish within 300s.", "retry")


def test_begin_setup_retries_once_after_a_timeout(tmp_path: Path) -> None:
    from trellis2_colab_mcp.colab_backend import BOOTSTRAP_EXEC_TIMEOUT_S

    cli = _FlakyCli([_timeout()])
    joblog = JobLog(tmp_path / "j.log")
    ColabBackend(cli, tmp_path / "tmp").bootstrap("trellis2-abc", {}, FAKE_TOKEN, "job-1", joblog)  # type: ignore[arg-type]
    assert cli.exec_timeouts == [BOOTSTRAP_EXEC_TIMEOUT_S, BOOTSTRAP_EXEC_TIMEOUT_S] == [300, 300]
    assert "retrying once" in (tmp_path / "j.log").read_text()


def test_begin_setup_gives_up_after_two_timeouts(tmp_path: Path) -> None:
    cli = _FlakyCli([_timeout(), _timeout()])
    with pytest.raises(Trellis2Error) as exc:
        ColabBackend(cli, tmp_path / "tmp").bootstrap("trellis2-abc", {}, FAKE_TOKEN, "job-1", JobLog(tmp_path / "j.log"))  # type: ignore[arg-type]
    assert exc.value.code == "colab_timeout"
    assert len(cli.exec_timeouts) == 2


def test_begin_setup_does_not_retry_other_errors(tmp_path: Path) -> None:
    from trellis2_colab_mcp.errors import SessionLostError

    cli = _FlakyCli([SessionLostError("trellis2-abc", "gone")])
    with pytest.raises(SessionLostError):
        ColabBackend(cli, tmp_path / "tmp").bootstrap("trellis2-abc", {}, FAKE_TOKEN, "job-1", JobLog(tmp_path / "j.log"))  # type: ignore[arg-type]
    assert len(cli.exec_timeouts) == 1
    assert list((tmp_path / "tmp").iterdir()) == [], "temp copies (token) are still deleted"
