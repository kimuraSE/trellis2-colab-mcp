"""Parsing of `colab` CLI output and the local<->VM snippet protocol."""

from __future__ import annotations

import ast

import pytest

from trellis2_colab_mcp.colab_backend import build_snippet, parse_marker
from trellis2_colab_mcp.colab_cli import CliResult, parse_sessions, parse_usage, session_lost

SESSIONS = """\
[colab] Pruned 1 stale local session(s).
[trellis2-1a2b3c4d] gpu-l4-s-abc123 | Hardware: L4 | Shape: Standard | Variant: GPU
[?] gpu-t4-s-zzz999 | Hardware: T4 | Shape: High-RAM | Variant: GPU
"""


def test_parse_sessions() -> None:
    sessions = parse_sessions(SESSIONS)
    assert [(s.name, s.endpoint, s.hardware) for s in sessions] == [
        ("trellis2-1a2b3c4d", "gpu-l4-s-abc123", "L4"),
        ("?", "gpu-t4-s-zzz999", "T4"),
    ]
    assert sessions[1].shape == "High-RAM"
    assert parse_sessions("[colab] No active sessions found on server.") == []


def test_parse_usage() -> None:
    usage = parse_usage("Current balance: 87.25 compute units\nUsage rate: 1.71/hr\nActive assignments: 1\n")
    assert usage is not None
    assert (usage.balance, usage.rate_per_hour, usage.active_assignments) == (87.25, 1.71, 1)
    assert parse_usage("[colab] Warning: failed") is None


def test_session_lost_detection() -> None:
    assert session_lost(CliResult(1, "[colab] Session 'trellis2-x' appears to be lost (404/401). Cleaning up.", ""))
    assert session_lost(CliResult(1, "[colab] Session 'trellis2-x' not found.", ""))
    assert not session_lost(CliResult(1, "[colab] Download failed: 404 file not found", ""))


def test_snippet_is_safe_python_with_fixed_actions() -> None:
    nasty = {"task_id": "x'); import os; os.system('rm -rf /'); ('", "offset": 3}
    code = build_snippet("poll", nasty)
    tree = ast.parse(code)  # must stay syntactically valid
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "entry"]
    assert len(calls) == 1
    args = [a.value for a in calls[0].args]  # both arguments are plain string literals
    assert args[0] == "poll" and isinstance(args[1], str)
    assert "os.system" not in [getattr(n, "attr", None) for n in ast.walk(tree)]
    with pytest.raises(ValueError):
        build_snippet("rm_rf", {})


def test_parse_marker_takes_last_valid_payload() -> None:
    out = "noise\n[ATTENTION] Using backend: flash_attn\n@@T2W@@{bad json\n@@T2W@@{\"ok\": true, \"found\": false}\n"
    assert parse_marker(out) == {"ok": True, "found": False}
    assert parse_marker("nothing here") is None


def test_poll_uses_the_longer_timeout() -> None:
    from trellis2_colab_mcp.colab_backend import POLL_TIMEOUT_S, ColabBackend
    from trellis2_colab_mcp.colab_cli import CliResult

    seen = {}

    class _Cli:
        def exec_code(self, name, code, joblog, timeout=120):
            seen["timeout"] = timeout
            return CliResult(0, '@@T2W@@{"ok": true, "found": false}', "")

    ColabBackend(_Cli(), None).poll("trellis2-x", "job-1", 0, None)  # type: ignore[arg-type]
    assert seen["timeout"] == POLL_TIMEOUT_S == 180
