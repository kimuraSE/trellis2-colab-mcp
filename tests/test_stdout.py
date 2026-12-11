"""stdout must carry JSON-RPC only: no logs, no prints, no library noise."""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

from tests.conftest import FAKE_TOKEN, make_image

ROOT = Path(__file__).resolve().parents[1]


def _child_env(tmp_path: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("TRELLIS2_") and k != "HF_TOKEN"}
    env.update(
        {
            "HF_TOKEN": FAKE_TOKEN,
            "TRELLIS2_LOCAL_CACHE_DIR": str(tmp_path / "cache"),
            "TRELLIS2_COLAB_CLI": str(tmp_path / "no-colab-here"),
            "PYTHONUNBUFFERED": "1",
        }
    )
    return env


class _Client:
    def __init__(self, proc: subprocess.Popen[bytes]) -> None:
        self.proc = proc
        self.lines: list[bytes] = []
        self._buffer = b""

    def send(self, message: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(message) + "\n").encode())
        self.proc.stdin.flush()

    def wait_for(self, msg_id: int, timeout: float = 60.0) -> dict[str, Any]:
        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        deadline = time.time() + timeout
        while time.time() < deadline:
            ready, _, _ = select.select([fd], [], [], 0.5)
            if not ready:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            self._buffer += chunk
            while b"\n" in self._buffer:
                line, self._buffer = self._buffer.split(b"\n", 1)
                self.lines.append(line)
                data = json.loads(line)
                if data.get("id") == msg_id:
                    return data
        raise AssertionError(f"no response for id {msg_id}; stdout so far: {self.lines!r}")


def test_stdio_stream_is_pure_jsonrpc(tmp_path: Path) -> None:
    image = make_image(tmp_path / "cut.png", transparent=True)
    proc = subprocess.Popen(
        [sys.executable, "-m", "trellis2_colab_mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_child_env(tmp_path),
        cwd=str(tmp_path),
    )
    client = _Client(proc)
    try:
        client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "pytest", "version": "0"}}})
        init = client.wait_for(1)
        assert init["result"]["serverInfo"]["name"] == "trellis2_mcp"
        client.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        client.send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert len(client.wait_for(2)["result"]["tools"]) == 5

        client.send({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "trellis2_prepare_image", "arguments": {"input_path": str(image)}}})
        ok = client.wait_for(3)["result"]
        assert ok["isError"] is False and ok["structuredContent"]["engine"] == "passthrough"

        client.send({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "trellis2_prepare_image", "arguments": {"input_path": "/definitely/missing.png"}}})
        err = client.wait_for(4)["result"]
        assert err["isError"] is True
        assert json.loads(err["content"][0]["text"])["error"]["code"] == "file_not_found"

        client.send({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "trellis2_status", "arguments": {}}})
        status = client.wait_for(5)["result"]
        assert status["structuredContent"]["session_state"] == "none"
        for response in (ok, err, status):
            assert len(json.dumps(response).encode()) < 10_240
    finally:
        assert proc.stdin is not None
        proc.stdin.close()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise
    rest_out = proc.stdout.read() if proc.stdout else b""
    stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    assert proc.returncode == 0, stderr
    for line in client.lines + [ln for ln in rest_out.split(b"\n") if ln.strip()]:
        message = json.loads(line)  # every stdout line must be JSON-RPC
        assert message.get("jsonrpc") == "2.0"
    everything = b"\n".join(client.lines).decode() + rest_out.decode() + stderr
    assert FAKE_TOKEN not in everything


def test_stdout_guard_redirects_prints_and_native_writes(tmp_path: Path) -> None:
    script = textwrap.dedent(
        """
        import os, sys
        from trellis2_colab_mcp.server import reserve_stdout_for_protocol
        proto = reserve_stdout_for_protocol()
        print("python print noise")
        os.write(1, b"native fd1 noise\\n")
        sys.__stdout__.write("dunder stdout noise\\n"); sys.__stdout__.flush()
        import subprocess
        subprocess.run([sys.executable, "-c", "print('child noise')"])
        proto.write(b'{"jsonrpc":"2.0","id":1,"result":{}}\\n')
        """
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, timeout=60, cwd=str(ROOT))
    assert proc.returncode == 0, proc.stderr.decode()
    assert proc.stdout.decode().splitlines() == ['{"jsonrpc":"2.0","id":1,"result":{}}']
    noise = proc.stderr.decode()
    for marker in ("python print noise", "native fd1 noise", "dunder stdout noise", "child noise"):
        assert marker in noise


def test_help_and_version_do_not_start_server() -> None:
    proc = subprocess.run([sys.executable, "-m", "trellis2_colab_mcp", "--version"], capture_output=True, timeout=60)
    assert proc.returncode == 0 and proc.stdout.decode().startswith("trellis2-colab-mcp ")
    proc = subprocess.run([sys.executable, "-m", "trellis2_colab_mcp", "--help"], capture_output=True, timeout=60)
    assert proc.returncode == 0 and "--doctor" in proc.stdout.decode()


def test_sigterm_exits_even_while_stdin_stays_open(tmp_path: Path) -> None:
    """Some MCP launchers send SIGTERM but keep our stdin open.

    The server must still exit promptly instead of waiting for stdin EOF.
    """
    import signal

    proc = subprocess.Popen(
        [sys.executable, "-m", "trellis2_colab_mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_child_env(tmp_path),
        cwd=str(tmp_path),
    )
    client = _Client(proc)
    try:
        client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "pytest", "version": "0"}}})
        client.wait_for(1)
        client.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        client.send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        client.wait_for(2)
        proc.send_signal(signal.SIGTERM)  # stdin deliberately left open
        assert proc.wait(timeout=15) == 128 + signal.SIGTERM
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if proc.stdin:
            proc.stdin.close()
