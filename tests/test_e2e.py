"""Real Google Colab smoke test. CONSUMES COMPUTE UNITS. Manual only:

    TRELLIS2_E2E_IMAGE=/abs/path/image.png HF_TOKEN=... uv run pytest -m e2e -s

It starts one session (TRELLIS2_E2E_GPU, default L4), generates one .glb into a
temporary directory, stops the session and asserts that 0 sessions remain.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from trellis2_colab_mcp.config import load_settings
from trellis2_colab_mcp.service import Trellis2Service

pytestmark = pytest.mark.e2e


def _wait(svc: Trellis2Service, job_id: str, timeout: float) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = svc.status(None, job_id)
        if status["job_state"] in ("succeeded", "failed"):
            return status
        time.sleep(20)
    raise AssertionError(f"timeout waiting for {job_id}")


def test_real_colab_roundtrip(tmp_path: Path) -> None:
    image = os.environ.get("TRELLIS2_E2E_IMAGE")
    if not image or not os.environ.get("HF_TOKEN"):
        pytest.skip("set TRELLIS2_E2E_IMAGE and HF_TOKEN to run the billable E2E test")
    svc = Trellis2Service(load_settings())
    try:
        started = svc.start_session(os.environ.get("TRELLIS2_E2E_GPU", "L4"), 10, "e2e")
        assert started["status"] == "starting", started
        setup = _wait(svc, started["job_id"], 110 * 60)
        assert setup["job_state"] == "succeeded", setup
        out = tmp_path / "e2e.glb"
        job = svc.generate(started["session_id"], image, str(out), 42, 1024, 50000, False, False)
        result = _wait(svc, job["job_id"], 45 * 60)
        assert result["job_state"] == "succeeded", result
        assert out.read_bytes()[:4] == b"glTF"
    finally:
        stopped = svc.stop_session(None, False)
        svc.shutdown("e2e end")
    assert stopped["verified_zero_sessions"] is True, stopped
