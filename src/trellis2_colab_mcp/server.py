"""FastMCP stdio server exposing the five trellis2_* tools."""

from __future__ import annotations

import argparse
import atexit
import json
import logging
import os
import signal
import sys
from io import TextIOWrapper
from pathlib import Path
from typing import Annotated, Any, BinaryIO

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.stdio import stdio_server
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel, Field, ValidationError

from trellis2_colab_mcp import SERVER_NAME, __version__
from trellis2_colab_mcp import config as C
from trellis2_colab_mcp.errors import Trellis2Error
from trellis2_colab_mcp.logs import get_logger, quiet_third_party_env, setup_logging
from trellis2_colab_mcp.models import (
    GenerateResult,
    PrepareImageResult,
    StartSessionResult,
    StatusResult,
    StopSessionResult,
)
from trellis2_colab_mcp.security import mask, register_env_secrets, register_secret

log = get_logger("server")

INSTRUCTIONS = """\
Turn local images into .glb 3D models with microsoft/TRELLIS.2-4B on a rented Google Colab GPU.
Typical flow: trellis2_prepare_image (optional, local, free) -> trellis2_start_session (once) ->
poll trellis2_status until session_state=ready -> trellis2_generate (repeat for more images or retakes
with a new seed) -> poll trellis2_status(job_id) -> trellis2_stop_session when done.
The GPU bills compute units while a session exists: ALWAYS call trellis2_stop_session at the end.
All paths must be absolute."""


# ---------------------------------------------------------------------------------------
# Response shaping (<10 KiB, structured errors)
# ---------------------------------------------------------------------------------------

def _payload_size(data: dict[str, Any]) -> int:
    # FastMCP sends structuredContent plus an indented text copy of the same JSON.
    compact = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    pretty = json.dumps(data, ensure_ascii=False, indent=2)
    return len(compact.encode()) + len(pretty.encode())


_FREE_TEXT_KEYS = ("message", "poll_hint", "active_sessions_note")


def fit_response(data: dict[str, Any], limit: int = C.MAX_RESPONSE_BYTES - 512) -> dict[str, Any]:
    """Mask secrets and trim until the whole tool result stays under ~10 KiB.

    Order: shorten free-text fields, then drop extra list items, then drop the oldest
    log lines. Paths and numbers are never altered.
    """
    data = json.loads(mask(json.dumps(data, ensure_ascii=False, default=str)))
    if _payload_size(data) <= limit:
        return data
    for key in _FREE_TEXT_KEYS:
        value = data.get(key)
        if isinstance(value, str) and len(value) > 300:
            data[key] = value[:297] + "..."
    for key in ("failures", "warnings", "managed_sessions", "remaining_sessions"):
        while isinstance(data.get(key), list) and len(data[key]) > 3 and _payload_size(data) > limit:
            data[key].pop()
    tail = data.get("recent_log_tail")
    while isinstance(tail, list) and tail and _payload_size(data) > limit:
        tail.pop(0)
    return data


def _error_result(error: dict[str, Any]) -> CallToolResult:
    body = json.dumps({"error": json.loads(mask(json.dumps(error, default=str)))}, ensure_ascii=False, indent=2)
    return CallToolResult(content=[TextContent(type="text", text=body)], isError=True)


class Trellis2FastMCP(FastMCP):
    """FastMCP that turns every failure into a structured JSON error result."""

    async def call_tool(self, name: str, arguments: dict[str, Any]):  # type: ignore[override]
        try:
            return await super().call_tool(name, arguments)
        except ToolError as exc:
            cause = exc.__cause__
            if isinstance(cause, Trellis2Error):
                return _error_result(cause.to_dict())
            if isinstance(cause, ValidationError):
                problems = "; ".join(
                    f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in cause.errors()[:5]
                )
                return _error_result(
                    {
                        "code": "invalid_arguments",
                        "message": problems or "Invalid arguments.",
                        "next_action": "Fix the listed arguments (see the tool's input schema) and retry.",
                    }
                )
            log.exception("tool %s failed", name)
            return _error_result(
                {
                    "code": "internal_error",
                    "message": mask(str(exc))[:500],
                    "next_action": "Check the server log file; retry, or report the issue.",
                }
            )


mcp = Trellis2FastMCP(SERVER_NAME, instructions=INSTRUCTIONS, log_level="WARNING")

# ---------------------------------------------------------------------------------------
# Service wiring (lazy so `--help` / tests do not touch the filesystem or the network)
# ---------------------------------------------------------------------------------------

_service: Any = None
_service_error: Trellis2Error | None = None


def set_service(service: Any) -> None:
    global _service, _service_error
    _service, _service_error = service, None


def get_service() -> Any:
    global _service, _service_error
    if _service is None:
        if _service_error is not None:
            raise _service_error
        from trellis2_colab_mcp.config import load_settings
        from trellis2_colab_mcp.service import Trellis2Service

        try:
            _service = Trellis2Service(load_settings())
        except Trellis2Error as exc:
            _service_error = exc
            raise
    return _service


async def _call(fn_name: str, model: type[BaseModel], **kwargs: Any) -> Any:
    service = get_service()
    data = await anyio.to_thread.run_sync(lambda: getattr(service, fn_name)(**kwargs))
    return model.model_validate(fit_response(data))


# ---------------------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------------------

PathStr = Annotated[str, Field(min_length=1, max_length=4096)]


@mcp.tool(
    name="trellis2_prepare_image",
    annotations=ToolAnnotations(
        title="Prepare transparent PNG (local, free)",
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=True,
    ),
)
async def trellis2_prepare_image(
    input_path: Annotated[str, Field(min_length=1, max_length=4096, description="Absolute path of the source image (PNG/JPEG/WebP), with or without background, e.g. '/path/to/art/robot.jpg'.")],
    output_path: Annotated[str | None, Field(max_length=4096, description="Absolute path for the RGBA PNG. Default: '<input stem>_rgba.png' next to the input. Must end with .png.")] = None,
    force: Annotated[bool, Field(description="Re-run background removal even if the input already has transparency.")] = False,
) -> PrepareImageResult:
    """Make a background-free RGBA PNG locally (0 compute units, no GPU, no Colab).

    Checks the image's alpha channel: already transparent images are copied as-is
    (engine='passthrough'); otherwise BiRefNet (MIT) runs on onnxruntime CPU. The model
    (~224 MB) downloads once to the local cache on first use. Use this to preview the
    cut-out before spending GPU time; trellis2_generate does it automatically if needed.
    Errors: no_foreground, unreadable_image, path_not_allowed, file_not_found.
    """
    return await _call("prepare_image", PrepareImageResult, input_path=input_path, output_path=output_path, force=force)


@mcp.tool(
    name="trellis2_start_session",
    annotations=ToolAnnotations(
        title="Start Colab GPU session (billable)",
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=True,
    ),
)
async def trellis2_start_session(
    gpu_type: Annotated[str, Field(min_length=2, max_length=8, description="Colab GPU: L4 (default, 24 GB), A100, H100, G4 or T4 (16 GB, may OOM).")] = "L4",
    idle_timeout_minutes: Annotated[int, Field(ge=C.IDLE_TIMEOUT_MIN, le=C.IDLE_TIMEOUT_MAX, description="Auto-release the VM after this many idle minutes (5-60).")] = C.IDLE_TIMEOUT_DEFAULT,
    session_name: Annotated[str | None, Field(max_length=64, description="Optional human-readable label.")] = None,
) -> StartSessionResult:
    """Rent ONE Colab GPU VM and load TRELLIS.2-4B on it (asynchronous, billable).

    Returns immediately with session_id + job_id; poll trellis2_status(job_id=...) until
    session_state='ready' (~1-10 min, longer on the first source build). If a session is
    already starting/running, no new VM is created and status='already_running' is returned.
    Before renting, HF_TOKEN and DINOv3 (gated) access are verified locally (0 CU).
    An on-VM watchdog releases the VM after idle_timeout_minutes without work.
    You can queue trellis2_generate calls while the session is still starting.
    """
    return await _call(
        "start_session",
        StartSessionResult,
        gpu_type=gpu_type,
        idle_timeout_minutes=idle_timeout_minutes,
        session_name=session_name,
    )


@mcp.tool(
    name="trellis2_generate",
    annotations=ToolAnnotations(
        title="Generate .glb from image (async)",
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=False,
        openWorldHint=True,
    ),
)
async def trellis2_generate(
    session_id: Annotated[str, Field(min_length=1, max_length=128, description="Session id from trellis2_start_session.")],
    image_path: Annotated[str, Field(min_length=1, max_length=4096, description="Absolute path of the input image (transparent or not; background is removed locally if needed).")],
    output_path: Annotated[str, Field(min_length=1, max_length=4096, description="Absolute path where the .glb will be saved (must end with .glb).")],
    seed: Annotated[int | None, Field(ge=0, le=C.SEED_MAX, description="Random seed. Omit for a random one (reported back); change it for a retake.")] = None,
    texture_size: Annotated[int, Field(ge=C.TEXTURE_SIZE_MIN, le=C.TEXTURE_SIZE_MAX, description="Baked texture resolution in pixels, 512-4096 (powers of two recommended).")] = C.TEXTURE_SIZE_DEFAULT,
    target_faces: Annotated[int, Field(ge=C.TARGET_FACES_MIN, le=C.TARGET_FACES_MAX, description="Simplification target passed to TRELLIS.2's decimation (approximate triangle count), 5000-1000000.")] = C.TARGET_FACES_DEFAULT,
    overwrite: Annotated[bool, Field(description="Allow replacing an existing output_path. False = fail fast if it exists.")] = False,
    keep_prepared_image: Annotated[bool, Field(description="Keep the locally generated '<stem>_rgba.png' next to the input.")] = True,
) -> GenerateResult:
    """Queue image -> 3D (.glb) generation on a running session (asynchronous).

    Validates inputs, then returns job_id immediately. The job removes the background
    locally if needed, uploads the RGBA image, runs TRELLIS.2 on the VM, exports a GLB
    (PBR textures) and downloads it to output_path. Jobs on a session run one at a time
    (FIFO). Poll trellis2_status(job_id=...) every 15-20 s; result has output_path,
    file_size_bytes, vertices, triangles and the seed. For a retake, call again with a
    different seed / texture_size / target_faces and a new output_path (or overwrite=true).
    """
    return await _call(
        "generate",
        GenerateResult,
        session_id=session_id,
        image_path=image_path,
        output_path=output_path,
        seed=seed,
        texture_size=texture_size,
        target_faces=target_faces,
        overwrite=overwrite,
        keep_prepared_image=keep_prepared_image,
    )


@mcp.tool(
    name="trellis2_status",
    annotations=ToolAnnotations(
        title="Session / job status and CU balance",
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=True,
    ),
)
async def trellis2_status(
    session_id: Annotated[str | None, Field(max_length=128, description="Session to inspect. Default: the current session.")] = None,
    job_id: Annotated[str | None, Field(max_length=64, description="Job to inspect. Default: the latest job of the session.")] = None,
) -> StatusResult:
    """Report session state, job phase/progress, results, recent logs and Colab usage.

    With no arguments it reports the current session and its latest job. Shows
    leftover sessions from earlier server runs as 'orphaned' (stop them with
    trellis2_stop_session). active_sessions_count counts every Colab session on the
    account; cu_balance is the compute-unit balance when Colab reports it.
    """
    return await _call("status", StatusResult, session_id=session_id, job_id=job_id)


@mcp.tool(
    name="trellis2_stop_session",
    annotations=ToolAnnotations(
        title="Stop Colab session(s) and verify 0 active",
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=True,
        openWorldHint=True,
    ),
)
async def trellis2_stop_session(
    session_id: Annotated[str | None, Field(max_length=128, description="Session to stop. Default: the current managed session (or orphaned leftovers).")] = None,
    stop_all: Annotated[bool, Field(description="Stop EVERY active Colab session on the account, including ones not created by this server.")] = False,
) -> StopSessionResult:
    """Release Colab VM(s): in-VM runtime.unassign(), `colab stop`, then verify with `colab sessions`.

    Queued jobs of the stopped session are cancelled. Returns verified_zero_sessions=true
    only when Colab reports no active session at all. Call this when you are done; it is
    safe to call repeatedly. stop_all=true also stops sessions you started manually.
    """
    return await _call("stop_session", StopSessionResult, session_id=session_id, stop_all=stop_all)


# ---------------------------------------------------------------------------------------
# stdio plumbing
# ---------------------------------------------------------------------------------------

def reserve_stdout_for_protocol() -> BinaryIO:
    """Keep the real stdout exclusively for JSON-RPC.

    fd 1 is duplicated for the protocol, then fd 1 is pointed at stderr and
    ``sys.stdout`` is replaced by ``sys.stderr``. Stray ``print()`` calls, native
    library output and inherited child-process output can therefore never corrupt
    the stdio transport.
    """
    sys.stdout.flush()
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(protocol_fd, "wb", buffering=0)


async def _serve(protocol_out: BinaryIO) -> None:
    stdout = anyio.wrap_file(TextIOWrapper(protocol_out, encoding="utf-8", write_through=True))
    async with stdio_server(stdout=stdout) as (read_stream, write_stream):
        server = mcp._mcp_server  # FastMCP.run_stdio_async does the same with the default stdout
        await server.run(read_stream, write_stream, server.create_initialization_options())


def _install_exit_hooks() -> None:
    def cleanup(reason: str) -> None:
        if _service is not None:
            _service.shutdown(reason)

    atexit.register(cleanup, "atexit")

    exit_signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)

    def handler(signum: int, _frame: Any) -> None:
        # Ignore repeated signals so a second SIGTERM cannot abort the VM release half-way
        # (service.shutdown is bounded in time, so this cannot hang forever).
        for sig in exit_signals:
            try:
                signal.signal(sig, signal.SIG_IGN)
            except (ValueError, OSError):
                pass
        name = signal.Signals(signum).name
        log.warning("Received %s, releasing managed Colab sessions before exit.", name)
        try:
            cleanup(name)
        finally:
            # Hard exit: a plain SystemExit would wait for the thread blocked on reading
            # stdin, while some MCP launchers keep stdin open until we
            # exit -> both sides would wait forever.
            logging.shutdown()
            os._exit(128 + signum)

    for sig in exit_signals:
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):  # not in main thread / unsupported
            pass


def _bootstrap_logging() -> None:
    from trellis2_colab_mcp.config import load_settings

    try:
        settings = load_settings()
        logs_dir = settings.logs_dir
    except Trellis2Error:
        from platformdirs import user_cache_dir

        logs_dir = Path(user_cache_dir(C.APP_NAME, appauthor=False)) / "logs"
    setup_logging(logs_dir)


def run_stdio() -> None:
    quiet_third_party_env()
    protocol_out = reserve_stdout_for_protocol()
    register_env_secrets()
    _bootstrap_logging()
    try:
        get_service()  # load persisted state early so leftovers are visible immediately
    except Trellis2Error as exc:
        log.error("Configuration problem: %s (%s)", exc.message, exc.next_action)
    _install_exit_hooks()
    log.info("trellis2-colab-mcp %s ready on stdio", __version__)
    anyio.run(_serve, protocol_out)


def doctor() -> int:
    """Human-oriented prerequisite check (stdout is fine here: not in MCP mode)."""
    import subprocess

    from trellis2_colab_mcp.birefnet import BiRefNetRemover
    from trellis2_colab_mcp.config import load_settings
    from trellis2_colab_mcp.security import scrubbed_env

    quiet_third_party_env()
    register_env_secrets()
    report: dict[str, Any] = {"version": __version__, "python": sys.version.split()[0]}
    try:
        s = load_settings()
        register_secret(s.hf_token)
    except Trellis2Error as exc:
        report["config_error"] = exc.to_dict()
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
        return 1
    report.update(
        {
            "hf_token_set": bool(s.hf_token),
            "hf_token_source": s.hf_token_source,
            "colab_cli": s.colab_cli,
            "local_cache_dir": str(s.local_cache_dir),
            "allowed_dir": str(s.allowed_dir) if s.allowed_dir else None,
            "cache_repo_configured": bool(s.cache_repo),
            "cache_auto_upload": s.cache_auto_upload,
            "birefnet_model": s.birefnet_model,
            "birefnet_cached": BiRefNetRemover(s.models_dir, s.birefnet_model).model_path.is_file(),
        }
    )
    ok = bool(s.hf_token and s.colab_cli)
    if s.colab_cli:
        try:
            out = subprocess.run(  # noqa: S603
                [s.colab_cli, "sessions"], capture_output=True, text=True, timeout=120,
                stdin=subprocess.DEVNULL, env=scrubbed_env(), shell=False,
            )
            report["colab_sessions_exit"] = out.returncode
            report["colab_sessions"] = mask(out.stdout.strip())[-1500:]
            ok = ok and out.returncode == 0
        except Exception as exc:
            report["colab_sessions_error"] = type(exc).__name__
            ok = False
    if s.hf_token:
        from trellis2_colab_mcp.service import hf_preflight

        try:
            warnings = hf_preflight(s.hf_token, auto_upload=s.cache_auto_upload)
            report["hf_access"] = "ok (token valid, DINOv3 access granted)" if not warnings else warnings
        except Trellis2Error as exc:
            report["hf_access"] = exc.to_dict()
            ok = False
    report["ready"] = ok
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="trellis2-colab-mcp",
        description="MCP server (stdio): image -> .glb with microsoft/TRELLIS.2-4B on a Google Colab GPU. "
        "Run without arguments from an MCP client. Configuration is read from environment variables "
        "(HF_TOKEN, TRELLIS2_CACHE_REPO, TRELLIS2_CACHE_AUTO_UPLOAD, TRELLIS2_COLAB_CLI, "
        "TRELLIS2_LOCAL_CACHE_DIR, TRELLIS2_ALLOWED_DIR, ...).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--doctor", action="store_true", help="check prerequisites (colab CLI login, HF token, DINOv3 access) and exit")
    args = parser.parse_args(argv)
    if args.doctor:
        sys.exit(doctor())
    run_stdio()


if __name__ == "__main__":
    main()
