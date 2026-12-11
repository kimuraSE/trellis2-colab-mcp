"""Pydantic output models (they become each tool's outputSchema).

Integers are constrained with ranges only; no integer field ever uses Literal/enum
(some Gemini-based MCP clients reject integer enums with HTTP 400).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Out(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PrepareImageResult(_Out):
    prepared_path: str = Field(description="Absolute path of the RGBA PNG to feed into trellis2_generate.")
    was_already_transparent: bool = Field(description="True when the input already had a usable alpha channel.")
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    foreground_ratio: float = Field(ge=0, le=1, description="Fraction of pixels that belong to the subject.")
    engine: str = Field(description="'birefnet-onnx' when inference ran, 'passthrough' when skipped.")
    model: str | None = Field(default=None, description="Background-removal model variant used, if any.")
    elapsed_seconds: float = Field(ge=0)
    message: str


class StartSessionResult(_Out):
    session_id: str
    session_name: str
    job_id: str | None = Field(description="Setup job id; poll it with trellis2_status.")
    status: Literal["starting", "already_running"]
    session_state: str
    gpu_type: str
    idle_timeout_minutes: int = Field(ge=5, le=60)
    warnings: list[str] = Field(default_factory=list)
    poll_hint: str
    message: str


class GenerateResult(_Out):
    job_id: str
    session_id: str
    status: Literal["queued", "running"]
    queue_position: int = Field(ge=0, description="0 = runs next / now.")
    prepared_image_path: str | None = Field(
        description="RGBA PNG that will be uploaded (null when a temporary file is used and discarded)."
    )
    will_remove_background: bool
    effective_params: dict[str, int] = Field(description="Final seed, texture_size and target_faces used for this job.")
    output_path: str
    poll_hint: str
    message: str


class StatusResult(_Out):
    active_sessions_count: int | None = Field(
        description="Active Colab sessions on the account (all of them, from `colab sessions`); null if unknown."
    )
    active_sessions_note: str | None = None
    managed_sessions: list[dict[str, Any]] = Field(
        default_factory=list, description="Known sessions (session_id, state, gpu_type, label), newest first."
    )
    session_id: str | None = None
    session_state: str = Field(description="none|starting|ready|failed|stopping|stopped|lost|orphaned")
    session_error: dict[str, Any] | None = None
    session_info: dict[str, Any] | None = None
    idle_shutdown_in_seconds: int | None = Field(default=None, description="Seconds until idle auto-stop, if idle.")
    job_id: str | None = None
    job_kind: str | None = None
    job_state: Literal["queued", "running", "succeeded", "failed"] | None = None
    phase: str | None = Field(default=None, description="e.g. allocating_vm, restoring_cache, loading_model, inferring, exporting_glb, downloading")
    elapsed_seconds: float | None = None
    result: dict[str, Any] | None = Field(
        default=None,
        description="On success: output_path, file_size_bytes, vertices, triangles, seed, prepared_image_path (generate jobs).",
    )
    error: dict[str, Any] | None = None
    recent_log_tail: list[str] = Field(default_factory=list, description="Last log lines (masked, max 20).")
    log_file: str | None = Field(default=None, description="Full local log file for this job.")
    cu_balance: float | None = Field(default=None, description="Colab compute-unit balance, if available.")
    cu_usage_rate_per_hour: float | None = None
    poll_hint: str | None = None


class StopSessionResult(_Out):
    stopped_session_ids: list[str]
    remaining_active_sessions: int | None = Field(description="Active Colab sessions after stopping; null if unknown.")
    remaining_sessions: list[dict[str, str]] = Field(
        default_factory=list, description="Still-active Colab sessions (name, endpoint, hardware)."
    )
    verified_zero_sessions: bool = Field(description="True only if `colab sessions` confirmed 0 active sessions.")
    cu_balance: float | None = None
    failures: list[str] = Field(default_factory=list)
    message: str
