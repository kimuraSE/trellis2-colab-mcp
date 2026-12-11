"""Error type carrying an actionable message for MCP clients."""

from __future__ import annotations

from typing import Any


class Trellis2Error(Exception):
    """An expected failure with a stable code and a concrete next step for the user.

    ``message`` and ``next_action`` must never contain secrets; they are masked again
    before leaving the process, but callers should not rely on that.
    """

    def __init__(
        self,
        code: str,
        message: str,
        next_action: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.next_action = next_action
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "next_action": self.next_action,
        }
        if self.details:
            data["details"] = self.details
        return data


class SessionLostError(Trellis2Error):
    """The Colab VM behind a session no longer exists (watchdog, quota or manual stop)."""

    def __init__(self, session_id: str, detail: str = "") -> None:
        super().__init__(
            "session_lost",
            f"Colab session '{session_id}' is no longer reachable"
            + (f" ({detail})" if detail else "")
            + ". It was probably released by the idle watchdog, a Colab limit, or a manual stop.",
            "Call trellis2_start_session to allocate a fresh VM, then resubmit the job.",
        )
