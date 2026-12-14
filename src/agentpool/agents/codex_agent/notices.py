"""Codex warnings and errors that are shown to the user as ``NoticeEvent``."""

from typing import TYPE_CHECKING

from codexed.models import (
    ConfigWarningMessage,
    DeprecationNoticeMessage,
    ErrorMessage,
    GuardianWarningMessage,
    HookCompletedMessage,
    McpServerStartupStatusUpdatedNotification,
    ModelReroutedMessage,
    WarningMessage,
)

from agentpool.agents.events import NoticeEvent


if TYPE_CHECKING:
    from codexed.models import CodexEvent


def event_notice(event: CodexEvent) -> NoticeEvent | None:  # noqa: PLR0911
    """Notice for a Codex event (None if there is nothing to tell the user)."""
    match event:
        case WarningMessage(params=data):
            return NoticeEvent(title=data.message, severity="warning")
        case GuardianWarningMessage(params=data):
            return NoticeEvent(title=data.message, severity="warning")
        case ConfigWarningMessage(params=data):
            detail = " ".join(p for p in (data.details, data.path and f"({data.path})") if p)
            return NoticeEvent(title=data.summary, severity="warning", description=detail or None)
        case DeprecationNoticeMessage(params=data):
            return NoticeEvent(title=data.summary, description=data.details)
        case ModelReroutedMessage(params=data):
            return NoticeEvent(
                title=f"Switched from {data.from_model} to {data.to_model}",
                severity="warning",
                description=data.reason,
            )
        case McpServerStartupStatusUpdatedNotification(params=data) if data.status == "failed":
            return NoticeEvent(
                title=f"MCP server {data.name} failed to start",
                severity="warning",
                description=data.error,
            )
        case HookCompletedMessage(params=data) if data.run.status in ("failed", "blocked"):
            output = "\n".join(entry.text for entry in data.run.entries if entry.text)
            return NoticeEvent(
                title=f"Hook {data.run.event_name} {data.run.status}",
                severity="warning",
                description=data.run.status_message or output or None,
            )
        # One that ends the turn is the turn's error (see CodexStreamedResponse.turn_error)
        case ErrorMessage(params=data) if data.will_retry:
            return NoticeEvent(
                title=data.error.message,
                severity="warning",
                description=data.error.additional_details,
            )
        case _:
            return None


def notice_thread(event: CodexEvent) -> str | None:
    """The thread a notice is about (None: not about one)."""
    match event:
        case (
            WarningMessage(params=data)
            | GuardianWarningMessage(params=data)
            | ModelReroutedMessage(params=data)
            | McpServerStartupStatusUpdatedNotification(params=data)
            | HookCompletedMessage(params=data)
        ):
            return data.thread_id
        case _:
            return None
