"""Event stream events.

Unified event system using ToolCallProgressEvent for all tool-related progress updates.
Rich content (terminals, diffs, locations) is conveyed through the items field.

## UI Content vs Agent Return Values (ACP Protocol)

Tools can control what the UI displays separately from what the agent receives:

- Emit `tool_call_progress` with content items for UI display
- Return raw/structured data for the agent
- Session layer populates `content` (for UI) and `raw_output` (for agent) separately

Use `replace_content=True` for streaming/final content that should replace previous state.
If no content is emitted, the return value is automatically converted for UI (fallback).
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, Literal

import pydantic
from pydantic_ai import (
    FinalResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent as PyAIPartDeltaEvent,
    PartEndEvent,
    PartStartEvent as PyAIPartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
)
from pydantic_ai.usage import RequestUsage

from agentpool.utils.time_utils import get_now


if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime
    from decimal import Decimal

    from pydantic_ai.messages import FinishReason

    from agentpool.agents.quota import QuotaExceeded
    from agentpool.messaging import ChatMessage
    from agentpool.tools.base import ToolKind
    from agentpool.turns import Turn
    from agentpool.utils.todos import PlanEntry


SubAgentType = Literal["agent", "team_parallel", "team_sequential"]
# Lifecycle events (aligned with AG-UI protocol)
CompactionTrigger = Literal["auto", "manual"]
CompactionPhase = Literal["starting", "completed", "failed"]
NoticeSeverity = Literal["info", "warning", "error"]
ToolCallStatus = Literal["pending", "in_progress", "completed", "failed"]


class PartStartEvent(PyAIPartStartEvent):
    """Part start event."""

    @classmethod
    def thinking(cls, index: int, content: str) -> PartStartEvent:
        return cls(index=index, part=ThinkingPart(content=content))

    @classmethod
    def text(cls, index: int, content: str) -> PartStartEvent:
        return cls(index=index, part=TextPart(content=content))

    @classmethod
    def tool_call(
        cls, index: int, tool_name: str, args: str | dict[str, Any], tool_call_id: str
    ) -> PartStartEvent:
        part = ToolCallPart(tool_name=tool_name, args=args, tool_call_id=tool_call_id)
        return cls(index=index, part=part)


class PartDeltaEvent(PyAIPartDeltaEvent):
    """Part start event."""

    @classmethod
    def thinking(cls, index: int, content: str) -> PartDeltaEvent:
        return cls(index=index, delta=ThinkingPartDelta(content_delta=content))

    @classmethod
    def text(cls, index: int, content: str) -> PartDeltaEvent:
        return cls(index=index, delta=TextPartDelta(content_delta=content))

    @classmethod
    def tool_call(cls, index: int, content: str, tool_call_id: str) -> PartDeltaEvent:
        delta = ToolCallPartDelta(args_delta=content, tool_call_id=tool_call_id)
        return cls(index=index, delta=delta)


@dataclass(kw_only=True)
class RunStartedEvent:
    """Signals the start of an agent run."""

    session_id: str
    """ID of the session."""
    run_id: str
    """ID of the agent run (unique per request/response cycle)."""
    agent_name: str | None = None
    """Name of the agent starting the run."""
    event_kind: Literal["run_started"] = "run_started"
    """Event type identifier."""


@dataclass(kw_only=True)
class RunErrorEvent:
    """Signals an error during an agent run."""

    message: str
    """Error message."""
    code: str | None = None
    """Error code."""
    run_id: str | None = None
    """ID of the agent run that failed."""
    agent_name: str | None = None
    """Name of the agent that errored."""
    quota_exceeded: QuotaExceeded | None = None
    """Set when a quota limit stopped the run: which one and when it resets."""
    event_kind: Literal["run_error"] = "run_error"
    """Event type identifier."""


# Unified tool call content models (dataclass versions of ACP schema models)


@dataclass(kw_only=True)
class TerminalContentItem:
    """Embed a terminal for live output display."""

    type: Literal["terminal"] = "terminal"
    """Content type identifier."""
    terminal_id: str
    """The ID of the terminal being embedded."""


@dataclass(kw_only=True)
class ProcessSignal:
    """What happened to the process behind a terminal (for protocols showing terminals).

    One of: a start (``command``), a chunk of output (``output``), an exit
    (``exit_code`` or ``killed``).
    """

    terminal_id: str
    """The terminal (process) this is about."""
    command: str | None = None
    """The command, when the process started."""
    output: str | None = None
    """Output: appended since the last signal, or all of it with ``snapshot``."""
    snapshot: bool = False
    """Whether ``output`` is all output so far (replacing what was shown)."""
    exit_code: int | None = None
    """Exit code, when the process exited."""
    killed: bool = False
    """Whether the process was killed (exited without a known code)."""

    @property
    def exited(self) -> bool:
        """Whether this signal ends the process."""
        return self.exit_code is not None or self.killed


@dataclass(kw_only=True)
class DiffContentItem:
    """File modification shown as a diff."""

    type: Literal["diff"] = "diff"
    """Content type identifier."""
    path: str
    """The file path being modified."""
    old_text: str | None = None
    """The original content (None for new files)."""
    new_text: str
    """The new content after modification."""


type FileChangeStatus = Literal["added", "deleted", "modified"]
"""What happened to a changed file."""


@dataclass(kw_only=True)
class PatchContentItem:
    """File modification of which only the patch is known, not the file's contents.

    For display only: unlike a :class:`DiffContentItem` it can't be reverted from.
    """

    type: Literal["patch"] = "patch"
    """Content type identifier."""
    path: str
    """The file path being modified."""
    patch: str
    """Unified diff (hunks, with or without file headers); empty if not known."""
    status: FileChangeStatus = "modified"
    """What happened to the file."""


@dataclass(kw_only=True)
class LocationContentItem:
    """A file location being accessed or modified.

    Note: line defaults to 0 (not None) to ensure ACP clients render clickable paths.
    The ACP spec allows None, but some clients (e.g., Claude Code) require the field present.
    """

    type: Literal["location"] = "location"
    """Content type identifier."""
    path: str
    """The file path being accessed or modified."""
    line: int = 0
    """Line number within the file (0 = beginning/unspecified)."""


@dataclass(kw_only=True)
class TextContentItem:
    """Simple text content."""

    type: Literal["text"] = "text"
    """Content type identifier."""
    text: str
    """The text content."""


@dataclass(kw_only=True)
class FileContentItem:
    """File content with metadata for rich display.

    Carries structured data about file content. Formatting (e.g., Zed-style
    code blocks) happens at the ACP layer based on client capabilities.
    """

    type: Literal["file"] = "file"
    """Content type identifier."""
    content: str
    """The file content."""
    path: str
    """The file path."""
    language: str | None = None
    """Language for syntax highlighting (inferred from path if not provided)."""
    start_line: int | None = None
    """Starting line number (1-based) if showing a range."""
    end_line: int | None = None
    """Ending line number (1-based) if showing a range."""


@dataclass(kw_only=True)
class StatsContentItem:
    """How much a search or listing found, for clients that show counts ("grep x (3 matches)").

    Display only: the tool's text result says the same for the model. Servers map it onto
    their protocol where it has a place for counts (OpenCode: ``matches``, ``count``,
    ``truncated`` in the tool metadata) and skip it otherwise (ACP). The latest item of a
    call wins.
    """

    type: Literal["stats"] = "stats"
    """Content type identifier."""
    matches: int | None = None
    """Matching lines (content searches)."""
    files: int | None = None
    """Files (or directory entries) found or listed."""
    truncated: bool = False
    """Whether the result stopped at a limit (there is more than reported)."""


@dataclass(kw_only=True)
class AnswersContentItem:
    """The user's answers to the questions a tool asked (question tool, AskUserQuestion).

    Display only: the tool's text result says the same for the model. Servers map it onto
    their protocol where a question call can show its answers (OpenCode:
    ``metadata.answers``) and skip it otherwise (ACP).
    """

    type: Literal["answers"] = "answers"
    """Content type identifier."""
    answers: list[list[str]]
    """One list per question, in the order asked: the chosen options or own answers
    (empty: unanswered)."""


@dataclass(kw_only=True)
class ProgramCallsContentItem:
    """The tool calls a program made that one tool call runs (OpenCode's Code Mode).

    Display only: the same calls come as text too. Servers map it onto their protocol
    where a call can show the calls inside it (OpenCode: ``metadata.toolCalls``) and skip
    it otherwise (ACP). The latest item of a call wins.
    """

    type: Literal["program_calls"] = "program_calls"
    """Content type identifier."""
    calls: list[dict[str, Any]]
    """The calls in order, as OpenCode's records: ``tool``, ``status`` (``running``,
    ``completed``, ``error`` or ``interrupted``), ``input``, ``metadata``."""


# Union type for all tool call content items
ToolCallContentItem = (
    TerminalContentItem
    | DiffContentItem
    | PatchContentItem
    | LocationContentItem
    | TextContentItem
    | FileContentItem
    | StatsContentItem
    | AnswersContentItem
    | ProgramCallsContentItem
)


@dataclass(kw_only=True)
class StreamCompleteEvent[TContent]:
    """Event indicating streaming is complete with final message."""

    message: ChatMessage[TContent]
    """The final chat message with all metadata."""
    turn: Turn[TContent] | None = None
    """The turn this message ends (set by the turn loop; None from an agent's own stream)."""
    event_kind: Literal["stream_complete"] = "stream_complete"
    """Event type identifier."""


@dataclass(kw_only=True)
class ToolCallStartEvent:
    r"""Event indicating a tool call has started with rich ACP metadata.

    Tool lifecycle contract (all agent types):

    - Every tool call is announced with a ``ToolCallStartEvent`` by the agent when the call
      is issued. Further ``ToolCallStartEvent``\s for the same ``tool_call_id`` (e.g. emitted
      by the tool itself via ``ctx.events.tool_call_start``) update title, kind, locations
      and content of the already started call.
    - ``ToolCallProgressEvent``\s report progress while it runs.
    - Every call ends with exactly one :class:`ToolCallCompleteEvent` (``error`` set on failure).

    pydantic-ai part events (``PartStartEvent`` / ``PartDeltaEvent`` with tool call parts) may
    additionally stream the arguments; consumers don't need ``FunctionToolCallEvent`` /
    ``FunctionToolResultEvent`` to follow the lifecycle.
    """

    tool_call_id: str
    """The ID of the tool call."""
    tool_name: str
    """The name of the tool being called."""
    title: str
    """Human-readable title describing what the tool is doing."""
    kind: ToolKind = "other"
    """Tool kind (read, edit, delete, move, search, execute, think, fetch, other)."""
    content: list[ToolCallContentItem] = field(default_factory=list)
    """Content produced by the tool call."""
    locations: list[LocationContentItem] = field(default_factory=list)
    """File locations affected by this tool call."""
    raw_input: dict[str, Any] = field(default_factory=dict)
    """The raw input parameters sent to the tool."""
    field_meta: dict[str, Any] | None = None
    """Protocol-level metadata passed through to ACP ``_meta``.

    Used for undocumented conventions like display-only terminal lifecycle
    signals (``terminal_info``, ``terminal_output``, ``terminal_exit``).
    See :mod:`aclientp.schema.field_meta` for known conventions.
    """

    event_kind: Literal["tool_call_start"] = "tool_call_start"
    """Event type identifier."""


@dataclass(kw_only=True)
class ToolCallProgressEvent:
    """Unified tool call progress event with rich content support.

    This event carries a title and rich content items (terminals, diffs, locations, text)
    that map directly to ACP tool call notifications.

    Use the classmethod constructors for common patterns:
    - process_started() - Process start with terminal
    - process_output() - Process output update
    - process_exit() - Process completion
    - process_killed() - Process termination
    - process_released() - Process cleanup
    - file_operation() - File read/write/delete
    - file_edit() - File edit with diff
    """

    tool_call_id: str
    """The ID of the tool call."""
    status: ToolCallStatus = "in_progress"
    """Current execution status."""
    title: str | None = None
    """Human-readable title describing the operation."""

    # Rich content items
    items: Sequence[ToolCallContentItem] = field(default_factory=list)
    """Rich content items (terminals, diffs, locations, text)."""
    replace_content: bool = False
    """If True, items replace existing content instead of appending."""

    # Legacy fields for backwards compatibility
    progress: int | None = None
    """The current progress of the tool call."""
    total: int | None = None
    """The total progress of the tool call."""
    message: str | None = None
    """Progress message."""
    tool_name: str | None = None
    """The name of the tool being called."""
    tool_input: dict[str, Any] | None = None
    """The input provided to the tool."""
    field_meta: dict[str, Any] | None = None
    """Protocol-level metadata passed through to ACP ``_meta``.

    Used for undocumented conventions like display-only terminal lifecycle
    signals (``terminal_info``, ``terminal_output``, ``terminal_exit``).
    See :mod:`aclientp.schema.field_meta` for known conventions.
    """
    process: ProcessSignal | None = None
    """The process event behind this progress (``process_*`` constructors)."""

    event_kind: Literal["tool_call_progress"] = "tool_call_progress"
    """Event type identifier."""

    @classmethod
    def process_started(
        cls,
        *,
        tool_call_id: str,
        process_id: str,
        command: str,
        success: bool = True,
        error: str | None = None,
        tool_name: str | None = None,
    ) -> ToolCallProgressEvent:
        """Create event for process start.

        Args:
            tool_call_id: Tool call identifier
            process_id: Process/terminal identifier
            command: Command being executed
            success: Whether process started successfully
            error: Error message if failed
            tool_name: Optional tool name
        """
        status: Literal["in_progress", "failed"] = "in_progress" if success else "failed"
        title = f"Running: {command}" if success else f"Failed to start: {command}"
        if error:
            title = f"{title} - {error}"

        items: list[ToolCallContentItem] = [TerminalContentItem(terminal_id=process_id)]
        if error:
            items.append(TextContentItem(text=f"Error: {error}"))

        return cls(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            status=status,
            title=title,
            items=items,
            process=ProcessSignal(terminal_id=process_id, command=command) if success else None,
        )

    @classmethod
    def process_output(
        cls,
        *,
        tool_call_id: str,
        process_id: str,
        output: str,
        tool_name: str | None = None,
        snapshot: bool = False,
    ) -> ToolCallProgressEvent:
        """Create event for process output.

        Args:
            tool_call_id: Tool call identifier
            process_id: Process/terminal identifier
            output: Process output (new output; all of it with ``snapshot``)
            tool_name: Optional tool name
            snapshot: Whether ``output`` is all output so far
        """
        # The title stays what it was (the command): the output goes to the terminal
        return cls(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            status="in_progress",
            items=[TerminalContentItem(terminal_id=process_id)],
            process=ProcessSignal(terminal_id=process_id, output=output, snapshot=snapshot),
        )

    @classmethod
    def process_exit(
        cls,
        *,
        tool_call_id: str,
        process_id: str,
        exit_code: int,
        final_output: str | None = None,
        tool_name: str | None = None,
    ) -> ToolCallProgressEvent:
        """Create event for process exit.

        Args:
            tool_call_id: Tool call identifier
            process_id: Process/terminal identifier
            exit_code: Process exit code
            final_output: Final process output
            tool_name: Optional tool name
        """
        items: list[ToolCallContentItem] = [TerminalContentItem(terminal_id=process_id)]
        if final_output:
            items.append(TextContentItem(text=final_output))

        # The title stays the command; the exit code goes to the terminal
        return cls(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            status="in_progress",
            items=items,
            process=ProcessSignal(terminal_id=process_id, exit_code=exit_code),
        )

    @classmethod
    def process_killed(
        cls,
        *,
        tool_call_id: str,
        process_id: str,
        success: bool = True,
        error: str | None = None,
        tool_name: str | None = None,
    ) -> ToolCallProgressEvent:
        """Create event for process kill.

        Args:
            tool_call_id: Tool call identifier
            process_id: Process/terminal identifier
            success: Whether kill succeeded
            error: Error message if failed
            tool_name: Optional tool name
        """
        title = (
            f"Killed process {process_id}" if success else f"Failed to kill process {process_id}"
        )
        if error:
            title = f"{title} - {error}"

        status: Literal["in_progress", "failed"] = "in_progress" if success else "failed"
        items = [TerminalContentItem(terminal_id=process_id)]

        return cls(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            status=status,
            title=title,
            items=items,
            process=ProcessSignal(terminal_id=process_id, killed=True) if success else None,
        )

    @classmethod
    def process_released(
        cls,
        *,
        tool_call_id: str,
        process_id: str,
        success: bool = True,
        error: str | None = None,
        tool_name: str | None = None,
    ) -> ToolCallProgressEvent:
        """Create event for process resource release.

        Args:
            tool_call_id: Tool call identifier
            process_id: Process/terminal identifier
            success: Whether release succeeded
            error: Error message if failed
            tool_name: Optional tool name
        """
        title = (
            f"Released process {process_id}"
            if success
            else f"Failed to release process {process_id}"
        )
        if error:
            title = f"{title} - {error}"

        status: Literal["in_progress", "failed"] = "in_progress" if success else "failed"
        items = [TerminalContentItem(terminal_id=process_id)]

        return cls(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            status=status,
            title=title,
            items=items,
        )

    @classmethod
    def file_operation(
        cls,
        *,
        tool_call_id: str,
        operation: Literal["read", "write", "delete", "list", "edit"],
        path: str,
        success: bool,
        error: str | None = None,
        tool_name: str | None = None,
        line: int = 0,
    ) -> ToolCallProgressEvent:
        """Create event for file operation.

        Args:
            tool_call_id: Tool call identifier
            operation: File operation type
            path: File path
            success: Whether operation succeeded
            error: Error message if failed
            tool_name: Optional tool name
            line: Line number for navigation (0 = beginning)
        """
        status: Literal["completed", "failed"] = "completed" if success else "failed"
        title = f"{operation.capitalize()}: {path}"
        if error:
            title = f"{title} - {error}"

        items: list[ToolCallContentItem] = [LocationContentItem(path=path, line=line)]
        if error:
            items.append(TextContentItem(text=f"Error: {error}"))

        return cls(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            status=status,
            title=title,
            items=items,
        )

    @classmethod
    def file_edit(
        cls,
        *,
        tool_call_id: str,
        path: str,
        old_text: str,
        new_text: str,
        status: ToolCallStatus,
        tool_name: str | None = None,
    ) -> ToolCallProgressEvent:
        """Create event for file edit with diff.

        Args:
            tool_call_id: Tool call identifier
            path: File path being edited
            old_text: Original file content
            new_text: New file content
            status: Edit status
            tool_name: Optional tool name
        """
        items: list[ToolCallContentItem] = [
            DiffContentItem(path=path, old_text=old_text, new_text=new_text),
        ]

        return cls(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            status=status,
            title=f"Editing: {path}",
            items=items,
            replace_content=True,  # Streaming diffs should replace, not accumulate
        )


@dataclass(kw_only=True)
class CommandOutputEvent:
    """Event for slash command output."""

    command: str
    """The command name that was executed."""
    output: str
    """The output text from the command."""
    event_kind: Literal["command_output"] = "command_output"
    """Event type identifier."""


@dataclass(kw_only=True)
class CommandCompleteEvent:
    """Event indicating slash command execution is complete."""

    command: str
    """The command name that was completed."""
    success: bool
    """Whether the command executed successfully."""
    event_kind: Literal["command_complete"] = "command_complete"
    """Event type identifier."""


@dataclass(kw_only=True)
class ToolCallCompleteEvent:
    """Event indicating tool call is complete with both input and output.

    Emitted exactly once per tool call, for successful and failed calls alike
    (see :class:`ToolCallStartEvent` for the lifecycle contract).
    """

    tool_name: str
    """The name of the tool that was called."""
    tool_call_id: str
    """The ID of the tool call."""
    tool_input: dict[str, Any]
    """The input provided to the tool."""
    tool_result: Any
    """The result returned by the tool."""
    agent_name: str
    """The name of the agent that made the tool call."""
    message_id: str
    """The message ID associated with this tool call."""
    error: str | None = None
    """Error message if the call failed (None for successful calls)."""
    event_kind: Literal["tool_call_complete"] = "tool_call_complete"
    """Event type identifier."""


@dataclass(kw_only=True)
class CustomEvent[T]:
    """Generic custom event that can be emitted during tool execution."""

    event_data: T
    """The custom event data of any type."""
    event_type: str = "custom"
    """Type identifier for the custom event."""
    source: str | None = None
    """Optional source identifier (tool name, etc.)."""
    event_kind: Literal["custom"] = "custom"
    """Event type identifier."""


@dataclass(kw_only=True)
class PlanUpdateEvent:
    """Event indicating plan state has changed."""

    entries: list[PlanEntry]
    """Current plan entries."""
    tool_call_id: str | None = None
    """Tool call ID for ACP notifications."""
    event_kind: Literal["plan_update"] = "plan_update"
    """Event type identifier."""


@dataclass(kw_only=True)
class PromptSuggestionEvent:
    """Event carrying predicted next user prompts, replacing any previous suggestions."""

    suggestions: list[str]
    """Suggested prompts, ordered most likely first."""
    event_kind: Literal["prompt_suggestion"] = "prompt_suggestion"
    """Event type identifier."""


@dataclass(kw_only=True)
class NoticeEvent:
    """Fire-and-forget information for the user, not part of the conversation."""

    title: str
    """Plain-text title that can stand alone."""
    severity: NoticeSeverity = "info"
    """Presentation severity hint."""
    description: str | None = None
    """Optional plain-text detail or guidance."""
    event_kind: Literal["notice"] = "notice"
    """Event type identifier."""

    def format(self) -> str:
        icon = {"info": "ℹ️", "warning": "⚠️", "error": "❌"}[self.severity]  # noqa: RUF001
        detail = f": {self.description}" if self.description else ""
        return f"\n\n{icon} **{self.title}**{detail}\n\n"


TaskKind = Literal["agent", "shell", "other"]
TaskOutcome = Literal["completed", "failed", "cancelled"]


@dataclass(kw_only=True)
class TaskUsage:
    """Cumulative resource usage of a task."""

    total_tokens: int = 0
    tool_uses: int = 0
    duration_ms: int = 0


@dataclass(kw_only=True)
class TaskStartedEvent:
    """A unit of work started that may outlive the tool call that started it.

    Tasks are subagent runs and background commands. Every task is reported (foreground
    ones too); ``background`` says whether the turn waits for it. A task ends with exactly
    one :class:`TaskFinishedEvent`, which for background tasks may arrive in a later turn.
    """

    task_id: str
    kind: TaskKind
    description: str
    tool_call_id: str | None = None
    """Tool call that started the task."""
    background: bool = False
    agent_type: str | None = None
    """Subagent type (``kind="agent"``)."""
    parent_task_id: str | None = None
    depth: int = 1
    """Nesting depth (1 = started by the main agent)."""
    stoppable: bool = False
    """Whether ``BaseAgent.stop_task`` can stop it (servers offer cancelling its tool call)."""
    session_id: str | None = None
    """Session the task runs in (a subagent's child session), if it has its own: a pool
    session, or one of the agent's backend."""
    started_at: datetime = field(default_factory=get_now, compare=False)
    """What ``session_id`` has from before is an earlier task's, which this one continues."""
    event_kind: Literal["task_started"] = "task_started"
    """Event type identifier."""


@dataclass(kw_only=True)
class TaskUpdatedEvent:
    """Progress or changed attributes of a running task (unset fields are unchanged)."""

    task_id: str
    description: str | None = None
    message: str | None = None
    """Latest progress summary."""
    last_tool: str | None = None
    """Tool the task used most recently."""
    usage: TaskUsage | None = None
    background: bool | None = None
    """Set when the task moved to (or out of) the background."""
    event_kind: Literal["task_updated"] = "task_updated"
    """Event type identifier."""


@dataclass(kw_only=True)
class TaskFinishedEvent:
    """A task ended."""

    task_id: str
    status: TaskOutcome
    summary: str | None = None
    output_ref: str | None = None
    """Where the full output can be read (e.g. Claude Code's output file)."""
    usage: TaskUsage | None = None
    event_kind: Literal["task_finished"] = "task_finished"
    """Event type identifier."""


@dataclass(kw_only=True)
class RetryEvent:
    """A failed model request will be retried after a delay.

    Emitted by agents whose provider retries transparently (e.g. Claude Code's
    ``api_retry``), so clients can show that the turn is waiting instead of stalled.
    """

    attempt: int
    """Number of the upcoming attempt (1 = first retry)."""
    delay_ms: float
    """Delay before the retry is sent."""
    error: str
    """Why the previous attempt failed."""
    max_retries: int | None = None
    """Maximum number of retries, if known."""
    status_code: int | None = None
    """HTTP status of the failed attempt, if any."""
    event_kind: Literal["retry"] = "retry"
    """Event type identifier."""

    def format(self) -> str:
        limit = f"/{self.max_retries}" if self.max_retries else ""
        status = f" (HTTP {self.status_code})" if self.status_code else ""
        seconds = self.delay_ms / 1000
        # Claude Code can wait hours for a usage limit to reset
        delay = f"{seconds:.1f}s" if seconds < 120 else f"{seconds / 60:.0f} min"  # noqa: PLR2004
        return f"Retrying in {delay}, attempt {self.attempt}{limit}: {self.error}{status}"


@dataclass(kw_only=True)
class SubAgentEvent:
    """Event wrapping activity from a subagent or team member.

    Used to propagate events from delegated agents/teams into the parent stream,
    allowing the consumer (UI/server) to decide how to render nested activity.
    """

    source_name: str
    """Name of the agent or team that produced this event."""
    source_type: SubAgentType
    """Type of source: agent, parallel team, or sequential team."""
    event: RichAgentStreamEvent[Any]
    """The actual event from the subagent/team."""
    depth: int = 1
    """Nesting depth (1 = direct child, 2 = grandchild, etc.)."""
    parent_tool_call_id: str | None = None
    """Tool call ID of the parent task tool that spawned this subagent."""
    event_kind: Literal["subagent"] = "subagent"
    """Event type identifier."""


@dataclass(kw_only=True)
class SteerInsertedEvent:
    """A steered user message was inserted into the running turn at a safe point."""

    steer_id: str
    """Correlation ID matching :attr:`SteerHandle.steer_id`."""
    text: str
    """Text of the steered message."""
    event_kind: Literal["steer_inserted"] = "steer_inserted"
    """Event type identifier."""


@dataclass(kw_only=True)
class UserMessageEvent:
    """A user message another client of the agent's backend sent reached the model.

    The prompts of agentpool's own turns (and steers, see :class:`SteerInsertedEvent`)
    don't come as events: who sent them knows them.
    """

    message_id: str
    """The backend's ID of the message."""
    text: str
    """Text of the message."""
    event_kind: Literal["user_message"] = "user_message"
    """Event type identifier."""


@dataclass(kw_only=True)
class SyntheticMessageEvent:
    """A message the backend itself wrote for the model reached it.

    E.g. what a finished background job of an OpenCode session returned.
    """

    message_id: str
    """The backend's ID of the message."""
    text: str
    """What the model reads."""
    description: str | None = None
    """Short label to show instead of the text."""
    metadata: dict[str, Any] | None = None
    """What the backend stored with it (e.g. which job it is from)."""
    event_kind: Literal["synthetic_message"] = "synthetic_message"
    """Event type identifier."""


@dataclass(kw_only=True)
class StepStartedEvent:
    """A model request (one step of an agent turn) started.

    Emitted by agents that can observe individual model requests (native agents per
    pydantic-ai ``ModelRequestNode``, Claude Code per API message). Every step is closed
    by a :class:`StepCompletedEvent` with the same ``step_id`` unless the run fails or is
    interrupted.
    """

    step_id: str
    """Identifier of the step (unique within the run)."""
    model_name: str | None = None
    """Model serving the request, if known."""
    event_kind: Literal["step_started"] = "step_started"
    """Event type identifier."""


@dataclass(kw_only=True)
class StepCompletedEvent:
    """A model request finished, with the usage of this request alone.

    Agents that only learn of a request once it ended (Codex, Antigravity: from their
    usage updates) emit it without a :class:`StepStartedEvent`.
    """

    step_id: str
    """Identifier of the step (matches :class:`StepStartedEvent`)."""
    usage: RequestUsage = field(default_factory=RequestUsage)
    """Token usage of this request."""
    finish_reason: FinishReason | None = None
    """Why the model stopped (normalized like pydantic-ai's ``FinishReason``)."""
    cost: Decimal | None = None
    """Cost of this request in USD, if known."""
    model_name: str | None = None
    """Model that served the request, if known."""
    event_kind: Literal["step_completed"] = "step_completed"
    """Event type identifier."""


@dataclass(kw_only=True)
class CompactionEvent:
    """Event indicating context compaction is starting, completed or failed.

    This is a semantic event that consumers (ACP, OpenCode) handle differently:
    - ACP: Converts to a text message for display
    - OpenCode: Emits session.compacted SSE event
    """

    session_id: str
    """The session ID being compacted."""
    trigger: CompactionTrigger = "auto"
    """What triggered the compaction (auto = context overflow, manual = slash command)."""
    phase: CompactionPhase = "starting"
    """Current phase of compaction."""
    pre_tokens: int | None = None
    """Token count before compaction (available on completed phase from Claude Code)."""
    error: str | None = None
    """Error details for the failed phase."""
    event_kind: Literal["compaction"] = "compaction"
    """Event type identifier."""

    def format(self) -> str:
        token_info = f" ({self.pre_tokens:,} tokens)" if self.pre_tokens is not None else ""
        if self.trigger == "auto":
            return (
                f"\n\n---\n\n📦 **Context compaction** triggered{token_info}."
                " Summarizing...\n\n---\n\n"
            )
        return (
            f"\n\n---\n\n📦 **Manual compaction** requested{token_info}. Summarizing...\n\n---\n\n"
        )


HandleResponseEvent = Annotated[
    FunctionToolCallEvent | FunctionToolResultEvent,
    pydantic.Discriminator("event_kind"),
]
"""An event yielded when handling a model response, indicating tool calls and results."""

ModelResponseStreamEvent = Annotated[
    PyAIPartStartEvent | PyAIPartDeltaEvent | PartEndEvent | FinalResultEvent,
    pydantic.Discriminator("event_kind"),
]
AgentStreamEvent = Annotated[
    ModelResponseStreamEvent | HandleResponseEvent, pydantic.Discriminator("event_kind")
]
"""An event in the agent stream: model response stream events and response-handling events."""


type RichAgentStreamEvent[OutputDataT] = (
    AgentStreamEvent
    | StreamCompleteEvent[OutputDataT]
    | RunStartedEvent
    | RunErrorEvent
    | SteerInsertedEvent
    | UserMessageEvent
    | SyntheticMessageEvent
    | StepStartedEvent
    | StepCompletedEvent
    | ToolCallStartEvent
    | ToolCallProgressEvent
    | ToolCallCompleteEvent
    | PlanUpdateEvent
    | PromptSuggestionEvent
    | NoticeEvent
    | CompactionEvent
    | RetryEvent
    | TaskStartedEvent
    | TaskUpdatedEvent
    | TaskFinishedEvent
    | SubAgentEvent
    | CustomEvent[Any]
)


type StreamWithCommandsEvent[OutputDataT] = (
    RichAgentStreamEvent[OutputDataT] | CommandOutputEvent | CommandCompleteEvent
)
