"""Translate OpenCode V2 SSE events into AgentPool stream events."""

from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from pydantic_ai import RunUsage

from agentpool.agents.events import (
    AnswersContentItem,
    CompactionEvent,
    DiffContentItem,
    LocationContentItem,
    NoticeEvent,
    PartDeltaEvent,
    PartStartEvent,
    PatchContentItem,
    PlanUpdateEvent,
    ProgramCallsContentItem,
    RetryEvent,
    RunErrorEvent,
    StatsContentItem,
    SteerInsertedEvent,
    StepCompletedEvent,
    StepStartedEvent,
    SyntheticMessageEvent,
    TextContentItem,
    ToolCallCompleteEvent,
    ToolCallProgressEvent,
    ToolCallStartEvent,
)
from agentpool.agents.opencode_v2_agent.converters import (
    format_model_ref,
    format_tool_content,
    to_finish_reason,
    to_request_usage,
    to_run_usage,
)
from agentpool.agents.opencode_v2_agent.inbox import V2Inbox
from agentpool.utils.time_utils import now_ms
from agentpool.utils.todos import PlanEntry, TodoPriority, TodoStatus
from opencode_v2_sdk.client import InvalidV2Event
from opencode_v2_sdk.models import (
    SessionCompactionEnded,
    SessionCompactionFailed,
    SessionCompactionStarted,
    SessionExecutionFailed,
    SessionExecutionInterrupted,
    SessionExecutionStarted,
    SessionExecutionSucceeded,
    SessionInboxCancelled,
    SessionInboxDelivered,
    SessionReasoningDelta,
    SessionReasoningEnded,
    SessionReasoningStarted,
    SessionRetryScheduled,
    SessionStepEnded,
    SessionStepFailed,
    SessionStepStarted,
    SessionSynthetic,
    SessionTextDelta,
    SessionTextEnded,
    SessionTextStarted,
    SessionToolCalled,
    SessionToolFailed,
    SessionToolInputDelta,
    SessionToolInputEnded,
    SessionToolInputStarted,
    SessionToolProgress,
    SessionToolSuccess,
    TuiToastShow,
)


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from pydantic_ai import FinishReason

    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.agents.events.events import ToolCallContentItem
    from agentpool.agents.prompt_injection import SteerHandle
    from agentpool.tools.base import ToolKind


_TOOL_KINDS: dict[str, ToolKind] = {
    "read": "read",
    "view": "read",
    "list": "read",
    "ls": "read",
    "edit": "edit",
    "write": "edit",
    "patch": "edit",
    "apply_patch": "edit",
    "multiedit": "edit",
    "delete": "delete",
    "grep": "search",
    "glob": "search",
    "find": "search",
    "websearch": "search",
    "web_search": "search",
    "webfetch": "fetch",
    "web_fetch": "fetch",
    "bash": "execute",
    "shell": "execute",
    "run_command": "execute",
    "execute": "execute",
    "task": "think",
    "subagent": "think",
    "todowrite": "other",
    "todoread": "read",
}

_PATH_KEYS = ("filePath", "file_path", "path", "directory", "target_file")
_COMMAND_KEYS = ("command", "cmd", "CommandLine")
_QUERY_KEYS = ("pattern", "query", "url")

_CODE_TOOL = "execute"
"""OpenCode's Code Mode: one call runs a program that calls the other tools."""
_MAX_TITLE_TOOLS = 4


def _tool_kind(name: str) -> ToolKind:
    lower = name.lower()
    if lower in _TOOL_KINDS:
        return _TOOL_KINDS[lower]
    return "other"


def _full_path(path: str, directory: str | None) -> str:
    """``path`` as the server means it: relative to the session's ``directory``.

    In the server's path style, which may be another than this machine's.
    """
    if not directory:
        return path
    windows = PureWindowsPath(directory).drive != ""
    return str((PureWindowsPath if windows else PurePosixPath)(directory) / path)


def _tool_locations(tool_input: dict[str, Any], directory: str | None) -> list[LocationContentItem]:
    for key in _PATH_KEYS:
        val = tool_input.get(key)
        if isinstance(val, str) and val:
            return [LocationContentItem(path=_full_path(val, directory))]
    return []


def tool_metadata_events(
    call_id: str,
    name: str,
    tool_input: dict[str, Any],
    metadata: Mapping[str, Any] | None,
    *,
    output: str = "",
    directory: str | None = None,
) -> list[ToolCallProgressEvent | PlanUpdateEvent]:
    """What OpenCode's metadata of a finished tool shows beyond its ``output``.

    Changed files as patches (``files`` of edit, patch, and the programs of Code Mode's
    execute; paths relative to ``directory``), or where older servers send the contents as
    diffs, which the turn records as file changes. The calls execute's program made.
    Todos (todowrite, todoread) as the plan. grep / glob counts
    as result stats. The question tool's answers. Diagnostics are in the output already
    (OpenCode adds them for the model).
    """
    title: str | None = None
    items: list[ToolCallContentItem] = []
    match name, metadata:
        case "grep", {"matches": int(matches)}:
            truncated = metadata.get("truncated") is True
            items = [StatsContentItem(matches=matches, truncated=truncated)]
        case "glob", {"count": int(count)}:
            items = [StatsContentItem(files=count, truncated=metadata.get("truncated") is True)]
        case "question", {"answers": list(given)}:
            answers = [
                [str(a) for a in answer] if isinstance(answer, list) else [] for answer in given
            ]
            items = [AnswersContentItem(answers=answers)]
        case "execute", {"toolCalls": list()}:
            title = _tool_title(name, tool_input, metadata)
            items = _program_items(metadata, output, directory)
    if items:
        return [
            ToolCallProgressEvent(tool_call_id=call_id, tool_name=name, title=title, items=items)
        ]
    diffs: Sequence[ToolCallContentItem]
    match metadata:
        case {"todos": list(todos)}:
            entries = [entry for todo in todos if (entry := _plan_entry(todo)) is not None]
            return [PlanUpdateEvent(entries=entries, tool_call_id=call_id)]
        case {"filediff": dict(filediff)}:  # edit
            diffs = _file_diffs([filediff])
        case {"results": list(results)}:  # multiedit: per file, first before to last after
            # Other tools' results (grep, ...) have no filediff
            filediffs = [r.get("filediff") for r in results if isinstance(r, dict)]
            diffs = _file_diffs([f for f in filediffs if isinstance(f, dict)])
        case {"files": list(files)}:  # edit, patch; before 2.5 apply_patch
            diffs = _patches(files, directory) or [
                diff for f in files if (diff := _patch_diff(f)) is not None
            ]
        case {"filepath": str(path), "exists": False}:  # write of a new file
            content = tool_input.get("content")
            diffs = (
                [DiffContentItem(path=path, new_text=content)] if isinstance(content, str) else []
            )
        case _:
            diffs = []
    if not diffs:
        return []
    progress = ToolCallProgressEvent(
        tool_call_id=call_id, tool_name=name, items=diffs, replace_content=True
    )
    return [progress]


def _patches(files: list[Any], directory: str | None) -> list[PatchContentItem]:
    """OpenCode's ``FileDiff`` records: patches, without the files' contents."""
    items: list[PatchContentItem] = []
    for file in files:
        match file:
            case {"file": str(path), "status": "added" | "deleted" | "modified" as status}:
                full = _full_path(path, directory)
                patch = file.get("patch")  # Left out of execute's for large changes
                text = patch if isinstance(patch, str) else ""
                items.append(PatchContentItem(path=full, patch=text, status=status))
    return items


def _program_calls(metadata: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """The tool calls execute's program made, in order (``toolCalls``)."""
    calls = metadata.get("toolCalls") if metadata else None
    if not isinstance(calls, list):
        return []
    return [c for c in calls if isinstance(c, dict) and isinstance(c.get("tool"), str)]


def _program_call_title(call: Mapping[str, Any]) -> str:
    name: str = call["tool"]
    given = call.get("input")
    tool_input: dict[str, Any] = given if isinstance(given, dict) else {}
    title = _tool_title(name, tool_input)
    if title == name:
        for key in _QUERY_KEYS:
            if isinstance(value := tool_input.get(key), str) and value:
                return f"{name}: {value}"
    return title


def _program_title(calls: list[dict[str, Any]]) -> str:
    """Title of an execute call: what its program calls."""
    match calls:
        case []:
            return "Run script"
        case [call]:
            return _program_call_title(call)
        case _:
            names = list(dict.fromkeys(call["tool"] for call in calls))
            more = ", …" if len(names) > _MAX_TITLE_TOOLS else ""
            return f"{len(calls)} tool calls: {', '.join(names[:_MAX_TITLE_TOOLS])}{more}"


def _program_items(
    metadata: Mapping[str, Any], output: str, directory: str | None
) -> list[ToolCallContentItem]:
    """What to show of a finished execute call: its calls, changed files and output."""
    calls = _program_calls(metadata)
    items: list[ToolCallContentItem] = [ProgramCallsContentItem(calls=calls)] if calls else []
    lines: list[str] = []
    for call in calls:
        status = call.get("status")
        ended = " (failed)" if status == "error" else ""
        ended = " (interrupted)" if status == "interrupted" else ended
        lines.append(f"- {' '.join(_program_call_title(call).split())}{ended}")
    if lines:
        items.append(TextContentItem(text="\n".join(lines)))
    files = metadata.get("files")
    items.extend(_patches(files, directory) if isinstance(files, list) else [])
    if output:  # After the calls: content of its own replaces the result where shown
        items.append(TextContentItem(text=f"\n\n{output}" if lines else output))
    return items


def _file_diffs(filediffs: list[Any]) -> list[DiffContentItem]:
    """One diff per file: its content before the first change and after the last."""
    before: dict[str, str | None] = {}
    after: dict[str, str] = {}
    for filediff in filediffs:
        match filediff:
            case {"file": str(path), "before": str(old), "after": str(new)}:
                added = filediff.get("status") == "added"
                before.setdefault(path, None if added else old)
                after[path] = new
    return [
        DiffContentItem(path=path, old_text=old, new_text=after[path])
        for path, old in before.items()
    ]


def _patch_diff(file: Any) -> DiffContentItem | None:
    match file:
        case {"filePath": str(path), "type": str(kind), "before": str(old), "after": str(new)}:
            target = file.get("movePath") if kind == "move" else None
            return DiffContentItem(
                path=target if isinstance(target, str) else path,
                old_text=None if kind == "add" else old,
                new_text=new,
            )
        case _:
            return None


def _plan_entry(todo: Any) -> PlanEntry | None:
    match todo:
        case {"content": str(content), "status": str(status), "priority": str(priority)}:
            return PlanEntry(
                content=content, status=_todo_status(status), priority=_priority(priority)
            )
        case _:
            return None


def _todo_status(status: str) -> TodoStatus:
    match status:
        case "pending" | "in_progress" | "completed" | "cancelled":
            return status
        case _:
            return "pending"


def _priority(priority: str) -> TodoPriority:
    match priority:
        case "high" | "medium" | "low":
            return priority
        case _:
            return "medium"


def _tool_title(
    name: str, tool_input: dict[str, Any], metadata: Mapping[str, Any] | None = None
) -> str:
    if metadata and isinstance(title := metadata.get("title"), str) and title:
        return title
    if name == _CODE_TOOL:
        return _program_title(_program_calls(metadata))
    if isinstance(desc := tool_input.get("description"), str) and desc:
        return desc
    if name.lower() in ("bash", "shell", "run_command"):
        for key in _COMMAND_KEYS:
            cmd = tool_input.get(key)
            if isinstance(cmd, str) and cmd:
                return f"`{cmd}`"
    for key in _PATH_KEYS:
        val = tool_input.get(key)
        if isinstance(val, str) and val:
            return f"{name}: {val}"
    return name


@dataclass
class ToolCallState:
    """What the events of a tool call said so far."""

    call_id: str
    name: str
    tool_input: dict[str, Any] = field(default_factory=dict)
    started: bool = False
    completed: bool = False


@dataclass
class V2EventTracker:
    """Convert one OpenCode V2 session execution's SSE events into AgentPool events."""

    session_id: str
    agent_name: str
    message_id: str
    directory: str | None = None
    """Where the session works: what the server's relative paths are relative to."""
    inbox: V2Inbox = field(default_factory=V2Inbox)
    """The session's inbox: knows the prompts of other clients and the server's messages."""
    done: bool = False
    failed: bool = False
    interrupted: bool = False
    finish_reason: FinishReason = "stop"
    total_usage: RunUsage = field(default_factory=RunUsage)
    total_cost: Decimal = Decimal(0)
    last_model_name: str | None = None
    _next_part: int = 0
    _text_parts: dict[tuple[str, int], int] = field(default_factory=dict)
    _reasoning_parts: dict[tuple[str, int], int] = field(default_factory=dict)
    _tools: dict[str, ToolCallState] = field(default_factory=dict)
    _pending_steers: dict[str, tuple[str, SteerHandle]] = field(default_factory=dict)
    _delivered_inbox_ids: set[str] = field(default_factory=set)

    def for_session(self, session_id: str, inbox: V2Inbox) -> V2EventTracker:
        """A tracker for a run of a subagent, whose session is ``session_id``."""
        return V2EventTracker(
            session_id=session_id,
            agent_name=self.agent_name,
            message_id=str(uuid4()),
            directory=self.directory,
            inbox=inbox,
        )

    def tool_call(self, call_id: str) -> ToolCallState | None:
        """What is known of a tool call of this execution."""
        return self._tools.get(call_id)

    @property
    def pending_steer_ids(self) -> list[str]:
        """Inbox IDs of mid-turn steers still awaiting delivery."""
        return list(self._pending_steers)

    def register_steer(self, inbox_id: str, text: str, handle: SteerHandle) -> bool:
        """Track a mid-turn steer by inbox ID; returns True if already delivered."""
        if inbox_id in self._delivered_inbox_ids:
            handle.mark_inserted()
            return True
        self._pending_steers[inbox_id] = (text, handle)
        return False

    def finish_steers(self) -> list[str]:
        """Resolve remaining undelivered steers as ``"not_inserted"`` and return their IDs."""
        undelivered = list(self._pending_steers)
        for _, handle in self._pending_steers.values():
            handle.mark_not_inserted()
        self._pending_steers.clear()
        return undelivered

    def _fail(self, message: str, code: str | None) -> RunErrorEvent:
        """End the execution as failed."""
        self.done = True
        self.failed = True
        self.finish_reason = "error"
        return RunErrorEvent(message=message, code=code, agent_name=self.agent_name)

    def handle(self, event: Any) -> Iterator[RichAgentStreamEvent[Any]]:
        """Process one ``V2Event`` and yield AgentPool stream events."""
        match event:
            case SessionExecutionStarted(data=data) if data.session_id == self.session_id:
                pass
            case SessionExecutionSucceeded(data=data) if data.session_id == self.session_id:
                self.done = True
            case SessionExecutionInterrupted(data=data) if data.session_id == self.session_id:
                self.done = True
                self.interrupted = True
            case SessionExecutionFailed(data=data) if data.session_id == self.session_id:
                yield self._fail(data.error.message, data.error.type)
            case InvalidV2Event() if event.ends_execution_of(self.session_id):
                # Unreadable end of the execution: end it as failed instead of waiting
                yield self._fail(event.describe(), "invalid_event")
            case SessionInboxDelivered(data=data) if data.session_id == self.session_id:
                self._delivered_inbox_ids.add(data.inbox_id)
                if (entry := self._pending_steers.pop(data.inbox_id, None)) is not None:
                    text, handle = entry
                    handle.mark_inserted()
                    yield SteerInsertedEvent(steer_id=handle.steer_id, text=text)
                elif (message := self.inbox.others.pop(data.inbox_id, None)) is not None:
                    yield message
            case SessionSynthetic(data=data) if data.session_id == self.session_id:
                yield SyntheticMessageEvent(  # Written into the session past the inbox
                    message_id=f"msg_{event.id.removeprefix('evt_')}",
                    text=data.text,
                    description=data.description,
                    metadata=data.metadata,
                )
            case SessionInboxCancelled(data=data) if data.session_id == self.session_id:
                if (entry := self._pending_steers.pop(data.inbox_id, None)) is not None:
                    _, handle = entry
                    handle.mark_not_inserted()
            case SessionStepStarted() | SessionStepEnded() | SessionStepFailed():
                if event.data.session_id == self.session_id:
                    yield from self._handle_step(event)
            case SessionTextStarted() | SessionTextDelta() | SessionTextEnded():
                if event.data.session_id == self.session_id:
                    yield from self._handle_text(event)
            case SessionReasoningStarted() | SessionReasoningDelta() | SessionReasoningEnded():
                if event.data.session_id == self.session_id:
                    yield from self._handle_reasoning(event)
            case (
                SessionToolInputStarted()
                | SessionToolInputDelta()
                | SessionToolInputEnded()
                | SessionToolCalled()
                | SessionToolProgress()
                | SessionToolSuccess()
                | SessionToolFailed()
            ):
                if event.data.session_id == self.session_id:
                    yield from self._handle_tool(event)
            case SessionCompactionStarted() | SessionCompactionEnded() | SessionCompactionFailed():
                if event.data.session_id == self.session_id:
                    yield from self._handle_compaction(event)
            case SessionRetryScheduled(data=data) if data.session_id == self.session_id:
                delay_ms = max(0.0, float(data.at - now_ms()))
                yield RetryEvent(
                    attempt=data.attempt,
                    delay_ms=delay_ms,
                    error=data.error.message,
                )
            case TuiToastShow(data=data):
                severity = (
                    "error"
                    if data.variant == "error"
                    else ("warning" if data.variant == "warning" else "info")
                )
                yield NoticeEvent(
                    title=data.title or data.message,
                    description=data.message if data.title else None,
                    severity=severity,
                )
            case _:
                pass

    def _handle_step(
        self,
        event: SessionStepStarted | SessionStepEnded | SessionStepFailed,
    ) -> Iterator[RichAgentStreamEvent[Any]]:
        match event:
            case SessionStepStarted(data=data):
                self.last_model_name = format_model_ref(data.model)
                yield StepStartedEvent(
                    step_id=data.assistant_message_id,
                    model_name=self.last_model_name,
                )
            case SessionStepEnded(data=data):
                step_usage = to_request_usage(data.tokens)
                self._accumulate_usage(to_run_usage(data.tokens), data.cost)
                step_finish = to_finish_reason(data.finish)
                self.finish_reason = step_finish
                cost_dec = Decimal(str(data.cost)) if data.cost else None
                yield StepCompletedEvent(
                    step_id=data.assistant_message_id,
                    usage=step_usage,
                    finish_reason=step_finish,
                    cost=cost_dec,
                    model_name=self.last_model_name,
                )
            case SessionStepFailed(data=data):
                step_usage = to_request_usage(data.tokens)
                self._accumulate_usage(to_run_usage(data.tokens), data.cost or 0.0)
                self.finish_reason = "error"
                cost_dec = Decimal(str(data.cost)) if data.cost else None
                yield StepCompletedEvent(
                    step_id=data.assistant_message_id,
                    usage=step_usage,
                    finish_reason="error",
                    cost=cost_dec,
                    model_name=self.last_model_name,
                )

    def _handle_compaction(
        self,
        event: SessionCompactionStarted | SessionCompactionEnded | SessionCompactionFailed,
    ) -> Iterator[RichAgentStreamEvent[Any]]:
        match event:
            case SessionCompactionStarted(data=data):
                yield CompactionEvent(
                    session_id=self.session_id,
                    trigger=data.reason,
                    phase="starting",
                )
            case SessionCompactionEnded(data=data):
                if data.tokens is not None or data.cost:
                    self._accumulate_usage(to_run_usage(data.tokens), data.cost or 0.0)
                yield CompactionEvent(
                    session_id=self.session_id,
                    trigger=data.reason,
                    phase="completed",
                )
            case SessionCompactionFailed(data=data):
                yield CompactionEvent(
                    session_id=self.session_id,
                    trigger=data.reason,
                    phase="failed",
                    error=data.error.message,
                )

    def forget_tools(self) -> None:
        """Free the tool calls (with their inputs) of an execution that is over."""
        self._tools.clear()

    def flush_open_tools(self) -> Iterator[RichAgentStreamEvent[Any]]:
        """Close any tool calls started during the turn that never reached completion."""
        for state in list(self._tools.values()):
            if state.started and not state.completed:
                state.completed = True
                yield ToolCallCompleteEvent(
                    tool_name=state.name,
                    tool_call_id=state.call_id,
                    tool_input=state.tool_input,
                    tool_result="",
                    agent_name=self.agent_name,
                    message_id=self.message_id,
                    error="Interrupted" if self.interrupted else None,
                )

    def _accumulate_usage(self, usage: RunUsage, cost: float) -> None:
        self.total_usage.incr(usage)  # One request per step (``requests`` included)
        if cost:
            self.total_cost += Decimal(str(cost))

    def _handle_text(
        self,
        event: SessionTextStarted | SessionTextDelta | SessionTextEnded,
    ) -> Iterator[RichAgentStreamEvent[Any]]:
        key = (event.data.assistant_message_id, event.data.ordinal)
        match event:
            case SessionTextStarted():
                return
            case SessionTextDelta(data=data) if data.delta:
                if (idx := self._text_parts.get(key)) is None:
                    idx = self._next_part
                    self._next_part += 1
                    self._text_parts[key] = idx
                    yield PartStartEvent.text(index=idx, content=data.delta)
                else:
                    yield PartDeltaEvent.text(index=idx, content=data.delta)
            case SessionTextEnded(data=data) if data.text and key not in self._text_parts:
                idx = self._next_part
                self._next_part += 1
                self._text_parts[key] = idx
                yield PartStartEvent.text(index=idx, content=data.text)
            case _:
                return

    def _handle_reasoning(
        self,
        event: SessionReasoningStarted | SessionReasoningDelta | SessionReasoningEnded,
    ) -> Iterator[RichAgentStreamEvent[Any]]:
        key = (event.data.assistant_message_id, event.data.ordinal)
        match event:
            case SessionReasoningStarted():
                return
            case SessionReasoningDelta(data=data) if data.delta:
                if (idx := self._reasoning_parts.get(key)) is None:
                    idx = self._next_part
                    self._next_part += 1
                    self._reasoning_parts[key] = idx
                    yield PartStartEvent.thinking(index=idx, content=data.delta)
                else:
                    yield PartDeltaEvent.thinking(index=idx, content=data.delta)
            case SessionReasoningEnded(data=data) if data.text and key not in self._reasoning_parts:
                idx = self._next_part
                self._next_part += 1
                self._reasoning_parts[key] = idx
                yield PartStartEvent.thinking(index=idx, content=data.text)
            case _:
                return

    def _handle_tool(
        self,
        event: (
            SessionToolInputStarted
            | SessionToolInputDelta
            | SessionToolInputEnded
            | SessionToolCalled
            | SessionToolProgress
            | SessionToolSuccess
            | SessionToolFailed
        ),
    ) -> Iterator[RichAgentStreamEvent[Any]]:
        match event:
            case SessionToolInputStarted(data=data):
                self._tools.setdefault(data.id, ToolCallState(call_id=data.id, name=data.name))
            case SessionToolInputDelta() | SessionToolInputEnded():
                return
            case SessionToolCalled(data=data):
                state = self._tools.setdefault(data.id, ToolCallState(call_id=data.id, name="tool"))
                state.tool_input = dict(data.input)
                state.started = True
                yield ToolCallStartEvent(
                    tool_call_id=data.id,
                    tool_name=state.name,
                    title=_tool_title(state.name, state.tool_input),
                    kind=_tool_kind(state.name),
                    locations=_tool_locations(state.tool_input, self.directory),
                    raw_input=state.tool_input,
                )
            case SessionToolProgress(data=data):
                state = self._tools.setdefault(data.id, ToolCallState(call_id=data.id, name="tool"))
                title = _tool_title(state.name, state.tool_input, data.metadata)
                output = data.metadata.get("output")
                calls = _program_calls(data.metadata) if state.name == _CODE_TOOL else []
                yield ToolCallProgressEvent(
                    tool_call_id=data.id,
                    tool_name=state.name,
                    title=title,
                    items=[ProgramCallsContentItem(calls=calls)] if calls else [],
                    message=output if isinstance(output, str) else None,
                    tool_input=state.tool_input,
                )
            case SessionToolSuccess(data=data):
                state = self._tools.setdefault(data.id, ToolCallState(call_id=data.id, name="tool"))
                if not state.started:
                    state.started = True
                    yield ToolCallStartEvent(
                        tool_call_id=data.id,
                        tool_name=state.name,
                        title=_tool_title(state.name, state.tool_input, data.metadata),
                        kind=_tool_kind(state.name),
                        locations=_tool_locations(state.tool_input, self.directory),
                        raw_input=state.tool_input,
                    )
                if not state.completed:
                    state.completed = True
                    yield from tool_metadata_events(
                        data.id,
                        state.name,
                        state.tool_input,
                        data.metadata,
                        output=format_tool_content(data.content),
                        directory=self.directory,
                    )
                    yield ToolCallCompleteEvent(
                        tool_name=state.name,
                        tool_call_id=data.id,
                        tool_input=state.tool_input,
                        tool_result=format_tool_content(data.content),
                        agent_name=self.agent_name,
                        message_id=self.message_id,
                    )
            case SessionToolFailed(data=data):
                state = self._tools.setdefault(data.id, ToolCallState(call_id=data.id, name="tool"))
                if not state.started:
                    state.started = True
                    yield ToolCallStartEvent(
                        tool_call_id=data.id,
                        tool_name=state.name,
                        title=_tool_title(state.name, state.tool_input, data.metadata),
                        kind=_tool_kind(state.name),
                        locations=_tool_locations(state.tool_input, self.directory),
                        raw_input=state.tool_input,
                    )
                if not state.completed:
                    state.completed = True
                    yield from tool_metadata_events(  # What was done before it failed
                        data.id,
                        state.name,
                        state.tool_input,
                        data.metadata,
                        directory=self.directory,
                    )
                    output = format_tool_content(data.content) or data.error.message
                    yield ToolCallCompleteEvent(
                        tool_name=state.name,
                        tool_call_id=data.id,
                        tool_input=state.tool_input,
                        tool_result=output,
                        agent_name=self.agent_name,
                        message_id=self.message_id,
                        error=data.error.message,
                    )
