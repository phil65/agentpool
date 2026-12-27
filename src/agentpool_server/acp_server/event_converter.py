"""Convert agent stream events to ACP v2 session updates.

This module provides a stateful converter that transforms agent stream events
into ACP v2 session update objects. The converter tracks tool call state but
does not perform any I/O - it yields notification objects that can be emitted
by the caller.

This separation enables easy testing without mocks.
"""

from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING, Any
import uuid

from aclientp.schema import v2
from pydantic import MISSING
from pydantic_ai import (
    FinalResultEvent,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPartDelta,
)

from agentpool.acp_utils import generate_tool_title, infer_tool_kind, to_acp_content_blocks
from agentpool.agents.events import (
    AnswersContentItem,
    CompactionEvent,
    DiffContentItem,
    FileContentItem,
    LocationContentItem,
    NoticeEvent,
    PatchContentItem,
    PlanUpdateEvent,
    ProgramCallsContentItem,
    PromptSuggestionEvent,
    RetryEvent,
    RunErrorEvent,
    StatsContentItem,
    StreamCompleteEvent,
    TaskFinishedEvent,
    TaskStartedEvent,
    TaskUpdatedEvent,
    TerminalContentItem,
    TextContentItem,
    ToolCallCompleteEvent,
    ToolCallProgressEvent,
    ToolCallStartEvent,
    UserMessageEvent,
)
from agentpool.log import get_logger
from agentpool.messaging.message_utils import context_tokens
from agentpool_server.acp_server.converters import (
    TokenTotals,
    git_patch,
    given,
    to_git_patch,
    to_usage,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.agents.events.events import FileChangeStatus, NoticeSeverity


logger = get_logger(__name__)

PLAN_ID = "agent-plan"
"""Stable id of the agent's plan for the session."""


def _patch_content(path: str, patch: str, status: FileChangeStatus) -> v2.Diff:
    """A file change known by its patch (without one: which file, and what happened)."""
    change: v2.DiffChange
    match status:
        case "added":
            change = v2.AddDiffChange(path=path)
        case "deleted":
            change = v2.DeleteDiffChange(path=path)
        case "modified":
            change = v2.ModifyDiffChange(path=path)
    if (text := to_git_patch(path, patch, status)) is None:
        return v2.Diff(changes=[change])
    return v2.Diff(changes=[change], patch=v2.DiffPatch(format="git_patch", text=text))


def _location(path: str, line: int | None = None) -> v2.ToolCallLocation:
    """Create a v2 ``ToolCallLocation`` (v2 lines start at 1; 0/None is omitted)."""
    return v2.ToolCallLocation(path=path, line=line if line and line >= 1 else MISSING)


@dataclass
class _ToolState:
    """Internal state for a single tool call."""

    tool_call_id: str
    tool_name: str
    title: str
    kind: v2.ToolKind
    raw_input: dict[str, Any]
    started: bool = False
    has_content: bool = False


@dataclass
class ACPEventConverter:
    """Converts agent stream events to ACP v2 session updates.

    Stateful converter that tracks tool calls and message IDs,
    yielding ACP v2 schema objects without performing I/O.
    """

    use_prompt_suggestions: bool = False
    """Send ``prompt_suggestions_update`` (client advertised ``session.promptSuggestions``)."""

    context_window: int | None = None
    """Context window of the model in tokens; ``usage_update`` is only sent when known."""

    session_cost: Decimal = Decimal(0)
    """Cumulative session cost, including this turn once it completed."""

    token_totals: TokenTotals = field(default_factory=TokenTotals)
    """The session's running token total (pass the session's own, it outlives the run)."""

    # Internal state
    _tool_states: dict[str, _ToolState] = field(default_factory=dict)
    """Active tool call states."""

    _current_tool_inputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Current tool inputs by tool_call_id."""

    background_tasks: dict[str, str] = field(default_factory=dict)
    """Descriptions of running background tasks by task ID.

    Background tasks outlive the run (and the converter): pass the session's registry so
    a completion reported in a later turn is recognized. ``reset()`` keeps it.
    """

    _current_message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    _current_thought_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    """Message ID for the current agent response."""

    last_usage: v2.Usage | None = field(default=None, init=False)
    """Usage from the last completed stream, if available."""

    def reset(self) -> None:
        """Reset converter state for a new run."""
        self._tool_states.clear()
        self._current_tool_inputs.clear()
        self._current_message_id = str(uuid.uuid4())
        self._current_thought_id = str(uuid.uuid4())
        self.last_usage = None

    def pending_tool_calls(self) -> list[str]:
        """The tool calls that started and have not completed."""
        return [tool_call_id for tool_call_id, s in self._tool_states.items() if s.started]

    async def cancel_pending_tools(self) -> AsyncIterator[v2.ToolCallSessionUpdate]:
        """Cancel all pending tool calls.

        Yields ``ToolCallSessionUpdate`` with ``status="cancelled"`` for all
        tool calls that were started but not completed, then resets state.
        """
        for tool_call_id, state in list(self._tool_states.items()):
            if state.started:
                yield v2.ToolCallSessionUpdate(tool_call_id=tool_call_id, status="cancelled")
        self.reset()

    def _get_or_create_tool_state(
        self,
        tool_call_id: str,
        tool_name: str,
        tool_input: dict[str, Any],
    ) -> _ToolState:
        """Get existing tool state or create a new one."""
        if tool_call_id not in self._tool_states:
            self._tool_states[tool_call_id] = _ToolState(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                title=generate_tool_title(tool_name, tool_input),
                kind=infer_tool_kind(tool_name),
                raw_input=tool_input,
            )
        return self._tool_states[tool_call_id]

    def note_content(self, tool_call_id: str) -> None:
        """Tool call ``tool_call_id`` shows content sent besides this converter.

        A child session's reference: the call's completion must not replace it.
        """
        if (state := self._tool_states.get(tool_call_id)) is not None:
            state.has_content = True

    def _cleanup_tool_state(self, tool_call_id: str) -> None:
        """Remove tool state after completion."""
        self._tool_states.pop(tool_call_id, None)
        self._current_tool_inputs.pop(tool_call_id, None)

    async def convert(  # noqa: PLR0915
        self, event: RichAgentStreamEvent[Any]
    ) -> AsyncIterator[v2.SessionUpdate]:
        """Convert an agent event to zero or more ACP v2 session updates."""
        from agentpool_server.acp_server.syntax_detection import format_zed_code_block

        match event:
            # Text output
            case (
                PartStartEvent(part=TextPart(content=delta))
                | PartDeltaEvent(delta=TextPartDelta(content_delta=delta))
            ):
                yield v2.AgentMessageChunk(
                    message_id=self._current_message_id,
                    content=v2.TextContent(text=delta),
                )

            # Thinking/reasoning
            case (
                PartStartEvent(part=ThinkingPart(content=delta))
                | PartDeltaEvent(delta=ThinkingPartDelta(content_delta=delta))
            ):
                # Signature-only deltas carry no text; nothing to show
                if delta:
                    yield v2.AgentThoughtChunk(
                        message_id=self._current_thought_id,
                        content=v2.TextContent(text=delta),
                    )

            case PartStartEvent(part=part):
                logger.debug("Received unhandled PartStartEvent", part=part)

            # A prompt another client of the backend sent
            case UserMessageEvent(message_id=message_id, text=text):
                yield v2.UserMessage(message_id=message_id, content=[v2.TextContent(text=text)])
                self._current_message_id = str(uuid.uuid4())  # The answer comes after it

            # Tool call streaming delta
            case PartDeltaEvent(delta=ToolCallPartDelta() as delta):
                if delta_part := delta.as_part():
                    tool_call_id = delta_part.tool_call_id
                    try:
                        tool_input = delta_part.args_as_dict()
                    except ValueError:
                        pass  # Args still streaming, not valid JSON yet
                    else:
                        self._current_tool_inputs[tool_call_id] = tool_input
                        state = self._get_or_create_tool_state(
                            tool_call_id, delta_part.tool_name, tool_input
                        )
                        if not state.started:
                            state.started = True
                            yield v2.ToolCallSessionUpdate(
                                tool_call_id=tool_call_id,
                                title=state.title,
                                name=state.tool_name,
                                kind=state.kind,
                                raw_input=state.raw_input,
                                status="pending",
                            )

            # Tool call finished (canonical lifecycle end for all agent types)
            case ToolCallCompleteEvent(tool_call_id=tc_id, tool_result=out, error=error):
                if error is not None:
                    content = v2.Content(content=v2.TextContent(text=f"Error: {error}"))
                    yield v2.ToolCallSessionUpdate(
                        tool_call_id=tc_id,
                        status="failed",
                        content=[content],
                    )
                elif (tool_state := self._tool_states.get(tc_id)) and tool_state.has_content:
                    yield v2.ToolCallSessionUpdate(
                        tool_call_id=tc_id,
                        status="completed",
                        raw_output=given(out),
                    )
                else:
                    converted = to_acp_content_blocks(out)
                    yield v2.ToolCallSessionUpdate(
                        tool_call_id=tc_id,
                        status="completed",
                        raw_output=given(out),
                        content=[v2.Content(content=block) for block in converted],
                    )
                self._cleanup_tool_state(tc_id)

            # Tool call started; repeated starts (e.g. from the tool itself) update it
            case ToolCallStartEvent(
                tool_call_id=tc_id,
                tool_name=tool_name,
                title=title,
                kind=kind,
                locations=loc_items,
                raw_input=raw_input,
                field_meta=meta,
            ):
                state = self._get_or_create_tool_state(tc_id, tool_name, raw_input or {})
                acp_locations = [_location(i.path, i.line) for i in loc_items]
                if not state.started:
                    state.started = True
                    yield v2.ToolCallSessionUpdate(
                        tool_call_id=tc_id,
                        title=title,
                        name=state.tool_name,
                        kind=kind,
                        raw_input=given(raw_input),
                        locations=acp_locations or MISSING,
                        status="pending",
                        field_meta=given(meta),
                    )
                else:
                    yield v2.ToolCallSessionUpdate(
                        tool_call_id=tc_id,
                        title=title,
                        kind=kind,
                        locations=acp_locations or MISSING,
                        field_meta=given(meta),
                    )

            # Tool progress event - create state if needed (tool may emit progress before SDK event)
            case ToolCallProgressEvent(
                tool_call_id=tool_call_id,
                title=title,
                items=items,
                progress=progress,
                total=total,
                message=message,
                tool_input=tool_input,
                field_meta=meta,
            ) if tool_call_id:
                state = self._get_or_create_tool_state(tool_call_id, "unknown", {})
                # Streamed calls start with empty args; the final ones come with a progress
                new_input = tool_input if tool_input not in (None, state.raw_input) else None
                if new_input is not None:
                    state.raw_input = new_input
                if not state.started:
                    state.started = True
                    yield v2.ToolCallSessionUpdate(
                        tool_call_id=tool_call_id,
                        title=title or state.title,
                        name=MISSING if state.tool_name == "unknown" else state.tool_name,
                        kind=state.kind,
                        raw_input=state.raw_input,
                        status="pending",
                    )
                acp_content: list[v2.ToolCallContent] = []
                locations: list[v2.ToolCallLocation] = []
                for item in items:
                    match item:
                        case TerminalContentItem(terminal_id=tid):
                            acp_content.append(v2.Terminal(terminal_id=tid))
                        case TextContentItem(text=text):
                            acp_content.append(v2.Content(content=v2.TextContent(text=text)))
                        case FileContentItem(
                            content=file_content,
                            path=file_path,
                            start_line=start_line,
                            end_line=end_line,
                        ):
                            formatted = format_zed_code_block(
                                file_content, file_path, start_line, end_line
                            )
                            acp_content.append(v2.Content(content=v2.TextContent(text=formatted)))
                            locations.append(_location(file_path, start_line))
                        case DiffContentItem(path=diff_path, old_text=old, new_text=new):
                            change: v2.DiffChange = (
                                v2.AddDiffChange(path=diff_path)
                                if old is None
                                else v2.ModifyDiffChange(path=diff_path)
                            )
                            patch = v2.DiffPatch(
                                format="git_patch", text=git_patch(diff_path, old, new)
                            )
                            acp_content.append(v2.Diff(changes=[change], patch=patch))
                            locations.append(_location(diff_path))
                            state.has_content = True
                        case PatchContentItem(path=diff_path, patch=patch_text, status=status):
                            acp_content.append(_patch_content(diff_path, patch_text, status))
                            locations.append(_location(diff_path))
                        case LocationContentItem(path=loc_path, line=loc_line):
                            locations.append(_location(loc_path, loc_line))
                        case StatsContentItem():
                            # ACP has no place for counts. A text line would repeat what
                            # the tool's text (and grep's title) already says, and content
                            # appends: skipped.
                            pass
                        case AnswersContentItem():
                            # The tool's text result already gives the answers: skipped
                            pass
                        case ProgramCallsContentItem():
                            # The calls come as text too: skipped
                            pass

                effective_title = title
                if not effective_title and (progress is not None or message):
                    if progress is not None and total:
                        pct = int(progress / total * 100)
                        effective_title = f"{message} ({pct}%)" if message else f"Progress: {pct}%"
                    elif message:
                        effective_title = message

                yield v2.ToolCallSessionUpdate(
                    tool_call_id=tool_call_id,
                    title=given(effective_title),
                    status="in_progress",
                    content=acp_content or MISSING,
                    locations=locations or MISSING,
                    raw_input=given(new_input),
                    field_meta=given(meta),
                )
                if acp_content:
                    state.has_content = True

            case FinalResultEvent():
                pass

            case StreamCompleteEvent(message=message):
                if message.usage.total_tokens > 0:
                    self.last_usage = to_usage(message.usage)
                    self.token_totals.add(message.usage, message.model_name)
                    # The run's model calls in one update, before the state returns to idle
                    yield v2.TokenUsage(usage=self.last_usage, model=given(message.model_name))
                if message.cost_info:
                    self.session_cost += message.cost_info.total_cost
                cost = (
                    v2.Cost(amount=float(self.session_cost), currency="USD")
                    if self.session_cost
                    else MISSING
                )
                total = given(self.token_totals.to_cumulative())
                # Without the window size a fill level would be made up: the cost and the
                # token total are patch fields and go alone then
                if self.context_window and (used := context_tokens(message)) is not None:
                    yield v2.UsageUpdate(
                        used=used, size=self.context_window, cost=cost, cumulative_usage=total
                    )
                elif cost is not MISSING or total is not MISSING:
                    yield v2.UsageUpdate(cost=cost, cumulative_usage=total)

            case PlanUpdateEvent(entries=entries):
                acp_entries = [
                    v2.PlanEntry(content=e.content, priority=e.priority, status=e.status)
                    for e in entries
                ]
                yield v2.PlanUpdate(plan=v2.PlanItems(plan_id=PLAN_ID, entries=acp_entries))

            case PromptSuggestionEvent(suggestions=suggestions) if self.use_prompt_suggestions:
                yield v2.PromptSuggestionsUpdate(
                    suggestions=[
                        v2.PromptSuggestion(prompt=[v2.TextContent(text=s)]) for s in suggestions
                    ]
                )

            case CompactionEvent(phase=phase, error=error):
                # One compaction per run; a later "completed" event patches the same entity
                compaction_id = f"compaction-{self._current_message_id}"
                status_map: dict[str, str] = {
                    "starting": "in_progress",
                    "completed": "completed",
                    "failed": "failed",
                }
                yield v2.CompactionUpdate(
                    compaction_id=compaction_id,
                    status=status_map[phase],
                    error=given(error),
                )

            case NoticeEvent(severity=severity, title=title, description=description):
                yield v2.Notice(
                    severity=severity,
                    title=title,
                    description=given(description),
                )

            case TaskStartedEvent(task_id=task_id, description=description, background=True):
                self.background_tasks[task_id] = description

            case TaskUpdatedEvent(task_id=task_id, background=True):
                self.background_tasks.setdefault(task_id, event.description or "Background task")

            case TaskFinishedEvent(task_id=task_id, status=status, summary=summary) if (
                task_id in self.background_tasks
            ):
                description = self.background_tasks.pop(task_id)
                title = f"Background task {status}: {description}"
                severity: NoticeSeverity = "info" if status == "completed" else "warning"
                yield v2.Notice(severity=severity, title=title, description=given(summary))

            case TaskStartedEvent() | TaskUpdatedEvent() | TaskFinishedEvent():
                pass  # Foreground tasks are shown through the tool call that runs them

            case RetryEvent():
                yield v2.Notice(
                    severity="warning",
                    title="Retrying request",
                    description=event.format(),
                )

            case RunErrorEvent(message=message, agent_name=agent_name):
                yield v2.Notice(
                    severity="error",
                    title=agent_name or "Error",
                    description=message,
                )

            case _:
                logger.debug("Unhandled event", event_type=type(event).__name__)
