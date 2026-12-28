"""Convert between Codex and AgentPool types.

Provides converters for:
- Event conversion (Codex streaming events -> AgentPool events)
- MCP server configs (Native configs -> Codex types)
"""

from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, assert_never
from uuid import uuid4

from codexed.exceptions import TurnFailedError
from codexed.models import (
    ErrorMessage,
    ItemAgentMessageDeltaNotification,
    ItemCommandExecutionOutputDeltaNotification,
    ItemCompletedEvent,
    ItemMcpToolCallProgressNotification,
    ItemPlanDeltaNotification,
    ItemReasoningSummaryTextDeltaNotification,
    ItemReasoningTextDeltaNotification,
    ItemStartedEvent,
    ThreadItemAgentMessage,
    ThreadItemCollabAgentToolCall,
    ThreadItemContextCompaction,
    ThreadItemFileChange,
    ThreadItemPlan,
    ThreadItemSubAgentActivity,
    ThreadItemUserMessage,
    ThreadItemWebSearch,
    ThreadTokenUsageUpdatedEvent,
    TurnCompletedEvent,
    TurnPlanUpdatedMessage,
    TurnStartedEvent,
)
from pydantic_ai import PartEndEvent, RunUsage, TextPart, ThinkingPart

from agentpool.agents.codex_agent.codex_converters import (
    _format_tool_result,
    _thread_item_to_tool_call_part,
    item_error,
    to_request_usage,
    to_run_usage,
    tool_start,
)
from agentpool.agents.codex_agent.notices import event_notice
from agentpool.agents.codex_agent.own_turns import is_spoken, user_text
from agentpool.agents.codex_agent.patches import applied_changes
from agentpool.agents.events import (
    CompactionEvent,
    PartDeltaEvent,
    PartStartEvent,
    PlanUpdateEvent,
    SteerInsertedEvent,
    StepCompletedEvent,
    TextContentItem,
    ToolCallCompleteEvent,
    ToolCallProgressEvent,
    UserMessageEvent,
)
from agentpool.agents.prompt_injection import SteerHandle
from agentpool.utils.streams.helpers import closing
from agentpool.utils.streams.streamed_response import StreamedResponse
from agentpool.utils.time_utils import get_now
from agentpool.utils.todos import PlanEntry


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
    from datetime import datetime

    from codexed.models import CodexEvent, ThreadItem, TurnError, TurnStatus

    from agentpool.agents.codex_agent.subagents import SubagentItem
    from agentpool.agents.events import RichAgentStreamEvent

type ThinkingSource = tuple[Literal["raw", "summary"], int]
"""Where a piece of thinking is from, and which section of the item it belongs to."""


@dataclass(kw_only=True)
class CodexStreamedResponse(StreamedResponse):
    """Streamed codex response."""

    stream: AsyncIterator[CodexEvent]
    _timestamp: datetime = field(default_factory=get_now)
    _model_name: str | None = None
    turn_usage: RunUsage | None = None
    """Usage of the turn's model requests, summed (None until Codex reported one)."""
    request_usages: list[RunUsage] = field(default_factory=list)
    """Usage of each of the turn's model requests."""
    _turn_status: TurnStatus | None = None
    turn_error: TurnError | None = None
    """Why the turn failed (``turn/completed`` with status ``failed``)."""
    _current_turn_id: str | None = None
    _pending_steers: deque[tuple[str, SteerHandle]] = field(default_factory=deque)
    """Steered messages submitted via ``turn/steer`` awaiting ``ThreadItemUserMessage``."""
    initial_user_seen: bool = False
    """Whether the turn's initial prompt ``ThreadItemUserMessage`` has been observed, or
    it has none (then the first one is a steer)."""
    interrupt: Callable[[str], Awaitable[Any]] | None = None
    """Sends ``turn/interrupt`` for a turn ID (the thread's ``turn_interrupt``)."""
    cwd: str | None = None
    """The thread's working directory (changed files may be named relative to it)."""
    on_subagent: Callable[[SubagentItem, str], None] | None = None
    """Called with items that name subagents, and the thread of the item."""
    final_response: str | None = None
    """The last message of the turn: its answer (earlier ones are commentary)."""
    _active_part: Literal["text", "thinking"] | None = None
    """Kind of the part being streamed."""
    _part_index: int = 0
    _after_text: bool = False
    """Whether the last part was a text: one right after it is a new paragraph."""
    _streamed: set[str] = field(default_factory=set)
    """Messages and plans whose text came in pieces (a review's answer comes whole)."""
    _tool_outputs: dict[str, list[str]] = field(default_factory=dict)
    """Output so far of the commands running."""
    _thinking_sources: dict[str, str] = field(default_factory=dict)
    """Whether the thinking shown of a reasoning item is the raw one or the summary."""
    _thinking_section: dict[str, int] = field(default_factory=dict)
    """Section of a reasoning item streamed last."""
    _reported_total: int | None = None
    """The thread's total tokens at the last step."""
    _interrupt_pending: bool = False
    """Interrupted before ``turn/started`` named the turn: interrupt it once it does."""

    async def request_interrupt(self) -> None:
        """Interrupt the turn: now if Codex named it already, else once it does.

        Codex names the turn only in ``turn/started``; an interrupt before that would
        find no turn and leave it running for nobody.
        """
        if self._current_turn_id is not None and self.interrupt is not None:
            await self.interrupt(self._current_turn_id)
        else:
            self._interrupt_pending = True

    def register_steer(self, text: str) -> SteerHandle:
        """Register a mid-turn steer (Codex has no ``turn/unsteer`` RPC, so withdraw is False)."""
        handle = SteerHandle(withdraw=None)
        self._pending_steers.append((text, handle))
        return handle

    def discard_steer(self, handle: SteerHandle) -> None:
        """Drop a steer whose ``turn/steer`` RPC failed before Codex accepted it."""
        for idx, (_, existing) in enumerate(self._pending_steers):
            if existing is handle:
                del self._pending_steers[idx]
                break
        handle.mark_not_inserted()

    def finish_steers(self) -> None:
        """Resolve any steers not observed before the turn ended as ``"not_inserted"``."""
        while self._pending_steers:
            _, handle = self._pending_steers.popleft()
            handle.mark_not_inserted()

    async def _get_event_iterator(self) -> AsyncIterator[RichAgentStreamEvent[Any]]:
        try:
            async with closing(self.stream) as stream:
                async for event in stream:
                    async for converted in self.convert(event):
                        yield converted
        except TurnFailedError:
            # Raised after the error event that ended the turn: ``turn_error`` has it
            if self.turn_error is None:
                raise
        for event in self.close_part():
            yield event

    def close_part(self) -> Iterator[PartEndEvent]:
        """End the text or thinking part being streamed, if one is."""
        match self._active_part:
            case "text":
                yield PartEndEvent(index=self._part_index, part=TextPart(content=""))
            case "thinking":
                yield PartEndEvent(index=self._part_index, part=ThinkingPart(content=""))
            case None:
                return
            case _ as unreachable:
                assert_never(unreachable)
        self._part_index += 1
        self._after_text = self._active_part == "text"
        self._active_part = None

    def _delta(
        self, kind: Literal["text", "thinking"], content: str
    ) -> Iterator[PartStartEvent | PartDeltaEvent | PartEndEvent]:
        """A piece of text or thinking, in a part of its kind (started if none is open)."""
        new = self._active_part != kind
        if new:
            yield from self.close_part()
            self._active_part = kind
        if kind == "text":
            if new:
                if self._after_text:
                    content = f"\n\n{content}"
                yield PartStartEvent.text(index=self._part_index, content="")
            yield PartDeltaEvent.text(index=self._part_index, content=content)
        else:
            if new:
                yield PartStartEvent.thinking(index=self._part_index, content="")
            yield PartDeltaEvent.thinking(index=self._part_index, content=content)

    def _thinking(self, item_id: str, source: ThinkingSource, content: str) -> Iterator[Any]:
        """A piece of thinking, from the source that came first for the item.

        Models with open reasoning send it raw and summarized: one of them is enough.
        """
        if self._thinking_sources.setdefault(item_id, source[0]) != source[0]:
            return
        if self._thinking_section.get(item_id, source[1]) != source[1]:
            content = f"\n\n{content}"  # Another paragraph of the same item
        self._thinking_section[item_id] = source[1]
        yield from self._delta("thinking", content)

    async def convert(self, event: CodexEvent) -> AsyncIterator[RichAgentStreamEvent[Any]]:  # noqa: PLR0915
        """The agentpool events for one Codex event of the turn."""
        match event:
            case TurnStartedEvent(params=data):
                await self._turn_named(data.turn.id)
            case TurnCompletedEvent(params=data):
                self._turn_status = data.turn.status
                self.turn_error = data.turn.error
            case ErrorMessage(params=data) if not data.will_retry:
                self._turn_status = "failed"
                self.turn_error = data.error
            case ThreadTokenUsageUpdatedEvent(params=data):
                # One update per model request (``last``); a repeated one (same
                # thread total) reports no new request
                total = data.token_usage.total.total_tokens
                if total != self._reported_total:
                    self._reported_total = total
                    self.turn_usage = self.turn_usage or RunUsage()
                    request_usage = to_run_usage(data.token_usage.last)
                    self.request_usages.append(request_usage)
                    self.turn_usage.incr(request_usage)
                    yield StepCompletedEvent(
                        step_id=str(uuid4()),
                        usage=to_request_usage(data.token_usage.last),
                        model_name=self._model_name,
                    )
            case ItemCommandExecutionOutputDeltaNotification(params=data):
                chunks = self._tool_outputs.setdefault(data.item_id, [])
                chunks.append(data.delta)
                # All output so far, replacing what was shown, wrapped in a code block
                items = [TextContentItem(text=f"```\n{''.join(chunks)}\n```")]
                yield ToolCallProgressEvent(
                    tool_call_id=data.item_id, items=items, replace_content=True
                )

            case (
                ItemAgentMessageDeltaNotification(params=data)
                | ItemPlanDeltaNotification(params=data)  # Plan mode's answer
            ):
                self._streamed.add(data.item_id)
                for e in self._delta("text", data.delta):
                    yield e
            case ItemReasoningTextDeltaNotification(params=data):
                for e in self._thinking(data.item_id, ("raw", data.content_index), data.delta):
                    yield e
            case ItemReasoningSummaryTextDeltaNotification(params=data):
                source = ("summary", data.summary_index)
                for e in self._thinking(data.item_id, source, data.delta):
                    yield e

            # User messages: skip the initial prompt; subsequent ones are steers. What the
            # user says in a voice session comes from Codex, at any time
            case ItemStartedEvent(params=data) if isinstance(data.item, ThreadItemUserMessage):
                if is_spoken(data.item):
                    if text := user_text(data.item):
                        for e in self.close_part():
                            yield e
                        yield UserMessageEvent(message_id=data.item.id, text=text)
                elif not self.initial_user_seen:
                    self.initial_user_seen = True
                elif self._pending_steers:
                    text, handle = self._pending_steers.popleft()
                    handle.mark_inserted()
                    yield SteerInsertedEvent(steer_id=handle.steer_id, text=text)

            case ItemStartedEvent(params=data) if isinstance(
                data.item, ThreadItemContextCompaction
            ):
                yield CompactionEvent(session_id=data.thread_id, phase="starting")
            case ItemCompletedEvent(params=data) if isinstance(
                data.item, ThreadItemContextCompaction
            ):
                yield CompactionEvent(session_id=data.thread_id, phase="completed")

            case ItemStartedEvent(params=data):
                for e in self.close_part():  # The item is something else
                    yield e
                if self._current_turn_id is None:  # A review's stream has no turn/started
                    await self._turn_named(data.turn_id)
                self._note_subagents(data.item, data.thread_id)
                if (start := tool_start(data.item)) is not None:
                    self._after_text = False  # A call is between the texts
                    yield start

            case ItemCompletedEvent(params=data):
                item = data.item
                self._tool_outputs.pop(item.id, None)
                self._note_subagents(item, data.thread_id)
                match item:
                    case ThreadItemAgentMessage(text=text) | ThreadItemPlan(text=text):
                        self.final_response = text
                        if text and item.id not in self._streamed:
                            for e in self._delta("text", text):
                                yield e
                    case ThreadItemFileChange(status="completed", changes=changes):
                        # The files before and after: recorded for diffs and reverts
                        yield ToolCallProgressEvent(
                            tool_call_id=item.id,
                            items=await applied_changes(changes, self.cwd),
                            replace_content=True,
                        )
                    case ThreadItemWebSearch(query=query) if query:  # Known only now
                        yield ToolCallProgressEvent(tool_call_id=item.id, title=f"Search: {query}")
                    case _:
                        pass
                if part := _thread_item_to_tool_call_part(item):
                    yield ToolCallCompleteEvent(
                        tool_name=part.tool_name,
                        tool_call_id=part.tool_call_id,
                        tool_input=part.args_as_dict(),
                        tool_result=await _format_tool_result(item),
                        agent_name="codex",  # Will be overridden by agent
                        message_id=data.turn_id,
                        error=item_error(item),
                    )

            case ItemMcpToolCallProgressNotification(params=data):
                yield ToolCallProgressEvent(tool_call_id=data.item_id, message=data.message)

            case TurnPlanUpdatedMessage(params=data):
                entries = [
                    PlanEntry(
                        content=step.step,
                        priority="medium",  # Codex doesn't provide priority
                        status="in_progress" if step.status == "inProgress" else step.status,
                    )
                    for step in data.plan
                ]
                yield PlanUpdateEvent(entries=entries)

            case _:
                if (notice := event_notice(event)) is not None:
                    yield notice

    async def _turn_named(self, turn_id: str) -> None:
        """Codex named the turn: interrupt it if that was asked for before."""
        self._current_turn_id = turn_id
        if self._interrupt_pending and self.interrupt is not None:
            self._interrupt_pending = False
            await self.interrupt(turn_id)

    def _note_subagents(self, item: ThreadItem, thread_id: str) -> None:
        """Tell the agent about subagents an item names: their activity comes separately."""
        if self.on_subagent is not None and isinstance(
            item, ThreadItemSubAgentActivity | ThreadItemCollabAgentToolCall
        ):
            self.on_subagent(item, thread_id)

    @property
    def model_name(self) -> str:
        """Get the model name of the response."""
        assert self._model_name
        return self._model_name

    @property
    def timestamp(self) -> datetime:
        """Get the timestamp of the response."""
        return self._timestamp
