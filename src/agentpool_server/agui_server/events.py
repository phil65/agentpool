"""The AG-UI events of a run, built from the turn of any agent.

Every agent type streams our events, each with its own habits: some announce a text before
its first piece, some don't; some stream a tool call's arguments, some send them at once.
The protocol is strict: an item is opened, extended and closed, and everything is closed
before the run finishes (https://docs.ag-ui.com/spec/1.0/basic/patterns/streaming). So this
keeps track of what is open and opens or closes what an event needs.

A turn that waits for the client spans several runs: :class:`TurnItems` is what the next run
has to know of the earlier ones.
"""

from dataclasses import dataclass, field
import json
import time
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from ag_ui.core import (
    PROTOCOL_VERSION,
    ActivityDeltaEvent,
    ActivitySnapshotEvent,
    CustomEvent as AGUICustomEvent,
    RawEvent,
    ReasoningEndEvent,
    ReasoningMessageContentEvent,
    ReasoningMessageEndEvent,
    ReasoningMessageStartEvent,
    ReasoningStartEvent,
    RunErrorEvent as AGUIRunErrorEvent,
    RunFinishedCancelledOutcome,
    RunFinishedEvent,
    RunFinishedInterruptOutcome,
    RunFinishedSuccessOutcome,
    RunStartedEvent as AGUIRunStartedEvent,
    StateDeltaEvent,
    StateSnapshotEvent,
    SubagentErrorEvent,
    SubagentFinishedEvent,
    SubagentFinishedSuspendedOutcome,
    SubagentStartedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
    TokenUsage,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    ToolCallStartEvent as AGUIToolCallStartEvent,
)
from pydantic import ValidationError
from pydantic_ai import (
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    RequestUsage,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
    ToolReturnPart,
)
from pydantic_ai.messages import AudioUrl, BinaryContent, DocumentUrl, ImageUrl, VideoUrl
from pydantic_core import to_jsonable_python

from agentpool.agents.agui_agent.agui_converters import to_agui_input_content
from agentpool.agents.agui_agent.thread import Thread
from agentpool.agents.agui_agent.translator import PLAN_ACTIVITY
from agentpool.agents.events import (
    CustomEvent,
    NoticeEvent,
    PlanUpdateEvent,
    RunErrorEvent,
    RunStartedEvent,
    StepCompletedEvent,
    StepStartedEvent,
    StreamCompleteEvent,
    SubAgentEvent,
    ToolCallCompleteEvent,
    ToolCallStartEvent,
)
from agentpool.log import get_logger
from agentpool.turns import TurnCancelled


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from ag_ui.core import ContentPart, Event, Interrupt, RunAgentInput, RunFinishedOutcome
    from pydantic_ai import RunUsage

    from agentpool.agents.events import RichAgentStreamEvent


logger = get_logger(__name__)

_OUTPUT_TOOL = "final_result"
"""What pydantic-ai's output tools start with: their call is the run's result, no tool call."""

_MEDIA = (BinaryContent, ImageUrl, AudioUrl, VideoUrl, DocumentUrl)

_STANDALONE = (
    StateSnapshotEvent,
    StateDeltaEvent,
    ActivitySnapshotEvent,
    ActivityDeltaEvent,
    AGUICustomEvent,
)
"""Events a tool may return to send along: ones that open and close nothing."""


def _new_id() -> str:
    return str(uuid4())


def _is_version_1(declared: str | None) -> bool:
    """Whether the client declared AG-UI 1.0 or newer (none: it is from before versions)."""
    if declared is None:
        return False
    major, _, minor = declared.partition(".")
    readable = all(part.isascii() and part.isdigit() for part in (major, minor))
    return not readable or int(major) >= 1  # One we can't read is treated as a newer one


@dataclass
class _Call:
    """A tool call of the turn."""

    call_id: str
    wire_id: str
    """Its id for the client: the same, unless the thread has a call with that id already
    (not every model server makes unique ones, and a subagent's may equal its parent's)."""
    name: str
    lane: _Lane
    has_args: bool = False
    closed: bool = False
    answered: bool = False


@dataclass
class _Lane:
    """What one agent streams: the served one (no ``run_id``), or a subagent's invocation."""

    run_id: str | None = None
    name: str = ""
    parent: _Lane | None = None
    owner: _Call | None = None
    """The call that started the subagent."""
    message_id: str | None = None
    """The open text message."""
    reasoning_id: str | None = None
    """The open reasoning message (and its span)."""
    carrier_id: str | None = None
    """The assistant message tool calls belong to (this model step's)."""
    streamed_text: bool = False
    parts: dict[int, str] = field(default_factory=dict)
    """Tool calls whose arguments are streaming, by the index of their part."""


type _LaneKey = tuple[str | None, str, int]


@dataclass
class TurnItems:
    """What a turn has streamed, across its runs."""

    root: _Lane = field(default_factory=_Lane)
    calls: list[_Call] = field(default_factory=list)
    subagents: dict[_LaneKey, _Lane] = field(default_factory=dict)
    """The subagents at work."""
    failed: set[_LaneKey] = field(default_factory=set)
    """Subagents that failed: what they still send belongs to an ended invocation."""
    plan_ids: dict[str | None, str] = field(default_factory=dict)
    """The plan activity of each lane."""
    client_tools: frozenset[str] = frozenset()
    """Names of the application's tools: it runs them, so their results are its to give."""

    def call(self, call_id: str | None, lane: _Lane | None = None) -> _Call | None:
        """The call with ``call_id`` (of ``lane``): the latest one, best one still running."""
        calls = [
            call
            for call in self.calls
            if call.call_id == call_id and (lane is None or call.lane is lane)
        ]
        running = [call for call in calls if not call.answered]
        return next(reversed(running or calls), None)

    def wire_id(self, call_id: str) -> str:
        """The client's id for the call ``call_id``."""
        call = self.call(call_id)
        return call.wire_id if call is not None else call_id


class RunEvents:
    """Builds the events of one run."""

    def __init__(self, run_input: RunAgentInput, turn: TurnItems | None = None) -> None:
        """Build the run ``run_input`` asks for.

        Args:
            run_input: The request
            turn: What earlier runs of the turn streamed, if this run goes on with it
        """
        self.thread_id = run_input.thread_id
        self.run_id = run_input.run_id
        self.turn = turn or TurnItems()
        state = run_input.state if run_input.state is not None else {}
        self.thread = Thread(messages=list(run_input.messages), state=state)
        """The conversation as the client has it, with what this run adds."""
        self.final: StreamCompleteEvent[Any] | None = None
        """The turn's end, once it was reached."""
        self._speaks_1_0 = _is_version_1(run_input.protocol_version)
        self._error: RunErrorEvent | None = None
        self._started: list[_Call] = []
        """Tool calls started in this run."""
        self._announced: dict[str, _Lane] = {}
        """Subagents announced in this run and not closed yet, by their run id."""
        self._usage: dict[str | None, RequestUsage] = {}
        """Usage of this run's model requests, by model."""
        self._out: list[Event] = []

    # --- the run --------------------------------------------------------------------------

    def start(self) -> list[Event]:
        """The event opening the run."""
        self._emit(
            AGUIRunStartedEvent(
                thread_id=self.thread_id, run_id=self.run_id, protocol_version=PROTOCOL_VERSION
            )
        )
        return self._flush()

    def handle(self, event: RichAgentStreamEvent[Any]) -> list[Event]:
        """The events of one event of the agent (none for those a client can't show)."""
        self._handle(event, self.turn.root)
        return self._flush()

    def finish(self) -> list[Event]:
        """The events closing the run of a turn that ended."""
        message = self.final.message if self.final is not None else None
        if self._error is not None:
            return self.fail(self._error.message, self._error.code)
        ended = self.final.turn if self.final is not None else None
        if ended is not None and isinstance(ended.outcome, TurnCancelled):
            return self.cancel()
        result = None
        if message is not None:
            result = None if isinstance(message.content, str) else _jsonable(message.content)
            if not self.turn.root.streamed_text and message.content:
                # Nothing was streamed: structured output, or an agent that doesn't stream
                text = message.content if result is None else json.dumps(result)
                self._text(self.turn.root, str(text))
        for call in self.turn.calls:  # Nobody will answer these anymore
            if not call.answered and call.name not in self.turn.client_tools:
                self._close_call(call)
                self._result(call, "")
        self._close_all()
        self._finished(RunFinishedSuccessOutcome(), result=result)
        return self._flush()

    def cancel(self) -> list[Event]:
        """The events closing the run of a turn that was stopped."""
        self._close_all(stopped=True)
        # Clients from before 1.0 reject an outcome they don't know
        self._finished(RunFinishedCancelledOutcome() if self._speaks_1_0 else None)
        return self._flush()

    def fail(self, message: str, code: str | None = None) -> list[Event]:
        """The event ending a run that failed (it closes whatever is open)."""
        self._emit(AGUIRunErrorEvent(message=message, code=code, usage=self._usage_entries()))
        return self._flush()

    def pause(self, interrupts: Sequence[Interrupt]) -> list[Event]:
        """The events closing the run while the turn waits for the client.

        It waits for the results of the application's tools, or for answers of its user
        (``interrupts``); the client's next run brings them and goes on with the turn.
        """
        for interrupt in interrupts:
            if (call := self.turn.call(interrupt.tool_call_id)) is not None:
                interrupt.tool_call_id = call.wire_id
                interrupt.subagent_run_id = call.lane.run_id
        self._close_all(interrupts=interrupts)
        if interrupts:
            self._finished(RunFinishedInterruptOutcome(interrupts=list(interrupts)))
            return self._flush()
        pending = [call for call in self._started if not call.answered]
        outcome = RunFinishedSuccessOutcome()
        # The list has to be the application's calls exactly: without it, clients look for
        # the calls without a result themselves
        if self._speaks_1_0 and all(c.name in self.turn.client_tools for c in pending):
            outcome.pending_tool_call_ids = [call.wire_id for call in pending]
        self._finished(outcome)
        return self._flush()

    def running_calls(self) -> set[str]:
        """Ids of the calls that were started and have no result yet.

        Calls whose subagent is at work aren't counted: they wait for it.
        """
        delegated = [lane.owner for lane in self.turn.subagents.values()]
        return {
            call.call_id
            for call in self.turn.calls
            if not call.answered and not any(call is owner for owner in delegated)
        }

    def show_call(self, call_id: str, name: str, arguments: str) -> list[Event]:
        """Make sure the client has seen a call it has to act on."""
        call = self.turn.call(call_id) or self._open_call(self.turn.root, call_id, name)
        if not call.has_args:
            self._args(call, arguments)
        self._close_call(call)
        return self._flush()

    # --- the agent's events ---------------------------------------------------------------

    def _handle(self, event: RichAgentStreamEvent[Any], lane: _Lane) -> None:
        match event:
            case SubAgentEvent():
                self._handle_subagent(event)
            case (
                PartStartEvent(part=TextPart(content=text))
                | PartDeltaEvent(delta=TextPartDelta(content_delta=text))
            ):
                self._text(lane, text)
            case (
                PartStartEvent(part=ThinkingPart(content=text))
                | PartDeltaEvent(delta=ThinkingPartDelta(content_delta=str(text)))
            ):
                self._thinking(lane, text)
            case PartEndEvent(part=TextPart()):
                self._close_text(lane)
            case PartEndEvent(part=ThinkingPart()):
                self._close_reasoning(lane)
            case PartStartEvent(index=index, part=ToolCallPart() as part):
                if not part.tool_name.startswith(_OUTPUT_TOOL):
                    lane.parts[index] = part.tool_call_id
                    call = self._open_call(lane, part.tool_call_id, part.tool_name)
                    self._args(call, _arguments(part.args))
            case PartDeltaEvent(
                index=index, delta=ToolCallPartDelta(args_delta=str(delta), tool_call_id=call_id)
            ):
                # Arguments that don't come as text come again with the call's start
                if (call := self.turn.call(call_id or lane.parts.get(index), lane)) is not None:
                    self._args(call, delta)
            case ToolCallStartEvent(tool_call_id=call_id, tool_name=name, raw_input=raw_input):
                call = self._open_call(lane, call_id, name)
                if not call.has_args:
                    self._args(call, _arguments(raw_input))
                if call.has_args:
                    self._close_call(call)
            case ToolCallCompleteEvent():
                self._tool_completed(event, lane)
            case FunctionToolResultEvent(part=ToolReturnPart(metadata=metadata)):
                self._pass_on(metadata)
            case StepStartedEvent():
                self._next_step(lane)
            case StepCompletedEvent(usage=usage, model_name=model):
                self._usage.setdefault(model, RequestUsage()).incr(usage)
            case PlanUpdateEvent(entries=entries):
                plan_id = self.turn.plan_ids.setdefault(lane.run_id, _new_id())
                self._emit(
                    ActivitySnapshotEvent(
                        message_id=plan_id,
                        activity_type=PLAN_ACTIVITY,
                        content={"entries": [_jsonable(entry) for entry in entries]},
                        subagent_run_id=lane.run_id,
                    )
                )
            case CustomEvent():
                self._custom(event, lane)
            case NoticeEvent():
                notice = {"title": event.title, "severity": event.severity}
                if event.description is not None:
                    notice["description"] = event.description
                self._emit(
                    AGUICustomEvent(name="notice", value=notice, subagent_run_id=lane.run_id)
                )
            case RunErrorEvent() if lane is self.turn.root:
                self._error = event  # The run fails with it, once the turn has ended
            case StreamCompleteEvent() if lane is self.turn.root:
                self.final = event
            case _:
                pass

    def _handle_subagent(self, event: SubAgentEvent) -> None:
        key = (event.parent_tool_call_id, event.source_name, event.depth)
        if isinstance(event.event, RunStartedEvent):
            self.turn.failed.discard(key)  # It is asked again
        elif key in self.turn.failed:
            return  # Agents complete their stream after an error, too
        lane = self.turn.subagents.get(key)
        if lane is None:
            owner = self.turn.call(event.parent_tool_call_id)
            above = [
                known
                for (_, _, depth), known in self.turn.subagents.items()
                if depth == event.depth - 1
            ]
            parent = owner.lane if owner is not None else (above[-1] if above else None)
            lane = self.turn.subagents[key] = _Lane(
                run_id=_new_id(),
                name=event.source_name,
                parent=parent if parent is not None and parent.run_id is not None else None,
                owner=owner,
            )
        self._announce(lane)
        assert lane.run_id is not None
        match event.event:
            case StreamCompleteEvent(message=message):
                if not lane.streamed_text and message.content:
                    self._text(lane, _text_of(message.content))
                self._close_lane(lane)
                self._emit(SubagentFinishedEvent(subagent_run_id=lane.run_id))
            case RunErrorEvent(message=message, code=code):
                self._close_lane(lane)
                self.turn.failed.add(key)
                self._emit(
                    SubagentErrorEvent(subagent_run_id=lane.run_id, message=message, code=code)
                )
            case inner:
                self._handle(inner, lane)
                return
        self._announced.pop(lane.run_id, None)
        del self.turn.subagents[key]

    def _announce(self, lane: _Lane) -> None:
        """Announce a subagent, once in each run it works in."""
        if lane.run_id is None or lane.run_id in self._announced:
            return
        if lane.parent is not None:
            self._announce(lane.parent)
        self._announced[lane.run_id] = lane
        self._emit(
            SubagentStartedEvent(
                subagent_run_id=lane.run_id,
                name=lane.name,
                parent_subagent_run_id=lane.parent.run_id if lane.parent is not None else None,
                parent_tool_call_id=lane.owner.wire_id if lane.owner is not None else None,
            )
        )

    def _tool_completed(self, event: ToolCallCompleteEvent, lane: _Lane) -> None:
        call = self.turn.call(event.tool_call_id, lane)
        if call is None:
            call = self._open_call(lane, event.tool_call_id, event.tool_name)
        if call.answered:
            return
        if not call.has_args:
            self._args(call, _arguments(event.tool_input))
        self._close_call(call)
        if event.tool_name in self.turn.client_tools:
            call.answered = True  # By the client: it has the result
        else:
            content = _result_content(event.tool_result)
            self._result(call, content or event.error or "")
        self._next_step(call.lane)

    def _pass_on(self, metadata: Any) -> None:
        """Send the AG-UI events a tool returned with its result (``ToolReturn.metadata``)."""
        events: Iterable[Any] = metadata if isinstance(metadata, list | tuple) else [metadata]
        for event in events:
            if isinstance(event, _STANDALONE):
                self._emit(event.model_copy())

    def _custom(self, event: CustomEvent[Any], lane: _Lane) -> None:
        """A custom event; those of an AG-UI agent as the events they were."""
        data = event.event_data
        match event.source, event.event_type, data:
            case "ag-ui", "messages_snapshot", _:
                pass  # The remote conversation's: ours has its own messages
            case "ag-ui", "state_snapshot", _:
                self._emit(
                    StateSnapshotEvent(snapshot=_jsonable(data), subagent_run_id=lane.run_id)
                )
            case "ag-ui", "state_delta", list():
                try:
                    delta = StateDeltaEvent.model_validate({
                        "delta": data,
                        "subagentRunId": lane.run_id,
                    })
                except ValidationError:
                    logger.warning("Dropped a malformed state delta", exc_info=True)
                else:
                    self._emit(delta)
            case "ag-ui", _, {"activity_type": str(kind), "content": dict(content)}:
                self._emit(
                    ActivitySnapshotEvent(
                        message_id=str(data.get("message_id") or _new_id()),
                        activity_type=kind,
                        content=content,
                        subagent_run_id=lane.run_id,
                    )
                )
            case source, "raw", _:
                self._emit(
                    RawEvent(event=_jsonable(data), source=source, subagent_run_id=lane.run_id)
                )
            case _:
                value = _jsonable(data)
                self._emit(
                    AGUICustomEvent(name=event.event_type, value=value, subagent_run_id=lane.run_id)
                )

    # --- items ----------------------------------------------------------------------------

    def _text(self, lane: _Lane, text: str) -> None:
        if not text:
            return
        self._close_reasoning(lane)
        if lane.message_id is None:
            lane.message_id = lane.carrier_id = _new_id()
            self._emit(
                TextMessageStartEvent(
                    message_id=lane.message_id, role="assistant", subagent_run_id=lane.run_id
                )
            )
        lane.streamed_text = True
        self._emit(
            TextMessageContentEvent(
                message_id=lane.message_id, delta=text, subagent_run_id=lane.run_id
            )
        )

    def _thinking(self, lane: _Lane, text: str) -> None:
        if not text:
            return
        self._close_text(lane)
        lane.carrier_id = None  # What follows is a new message, after the reasoning
        if lane.reasoning_id is None:
            lane.reasoning_id = _new_id()
            owner = lane.run_id
            self._emit(ReasoningStartEvent(message_id=lane.reasoning_id, subagent_run_id=owner))
            self._emit(
                ReasoningMessageStartEvent(
                    message_id=lane.reasoning_id, role="reasoning", subagent_run_id=owner
                )
            )
        self._emit(
            ReasoningMessageContentEvent(
                message_id=lane.reasoning_id, delta=text, subagent_run_id=lane.run_id
            )
        )

    def _close_text(self, lane: _Lane) -> None:
        if (message_id := lane.message_id) is not None:
            lane.message_id = None
            self._emit(TextMessageEndEvent(message_id=message_id, subagent_run_id=lane.run_id))

    def _close_reasoning(self, lane: _Lane) -> None:
        if (message_id := lane.reasoning_id) is not None:
            lane.reasoning_id = None
            owner = lane.run_id
            self._emit(ReasoningMessageEndEvent(message_id=message_id, subagent_run_id=owner))
            self._emit(ReasoningEndEvent(message_id=message_id, subagent_run_id=owner))

    def _next_step(self, lane: _Lane) -> None:
        """Close what the model said: what it says next is a new message."""
        self._close_reasoning(lane)
        self._close_text(lane)
        lane.carrier_id = None
        lane.parts.clear()

    def _open_call(self, lane: _Lane, call_id: str, name: str) -> _Call:
        """The running call ``call_id`` of ``lane``, started if there is none."""
        known = self.turn.call(call_id, lane)
        if known is not None and not known.answered:
            return known
        self._close_reasoning(lane)
        self._close_text(lane)
        if lane.carrier_id is None:
            # An empty message for the call to belong to: without it, clients make one up,
            # with an id we don't know
            lane.carrier_id = _new_id()
            owner = lane.run_id
            self._emit(
                TextMessageStartEvent(
                    message_id=lane.carrier_id, role="assistant", subagent_run_id=owner
                )
            )
            self._emit(TextMessageEndEvent(message_id=lane.carrier_id, subagent_run_id=owner))
        wire_id = call_id
        while not wire_id or self.thread.tool_call(wire_id) is not None:
            wire_id = f"{call_id or 'call'}-{uuid4().hex[:8]}"
        call = _Call(call_id, wire_id, name, lane)
        self.turn.calls.append(call)
        self._started.append(call)
        self._emit(
            AGUIToolCallStartEvent(
                tool_call_id=wire_id,
                tool_call_name=name,
                parent_message_id=lane.carrier_id,
                subagent_run_id=lane.run_id,
            )
        )
        return call

    def _args(self, call: _Call, delta: str) -> None:
        if not delta or call.closed:
            return
        call.has_args = True
        self._emit(
            ToolCallArgsEvent(
                tool_call_id=call.wire_id, delta=delta, subagent_run_id=call.lane.run_id
            )
        )

    def _close_call(self, call: _Call) -> None:
        if not call.closed:
            call.closed = True
            self._emit(
                ToolCallEndEvent(tool_call_id=call.wire_id, subagent_run_id=call.lane.run_id)
            )

    def _result(self, call: _Call, content: str | list[ContentPart]) -> None:
        call.answered = True
        self._emit(
            ToolCallResultEvent(
                message_id=_new_id(),
                tool_call_id=call.wire_id,
                content=content,
                role="tool",
                subagent_run_id=call.lane.run_id,
            )
        )

    def _close_lane(self, lane: _Lane) -> None:
        self._next_step(lane)
        for call in self.turn.calls:
            if call.lane is lane:
                self._close_call(call)

    def _close_all(self, *, interrupts: Sequence[Interrupt] = (), stopped: bool = False) -> None:
        """Close everything that is open: the run ends."""
        self._close_lane(self.turn.root)
        for lane in self.turn.subagents.values():
            self._close_lane(lane)
        for run_id in reversed(list(self._announced)):  # Subagents before their parents
            if stopped:
                message = "Stopped with the run"
                self._emit(SubagentErrorEvent(subagent_run_id=run_id, message=message))
                continue
            outcome = None
            if self.final is None:  # The turn goes on later, and the subagent with it
                ids = [i.id for i in interrupts if i.subagent_run_id == run_id]
                outcome = SubagentFinishedSuspendedOutcome(interrupt_ids=ids or None)
            self._emit(SubagentFinishedEvent(subagent_run_id=run_id, outcome=outcome))
        self._announced.clear()

    def _finished(self, outcome: RunFinishedOutcome | None, result: Any = None) -> None:
        self._emit(
            RunFinishedEvent(
                thread_id=self.thread_id,
                run_id=self.run_id,
                outcome=outcome,
                result=result,
                usage=self._usage_entries(),
            )
        )

    def _usage_entries(self) -> list[TokenUsage] | None:
        """Usage of this run, by model (None: the agent didn't tell)."""
        message = self.final.message if self.final is not None else None
        usage: dict[str | None, RequestUsage | RunUsage] = {**self._usage}
        if not usage and message is not None:
            usage = {message.model_name: message.usage}
        provider = message.provider_name if message is not None else None
        of_model = message.model_name if message is not None else None
        entries = [
            _usage_entry(used, model, provider if model == of_model else None)
            for model, used in usage.items()
            if used.input_tokens or used.output_tokens
        ]
        return entries or None

    def _emit(self, event: Event) -> None:
        if event.timestamp is None:
            event.timestamp = int(time.time() * 1000)
        self.thread.apply(event)
        self._out.append(event)

    def _flush(self) -> list[Event]:
        out, self._out = self._out, []
        return out


def _usage_entry(
    usage: RequestUsage | RunUsage, model: str | None, provider: str | None
) -> TokenUsage:
    """``usage`` by the protocol's accounting (a count nobody reported stays out)."""
    return TokenUsage(
        provider=provider,
        model=model,
        input_tokens=usage.input_tokens or None,
        output_tokens=usage.output_tokens or None,
        total_tokens=usage.input_tokens + usage.output_tokens,
        reasoning_tokens=usage.output_reasoning_tokens or None,
        cached_input_tokens=usage.cache_read_tokens or None,
        cache_write_input_tokens=usage.cache_write_tokens or None,
    )


def _arguments(args: str | Mapping[str, Any] | None) -> str:
    """A call's arguments as JSON text (nothing for none: they may still come)."""
    if not args:
        return ""
    return args if isinstance(args, str) else json.dumps(_jsonable(args), ensure_ascii=False)


def _text_of(content: Any) -> str:
    return content if isinstance(content, str) else json.dumps(_jsonable(content))


def _jsonable(value: Any) -> Any:
    """``value`` as JSON data, whatever it is."""
    return to_jsonable_python(value, fallback=str)


def _result_content(result: Any) -> str | list[ContentPart]:
    """A tool's result as a result's content: text, or parts if it has media."""
    items = result if isinstance(result, list | tuple) else [result]
    if any(isinstance(item, _MEDIA) for item in items):
        return to_agui_input_content([
            item if isinstance(item, (str, *_MEDIA)) else _text_of(item) for item in items
        ])
    return "" if result is None else _text_of(result)
