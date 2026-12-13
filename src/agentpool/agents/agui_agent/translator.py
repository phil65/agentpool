"""Translates the events of AG-UI runs into our stream events."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic_core import from_json

from agentpool.acp_utils import generate_tool_title, infer_tool_kind
from agentpool.agents.agui_agent.agui_converters import tool_result_text
from agentpool.agents.events import (
    CustomEvent,
    PartDeltaEvent,
    PartStartEvent,
    PlanUpdateEvent,
    RunErrorEvent,
    RunStartedEvent,
    StreamCompleteEvent,
    SubAgentEvent,
    ToolCallCompleteEvent,
    ToolCallStartEvent,
)
from agentpool.log import get_logger
from agentpool.messaging import ChatMessage
from agentpool.utils.todos import PlanEntry


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from ag_ui.core import Event, Message, ToolCall

    from agentpool.agents.agui_agent.thread import Thread
    from agentpool.agents.events import RichAgentStreamEvent


logger = get_logger(__name__)

PLAN_ACTIVITY = "PLAN"
"""The type of activities holding a plan (``{"entries": [...]}``)."""


def parse_arguments(call: ToolCall) -> dict[str, Any] | None:
    """The arguments of a tool call, or None if they are no JSON object."""
    if not call.function.arguments.strip():
        return {}
    try:
        arguments = from_json(call.function.arguments)
    except ValueError:
        return None
    return arguments if isinstance(arguments, dict) else None


@dataclass
class _Subagent:
    """A subagent invocation (announced, or only known from its events)."""

    name: str
    depth: int = 1
    parent_tool_call_id: str | None = None
    text: list[str] = field(default_factory=list)


@dataclass
class EventTranslator:
    """Our events for a turn's AG-UI events (the turn may span several runs).

    Call :meth:`translate` after the event was applied to the thread: that is where a
    tool call's arguments come together.
    """

    agent_name: str
    thread: Thread
    _parts: dict[str, int] = field(default_factory=dict)
    """Index of the part each streamed item is, by the item's id."""
    _shown: set[str] = field(default_factory=set)
    """Ids of the agent's messages whose text was streamed."""
    _owners: dict[str, str | None] = field(default_factory=dict)
    """The subagent each streamed item belongs to (its later events may not say)."""
    _subagents: dict[str, _Subagent] = field(default_factory=dict)
    _after_text: bool = False
    """Whether the last thing shown was a text message (the next one is a new paragraph)."""

    def translate(self, event: Event) -> Iterator[RichAgentStreamEvent[Any]]:
        """Our events for ``event``, wrapped in the subagent's they belong to."""
        from ag_ui.core import (
            MessagesSnapshotEvent,
            RunErrorEvent as AGUIRunErrorEvent,
            RunFinishedEvent,
            RunStartedEvent as AGUIRunStartedEvent,
            SubagentErrorEvent,
            SubagentFinishedEvent,
            SubagentStartedEvent,
        )

        match event:
            case AGUIRunStartedEvent() | RunFinishedEvent() | AGUIRunErrorEvent():
                pass  # The turn's, not a run's: the agent reports them
            case MessagesSnapshotEvent(messages=messages):
                data = [m.model_dump(mode="json", by_alias=True) for m in messages]
                yield CustomEvent(event_data=data, event_type="messages_snapshot", source="ag-ui")
                yield from self._unseen_text()
            case SubagentStartedEvent(subagent_run_id=run_id, name=name):
                subagent = self._started(event)
                started = RunStartedEvent(session_id=run_id, run_id=run_id, agent_name=name)
                yield self._wrap(subagent, started)
            case SubagentFinishedEvent(subagent_run_id=run_id, outcome=outcome):
                subagent = self._subagent(run_id)
                if outcome is None or outcome.type == "success":  # Else it goes on later
                    reply = ChatMessage[str](
                        content="".join(subagent.text), role="assistant", name=subagent.name
                    )
                    yield self._wrap(subagent, StreamCompleteEvent(message=reply))
            case SubagentErrorEvent(subagent_run_id=run_id, message=message, code=code):
                subagent = self._subagent(run_id)
                failed = RunErrorEvent(message=message, code=code, agent_name=subagent.name)
                yield self._wrap(subagent, failed)
            case _:
                owner = self._owner(event)
                if owner is None:
                    yield from self._translate(event, None)
                    return
                subagent = self._subagent(owner)
                for native in self._translate(event, subagent):
                    yield self._wrap(subagent, native)

    def _translate(
        self, event: Event, subagent: _Subagent | None
    ) -> Iterator[RichAgentStreamEvent[Any]]:
        from ag_ui.core import (
            ActivityDeltaEvent,
            ActivitySnapshotEvent,
            CustomEvent as AGUICustomEvent,
            RawEvent,
            ReasoningMessageContentEvent,
            ReasoningMessageStartEvent,
            StateDeltaEvent,
            StateSnapshotEvent,
            TextMessageContentEvent,
            TextMessageStartEvent,
            ToolCallArgsEvent,
            ToolCallEndEvent,
            ToolCallResultEvent,
            ToolCallStartEvent as AGUIToolCallStartEvent,
        )

        match event:
            case TextMessageStartEvent(message_id=message_id, role=role):
                if role not in (None, "assistant"):  # An echo of the user's message, say
                    return
                separator = "\n\n" if self._after_text and subagent is None else ""
                self._shown.add(message_id)
                if subagent is None:
                    self._after_text = True
                yield PartStartEvent.text(self._part(message_id), separator)
            case TextMessageContentEvent(message_id=message_id, delta=delta):
                if message_id not in self._shown:
                    return
                if subagent is not None:
                    subagent.text.append(delta)
                yield PartDeltaEvent.text(self._part(message_id), delta)
            case ReasoningMessageStartEvent(message_id=message_id):
                self._after_text = False
                yield PartStartEvent.thinking(self._part(message_id), "")
            case ReasoningMessageContentEvent(message_id=message_id, delta=delta):
                yield PartDeltaEvent.thinking(self._part(message_id), delta)
            case AGUIToolCallStartEvent(tool_call_id=call_id, tool_call_name=name):
                self._after_text = False
                yield PartStartEvent.tool_call(self._part(call_id), name, "", call_id)
            case ToolCallArgsEvent(tool_call_id=call_id, delta=delta):
                yield PartDeltaEvent.tool_call(self._part(call_id), delta, call_id)
            case ToolCallEndEvent(tool_call_id=call_id):
                if (call := self.thread.tool_call(call_id)) is not None:
                    yield tool_call_started(call)
            case ToolCallResultEvent(tool_call_id=call_id, content=content):
                call = self.thread.tool_call(call_id)
                text = tool_result_text(content)
                error = (event.model_extra or {}).get("error")  # A field of AG-UI 1.1
                yield ToolCallCompleteEvent(
                    tool_name=call.function.name if call is not None else "unknown",
                    tool_call_id=call_id,
                    tool_input=(parse_arguments(call) or {}) if call is not None else {},
                    tool_result=text,
                    agent_name=subagent.name if subagent is not None else self.agent_name,
                    message_id=event.message_id,
                    error=(error or text or "failed") if isinstance(error, str) else None,
                )
            case (
                ActivitySnapshotEvent(message_id=message_id)
                | ActivityDeltaEvent(message_id=message_id)
            ):
                yield from self._activity(message_id)
            case StateSnapshotEvent(snapshot=snapshot):
                yield CustomEvent(event_data=snapshot, event_type="state_snapshot", source="ag-ui")
            case StateDeltaEvent(delta=delta):
                patch = [operation.model_dump(by_alias=True) for operation in delta]
                yield CustomEvent(event_data=patch, event_type="state_delta", source="ag-ui")
            case RawEvent(event=raw, source=source):
                yield CustomEvent(event_data=raw, event_type="raw", source=source or "ag-ui")
            case AGUICustomEvent(name=name, value=value):
                yield CustomEvent(event_data=value, event_type=name, source="ag-ui")
            case _:
                pass  # Ends of items and steps: nothing of ours

    def _activity(self, message_id: str) -> Iterator[RichAgentStreamEvent[Any]]:
        """An activity as it stands now: a plan, or whatever the agent's widgets show."""
        if (activity := self.thread.activities.get(message_id)) is None:
            return
        kind = activity.activity_type
        if kind.upper() == PLAN_ACTIVITY and (entries := plan_entries(activity.content)):
            yield PlanUpdateEvent(entries=entries)
            return
        yield CustomEvent(
            event_data={
                "message_id": message_id,
                "activity_type": kind,
                "content": activity.content,
            },
            event_type=f"activity_{kind.lower()}",
            source="ag-ui",
        )

    def _unseen_text(self) -> Iterator[RichAgentStreamEvent[Any]]:
        """The text of the reply's messages that only came with a snapshot."""
        for message in reply_messages(self.thread.messages):
            if message.id in self._shown or not isinstance(message.content, str):
                continue
            self._shown.add(message.id)
            if message.content:
                separator = "\n\n" if self._after_text else ""
                self._after_text = True
                index = self._part(message.id)
                yield PartStartEvent.text(index, separator + message.content)

    def shown_texts(self) -> list[str]:
        """The texts of the reply as the thread has them now (a snapshot may change them)."""
        from ag_ui.core import AssistantMessage

        return [
            message.content
            for message in self.thread.messages
            if isinstance(message, AssistantMessage)
            and message.id in self._shown
            and message.subagent_run_id is None
            and message.content
        ]

    def _part(self, item_id: str) -> int:
        return self._parts.setdefault(item_id, len(self._parts))

    def _owner(self, event: Event) -> str | None:
        """The subagent an event belongs to: its own tag, else that of the item it continues."""
        from ag_ui.core import (
            ReasoningMessageContentEvent,
            ReasoningMessageStartEvent,
            TextMessageContentEvent,
            TextMessageStartEvent,
            ToolCallArgsEvent,
            ToolCallEndEvent,
            ToolCallStartEvent as AGUIToolCallStartEvent,
        )

        match event:
            case (
                TextMessageStartEvent(message_id=item, subagent_run_id=owner)
                | ReasoningMessageStartEvent(message_id=item, subagent_run_id=owner)
            ):
                self._owners[item] = owner
                return owner
            case AGUIToolCallStartEvent(tool_call_id=item, subagent_run_id=owner):
                if owner is None and event.parent_message_id is not None:
                    owner = self._owners.get(event.parent_message_id)
                self._owners[item] = owner
                return owner
            case (
                TextMessageContentEvent(message_id=item, subagent_run_id=owner)
                | ReasoningMessageContentEvent(message_id=item, subagent_run_id=owner)
                | ToolCallArgsEvent(tool_call_id=item, subagent_run_id=owner)
                | ToolCallEndEvent(tool_call_id=item, subagent_run_id=owner)
            ):
                return owner or self._owners.get(item)
            case _:
                return _tag(event)

    def _started(self, event: Any) -> _Subagent:
        """The subagent of a ``SUBAGENT_STARTED`` (a suspended one starts again later)."""
        run_id: str = event.subagent_run_id
        if (known := self._subagents.get(run_id)) is not None:
            return known
        parent = self._subagents.get(event.parent_subagent_run_id or "")
        subagent = _Subagent(
            name=event.name,
            depth=parent.depth + 1 if parent is not None else 1,
            parent_tool_call_id=event.parent_tool_call_id,
        )
        self._subagents[run_id] = subagent
        return subagent

    def _subagent(self, run_id: str) -> _Subagent:
        """The subagent ``run_id``, also if the agent never announced it."""
        return self._subagents.setdefault(run_id, _Subagent(name="subagent"))

    def _wrap(self, subagent: _Subagent, event: RichAgentStreamEvent[Any]) -> SubAgentEvent:
        return SubAgentEvent(
            source_name=subagent.name,
            source_type="agent",
            event=event,
            depth=subagent.depth,
            parent_tool_call_id=subagent.parent_tool_call_id,
        )


def _tag(event: Event) -> str | None:
    """The ``subagentRunId`` of an event that stands alone."""
    from ag_ui.core import (
        ActivityDeltaEvent,
        ActivitySnapshotEvent,
        CustomEvent as AGUICustomEvent,
        RawEvent,
        ToolCallResultEvent,
    )

    match event:
        case (
            ActivityDeltaEvent(subagent_run_id=owner)
            | ActivitySnapshotEvent(subagent_run_id=owner)
            | AGUICustomEvent(subagent_run_id=owner)
            | RawEvent(subagent_run_id=owner)
            | ToolCallResultEvent(subagent_run_id=owner)
        ):
            return owner
        case _:  # State is the run's, whoever changed it
            return None


def tool_call_started(call: ToolCall) -> ToolCallStartEvent:
    """The start of a tool call whose arguments are complete."""
    name, arguments = call.function.name, parse_arguments(call) or {}
    return ToolCallStartEvent(
        tool_call_id=call.id,
        tool_name=name,
        title=generate_tool_title(name, arguments),
        kind=infer_tool_kind(name),
        raw_input=arguments,
    )


def reply_messages(messages: Sequence[Message]) -> list[Message]:
    """The agent's own messages since the last one of the user."""
    from ag_ui.core import AssistantMessage, UserMessage

    last = max((i for i, m in enumerate(messages) if isinstance(m, UserMessage)), default=-1)
    return [
        m
        for m in messages[last + 1 :]
        if isinstance(m, AssistantMessage) and m.subagent_run_id is None
    ]


def plan_entries(content: dict[str, Any]) -> list[PlanEntry]:
    """The entries of a plan activity (``content``'s list, whatever it is called)."""
    items = content.get("entries")
    if not isinstance(items, list):
        items = next((value for value in content.values() if isinstance(value, list)), [])
    entries: list[PlanEntry] = []
    for item in items:
        match item:
            case str() as text if text:
                entries.append(PlanEntry(content=text))
            case (
                {"content": str(text)}
                | {"text": str(text)}
                | {"title": str(text)}
                | {"description": str(text)}
            ) if text:
                entry = PlanEntry(content=text)
                if (priority := item.get("priority")) in ("high", "medium", "low"):
                    entry.priority = priority
                if (status := item.get("status")) in ("pending", "in_progress", "completed"):
                    entry.status = status
                entries.append(entry)
            case _:
                pass
    return entries
