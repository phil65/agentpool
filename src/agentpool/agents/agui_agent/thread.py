"""An AG-UI conversation as its client holds it: messages, state and activities.

The protocol is stateless: the client applies a run's events to its copy of the
conversation and sends that copy with the next run. Ids, metadata and encrypted reasoning
have to come back as they were sent, so the copy consists of the protocol's own messages,
not of ones rebuilt from ours.

The AG-UI server keeps the same copy of what it sends, to recognize the conversation when
it comes back.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import TypeAdapter

from agentpool.log import get_logger
from agentpool.utils.json_patch import JsonPatchError, apply_patch


if TYPE_CHECKING:
    from collections.abc import Sequence

    from ag_ui.core import AssistantMessage, Event, Message, ToolCall, ToolMessage


logger = get_logger(__name__)


def dump_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """``messages`` as JSON data."""
    return [message.model_dump(mode="json", by_alias=True) for message in messages]


def load_messages(data: Any) -> list[Message]:
    """Messages from ``dump_messages``.

    Raises:
        ValidationError: ``data`` holds something else
    """
    from ag_ui.core import Message

    return TypeAdapter[list[Message]](list[Message]).validate_python(data)


@dataclass
class Activity:
    """Structured progress, e.g. a plan (what the client renders as a widget)."""

    activity_type: str
    content: dict[str, Any]


@dataclass
class Thread:
    """A conversation, kept up to date with the events of its runs."""

    messages: list[Message] = field(default_factory=list)
    """The conversation so far (activities aside: they never go back to the producer)."""
    state: Any = field(default_factory=dict)
    """The state the agent and the application share."""
    activities: dict[str, Activity] = field(default_factory=dict)
    """The activities shown, by message id."""
    restated: bool = False
    """Whether the producer restated the messages (a snapshot), instead of only adding some."""

    def message(self, message_id: str) -> Message | None:
        """The message with ``message_id``, if there is one."""
        return next((m for m in reversed(self.messages) if m.id == message_id), None)

    def tool_call(self, tool_call_id: str) -> ToolCall | None:
        """The tool call with ``tool_call_id``, if there is one."""
        from ag_ui.core import AssistantMessage

        for message in reversed(self.messages):
            if isinstance(message, AssistantMessage):
                for call in message.tool_calls or []:
                    if call.id == tool_call_id:
                        return call
        return None

    def unanswered_calls(self) -> list[ToolCall]:
        """The tool calls without a result, in the order they were made."""
        from ag_ui.core import AssistantMessage, ToolMessage

        answered = {m.tool_call_id for m in self.messages if isinstance(m, ToolMessage)}
        return [
            call
            for message in self.messages
            if isinstance(message, AssistantMessage)
            for call in message.tool_calls or []
            if call.id not in answered
        ]

    def answer(self, result: ToolMessage) -> None:
        """Add a tool's result after its call (behind results the call's message has).

        Models want a call answered before anything else is said.
        """
        from ag_ui.core import AssistantMessage, ToolMessage

        for index, message in enumerate(self.messages):
            if isinstance(message, AssistantMessage) and any(
                call.id == result.tool_call_id for call in message.tool_calls or []
            ):
                position = index + 1
                while position < len(self.messages) and isinstance(
                    self.messages[position], ToolMessage
                ):
                    position += 1
                self.messages.insert(position, result)
                return
        self.messages.append(result)

    def apply(self, event: Event) -> None:  # noqa: PLR0915
        """Apply an event of a run (expanded and verified, see ``protocol``)."""
        from ag_ui.core import (
            ActivityDeltaEvent,
            ActivitySnapshotEvent,
            AssistantMessage,
            DeveloperMessage,
            FunctionCall,
            MessagesSnapshotEvent,
            ReasoningEncryptedValueEvent,
            ReasoningMessage,
            ReasoningMessageContentEvent,
            ReasoningMessageEndEvent,
            ReasoningMessageStartEvent,
            StateDeltaEvent,
            StateSnapshotEvent,
            SystemMessage,
            TextMessageContentEvent,
            TextMessageEndEvent,
            TextMessageStartEvent,
            ToolCall,
            ToolCallArgsEvent,
            ToolCallEndEvent,
            ToolCallResultEvent,
            ToolCallStartEvent,
            ToolMessage,
            UserMessage,
        )

        match event:
            case TextMessageStartEvent(message_id=message_id):
                if self.message(message_id) is None:  # Else it is reopened: it goes on
                    self.messages.append(_text_message(event))
                self._merge_metadata(message_id, event.metadata)
            case TextMessageContentEvent(message_id=message_id, delta=delta):
                match self.message(message_id):
                    case (
                        AssistantMessage() | UserMessage() | SystemMessage() | DeveloperMessage()
                    ) as message:
                        content = message.content if isinstance(message.content, str) else ""
                        message.content = content + delta
                    case _:
                        pass
                self._merge_metadata(message_id, event.metadata)
            case TextMessageEndEvent(message_id=message_id):
                self._merge_metadata(message_id, event.metadata)
            case ToolCallStartEvent(tool_call_id=call_id, tool_call_name=name):
                if (call := self.tool_call(call_id)) is None:
                    call = ToolCall(id=call_id, function=FunctionCall(name=name, arguments=""))
                    carrier = self._carrier(event)
                    carrier.tool_calls = [*(carrier.tool_calls or []), call]
                _merge(call, event.metadata)
            case ToolCallArgsEvent(tool_call_id=call_id, delta=delta):
                if (call := self.tool_call(call_id)) is not None:
                    call.function.arguments += delta
                    _merge(call, event.metadata)
            case ToolCallEndEvent(tool_call_id=call_id):
                if (call := self.tool_call(call_id)) is not None:
                    _merge(call, event.metadata)
            case ToolCallResultEvent(message_id=message_id, tool_call_id=call_id):
                result = ToolMessage(
                    id=message_id,
                    tool_call_id=call_id,
                    content=event.content,
                    metadata=event.metadata,
                    subagent_run_id=event.subagent_run_id,
                )
                self.answer(result)
            case ReasoningMessageStartEvent(message_id=message_id):
                if self.message(message_id) is None:
                    thought = ReasoningMessage(
                        id=message_id, content="", subagent_run_id=event.subagent_run_id
                    )
                    self.messages.append(thought)
                self._merge_metadata(message_id, event.metadata)
            case ReasoningMessageContentEvent(message_id=message_id, delta=delta):
                if isinstance(message := self.message(message_id), ReasoningMessage):
                    message.content += delta
                self._merge_metadata(message_id, event.metadata)
            case ReasoningMessageEndEvent(message_id=message_id):
                self._merge_metadata(message_id, event.metadata)
            case ReasoningEncryptedValueEvent():
                self._store_encrypted_value(event)
            case StateSnapshotEvent(snapshot=snapshot):
                self.state = snapshot
            case StateDeltaEvent(delta=delta):
                patch = [operation.model_dump(by_alias=True) for operation in delta]
                try:
                    self.state = apply_patch(self.state, patch)
                except JsonPatchError as e:
                    logger.warning("An AG-UI state delta doesn't apply: skipped", error=str(e))
            case MessagesSnapshotEvent(messages=messages):
                self._reconcile(messages)
            case ActivitySnapshotEvent(message_id=message_id, activity_type=kind, content=content):
                if event.replace is not False or message_id not in self.activities:
                    self.activities[message_id] = Activity(kind, content)
            case ActivityDeltaEvent(message_id=message_id, activity_type=kind, patch=operations):
                if (activity := self.activities.get(message_id)) is None:
                    logger.warning("An AG-UI activity delta without its activity: skipped")
                    return
                patch = [operation.model_dump(by_alias=True) for operation in operations]
                try:
                    content = apply_patch(activity.content, patch)
                except JsonPatchError as e:
                    logger.warning("An AG-UI activity delta doesn't apply: skipped", error=str(e))
                    return
                self.activities[message_id] = Activity(kind, content)
            case _:
                pass

    def _carrier(self, event: Any) -> AssistantMessage:
        """The assistant message a starting tool call belongs to (added if there is none)."""
        from ag_ui.core import AssistantMessage

        parent_id = event.parent_message_id
        if parent_id is not None and isinstance(
            parent := self.message(parent_id), AssistantMessage
        ):
            return parent
        carrier = AssistantMessage(
            id=parent_id or event.tool_call_id, subagent_run_id=event.subagent_run_id
        )
        self.messages.append(carrier)
        return carrier

    def _merge_metadata(self, message_id: str, metadata: dict[str, Any] | None) -> None:
        if metadata and (message := self.message(message_id)) is not None:
            message.metadata = {**(message.metadata or {}), **metadata}

    def _store_encrypted_value(self, event: Any) -> None:
        """Keep a provider's encrypted reasoning with what it belongs to, to return it."""
        from ag_ui.core import ActivityMessage

        if event.subtype == "tool-call":
            if (call := self.tool_call(event.entity_id)) is not None:
                call.encrypted_value = event.encrypted_value
                return
        elif (message := self.message(event.entity_id)) is not None:
            assert not isinstance(message, ActivityMessage)  # Those aren't kept as messages
            message.encrypted_value = event.encrypted_value
            return
        logger.warning("An AG-UI encrypted value for something unknown: dropped")

    def _reconcile(self, snapshot: Sequence[Message]) -> None:
        """Take over the producer's messages (``MESSAGES_SNAPSHOT``).

        Messages we know are replaced in place, new ones appended, and ones the producer
        doesn't have dropped, except reasoning it may not track (unless it sends some).
        """
        from ag_ui.core import ActivityMessage, ReasoningMessage

        for message in snapshot:
            if isinstance(message, ActivityMessage):
                self.activities[message.id] = Activity(message.activity_type, message.content)
        restated = {m.id: m for m in snapshot if not isinstance(m, ActivityMessage)}
        tracks_reasoning = any(isinstance(m, ReasoningMessage) for m in restated.values())
        kept: list[Message] = []
        for message in self.messages:
            if (replacement := restated.pop(message.id, None)) is not None:
                kept.append(replacement)
            elif isinstance(message, ReasoningMessage) and not tracks_reasoning:
                kept.append(message)
        self.messages = [*kept, *restated.values()]
        self.restated = True


def _text_message(event: Any) -> Message:
    """The message a ``TEXT_MESSAGE_START`` opens."""
    from ag_ui.core import AssistantMessage, DeveloperMessage, SystemMessage, UserMessage

    match event.role:
        case "user":
            kind: type[UserMessage | SystemMessage | DeveloperMessage] = UserMessage
        case "system":
            kind = SystemMessage
        case "developer":
            kind = DeveloperMessage
        case _:
            return AssistantMessage(
                id=event.message_id,
                content="",
                name=event.name,
                subagent_run_id=event.subagent_run_id,
            )
    return kind(
        id=event.message_id,
        content="",
        name=event.name,
        subagent_run_id=event.subagent_run_id,
    )


def _merge(call: ToolCall, metadata: dict[str, Any] | None) -> None:
    if metadata:
        call.metadata = {**(call.metadata or {}), **metadata}
