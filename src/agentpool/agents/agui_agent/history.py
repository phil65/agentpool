"""AG-UI conversations in our message history.

Each request of the protocol carries the whole conversation, in the agent's own messages:
their ids, metadata and encrypted reasoning have to come back as the agent sent them. So a
turn's answer keeps what the turn added to the thread in its metadata. That way it follows
the history wherever it goes: into storage, into forks, through truncation.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from agentpool.agents.agui_agent.agui_converters import model_messages_to_agui
from agentpool.agents.agui_agent.thread import Thread, dump_messages, load_messages
from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import Sequence

    from ag_ui.core import Message, ToolCall, ToolMessage

    from agentpool.messaging import ChatMessage


logger = get_logger(__name__)

THREAD_METADATA_KEY = "ag_ui"
"""Where an answer's metadata holds its turn's part of the thread."""


@dataclass
class ThreadRecord:
    """A session's thread during a turn, and how to keep what the turn adds to it."""

    thread: Thread = field(default_factory=Thread)
    open_interrupts: dict[str, str | None] = field(default_factory=dict)
    """Interrupts the last run stopped for that weren't answered: the call each is about."""
    _before: list[dict[str, Any]] = field(default_factory=list)
    """The messages the turn started with."""

    def mark_start(self) -> None:
        """Note that the messages so far are from earlier turns."""
        self._before = dump_messages(self.thread.messages)

    def metadata(self) -> dict[str, Any]:
        """What the turn's answer keeps: the messages the turn added, and the state.

        An agent may restate the conversation (a snapshot). If that changed earlier
        messages, all of them are kept, and replace the ones kept before.
        """
        messages = dump_messages(self.thread.messages)
        start = len(self._before)
        complete = messages[:start] != self._before
        data: dict[str, Any] = {
            "messages": messages if complete else messages[start:],
            "state": self.thread.state,
        }
        if complete:
            data["complete"] = True
        if self.open_interrupts:
            data["open_interrupts"] = self.open_interrupts
        return data


def open_thread(history: Sequence[ChatMessage[Any]]) -> ThreadRecord:
    """The thread of a conversation, ready for its next turn."""
    record = ThreadRecord()
    thread = record.thread
    for index, message in enumerate(history):
        if (kept := _kept(message)) is not None:
            messages, data = kept
            thread.messages = [*([] if data.get("complete") else thread.messages), *messages]
            thread.state = data.get("state", {})
            record.open_interrupts = dict(data.get("open_interrupts", {}))
            continue
        following = history[index + 1] if index + 1 < len(history) else None
        if message.role == "user" and following is not None and _kept(following) is not None:
            continue  # The prompt of a turn whose answer has it
        converted = model_messages_to_agui(message.to_pydantic_ai(), message.message_id)
        thread.messages.extend(converted)
        record.open_interrupts = {}
    asked = set(record.open_interrupts.values())
    for call in thread.unanswered_calls():  # Agents can't go on from a call without a result
        if call.id not in asked:  # Else the agent makes the call, or tells its model
            thread.answer(unanswered(call, "The call was not run"))
    record.mark_start()
    return record


def unanswered(call: ToolCall, reason: str) -> ToolMessage:
    """The result of a call nobody ran (with the same id whenever we say so)."""
    from ag_ui.core import ToolMessage

    return ToolMessage(
        id=f"unanswered-{call.id}", tool_call_id=call.id, content=reason, error=reason
    )


def _kept(message: ChatMessage[Any]) -> tuple[list[Message], dict[str, Any]] | None:
    """What an answer kept of its turn (None: not the answer of an AG-UI turn)."""
    data = message.metadata.get(THREAD_METADATA_KEY)
    if not isinstance(data, dict):
        return None
    try:
        return load_messages(data.get("messages")), data
    except ValidationError:
        logger.warning("Unreadable AG-UI messages in the history", exc_info=True)
        return None
