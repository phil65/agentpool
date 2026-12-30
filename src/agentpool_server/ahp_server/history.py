"""The turns of a stored conversation."""

from datetime import timedelta
from typing import TYPE_CHECKING, Any

from agentpool.turns import TURN_METADATA_KEY
from agentpool.utils.time_utils import datetime_to_ms
from agentpool_server.ahp_server.models import (
    ChatState,
    ChatTurnStartedAction,
    Message,
    MessageOrigin,
)
from agentpool_server.ahp_server.reducers import reduce_chat
from agentpool_server.ahp_server.reducers.status import Status
from agentpool_server.ahp_server.turn import TurnConverter
from agentpool_server.ahp_server.wire import timestamp
from agentpool_server.stored_messages import answer_events, prompt_text, user_text


if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    from pydantic import BaseModel

    from agentpool.messaging import ChatMessage
    from agentpool_server.ahp_server.content import ContentStore
    from agentpool_server.ahp_server.models import ModelSelection, Turn


class _History:
    """Makes turns from messages the way a running session does: actions and the reducer."""

    def __init__(self, contents: ContentStore, model: ModelSelection | None) -> None:
        self.contents = contents
        self.model = model
        self.now = 0
        self.converter: TurnConverter | None = None
        self.chat = ChatState(
            resource="", title="", status=Status.IDLE, modified_at=timestamp(), turns=[]
        )

    def emit(self, action: BaseModel) -> None:
        self.chat = reduce_chat(self.chat, action)

    def start(self, turn_id: str, text: str, time: datetime) -> TurnConverter:
        """Start the turn of a prompt; one that still runs ends (it has no answer)."""
        self.end()
        message = Message(text=text, origin=MessageOrigin(kind="user"), model=self.model)
        self.now = datetime_to_ms(time)
        self.emit(
            ChatTurnStartedAction(turn_id=turn_id, started_at=timestamp(time), message=message)
        )
        self.converter = TurnConverter(turn_id, self.emit, self.contents, clock=lambda: self.now)
        return self.converter

    def answer(self, message: ChatMessage[Any]) -> None:
        """Add an answer to the turn of its prompt, and end it."""
        if (converter := self.converter) is None:
            # Stored without its prompt, which is in the answer's exchange then
            seconds = message.response_time or 0
            started = message.timestamp - timedelta(seconds=seconds)
            turn_id = message.parent_id or message.message_id
            if any(turn.id == turn_id for turn in self.chat.turns):
                turn_id = message.message_id
            converter = self.start(turn_id, prompt_text(message) or "", started)
        for event in answer_events(message, agent_name=message.name or ""):
            converter.handle(event)
        self.now = max(self.now, datetime_to_ms(message.timestamp))
        match message.metadata.get(TURN_METADATA_KEY):
            case {"outcome": "cancelled"}:
                converter.cancel()
            case _:
                converter.complete()
        self.converter = None

    def end(self) -> None:
        if self.converter is not None:
            self.converter.cancel()
            self.converter = None


def restore_turns(
    messages: Sequence[ChatMessage[Any]], contents: ContentStore, model: ModelSelection | None
) -> list[Turn]:
    """The turns of a conversation (oldest first), each with ``model`` as the one it used.

    Clients show the model of the last turn as the chat's, and use it for the next.
    """
    history = _History(contents, model)
    for message in messages:
        if message.role == "user":
            history.start(message.message_id, user_text(message), message.timestamp)
        else:
            history.answer(message)
    history.end()
    return history.chat.turns
