"""ACP v2 history replay converter for ``session/resume`` with ``replayFrom``."""

import base64
from collections.abc import Sequence
from dataclasses import dataclass, field
import re
from typing import TYPE_CHECKING, Any, assert_never
from uuid import uuid4

from aclientp.schema import v2
from pydantic import MISSING
from pydantic_ai import (
    CapabilityLoadDeltaPart,
    CapabilityPart,
    CompactionPart,
    FilePart,
    InstructionBaselinePart,
    InstructionDeltaPart,
    ModelRequest,
    ModelSettingsDeltaPart,
    NativeToolCallPart,
    NativeToolReturnPart,
    RetryFeedbackPart,
    RetryPromptPart,  # ty: ignore[deprecated]
    SpeechPart,
    SystemPromptPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from agentpool.acp_utils import generate_tool_title, infer_tool_kind, to_acp_content_blocks
from agentpool.agents.staged_content import is_injected
from agentpool.utils.pydantic_ai_helpers import safe_args_as_dict


if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from pydantic_ai import ModelMessage, UserContent

    from agentpool.messaging import ChatMessage


def history_to_session_updates(messages: Iterable[ChatMessage[Any]]) -> Iterator[v2.SessionUpdate]:
    """Convert the messages of a conversation to ACP v2 ``SessionUpdate`` objects.

    This is a pure conversion function with no I/O. A user's prompt keeps the ID that its
    ``session/prompt`` was answered with. The agent's text and thoughts of a turn get a new
    ID each.

    Args:
        messages: The conversation's messages

    Yields:
        ACP v2 ``SessionUpdate`` instances ready to send on ``session/resume``
            (with ``whole_first``).
    """
    tool_call_inputs: dict[str, dict[str, Any]] = {}
    ids = _TurnMessageIds()
    for chat_message in messages:
        # Storage keeps a turn as one message: the agent's, with the prompt as its parent
        is_prompt = chat_message.role == "user"
        prompt_id = chat_message.message_id if is_prompt else chat_message.parent_id
        for message in chat_message.messages:
            if _starts_turn(message):  # As a live turn does: its own message ids
                ids = _TurnMessageIds() if prompt_id is None else _TurnMessageIds(user=prompt_id)
                prompt_id = None
            yield from _message_updates(message, tool_call_inputs, ids)


def whole_first(
    notifications: Iterable[v2.UpdateSessionNotification],
) -> Iterator[v2.UpdateSessionNotification]:
    """Replayed updates with each entity set as a whole before chunks append to it.

    A client may have the entity already, from before it reconnected: chunks alone would
    append to that a second time.
    """
    known: set[tuple[str, str, str]] = set()
    for notification in notifications:
        session_id, update = notification.session_id, notification.update
        whole: v2.SessionUpdate | None = None
        match update:
            case v2.UserMessage(message_id=id_, content=content):
                key, is_whole = ("user", id_), isinstance(content, Sequence)
            case v2.AgentMessage(message_id=id_, content=content):
                key, is_whole = ("agent", id_), isinstance(content, Sequence)
            case v2.AgentThought(message_id=id_, content=content):
                key, is_whole = ("thought", id_), isinstance(content, Sequence)
            case v2.ToolCallSessionUpdate(tool_call_id=id_, content=content):
                key, is_whole = ("tool", id_), isinstance(content, Sequence)
            case v2.TerminalUpdate(terminal_id=id_, output=output):
                key, is_whole = ("terminal", id_), isinstance(output, v2.TerminalOutput)
            case v2.UserMessageChunk(message_id=id_, content=block):
                key, is_whole = ("user", id_), False
                whole = v2.UserMessage(message_id=id_, content=[block])
            case v2.AgentMessageChunk(message_id=id_, content=block):
                key, is_whole = ("agent", id_), False
                whole = v2.AgentMessage(message_id=id_, content=[block])
            case v2.AgentThoughtChunk(message_id=id_, content=block):
                key, is_whole = ("thought", id_), False
                whole = v2.AgentThought(message_id=id_, content=[block])
            case v2.ToolCallContentChunk(tool_call_id=id_, content=item):
                key, is_whole = ("tool", id_), False
                whole = v2.ToolCallSessionUpdate(tool_call_id=id_, content=[item])
            case v2.TerminalOutputChunk(terminal_id=id_, data=data):
                key, is_whole = ("terminal", id_), False
                whole = v2.TerminalUpdate(terminal_id=id_, output=v2.TerminalOutput(data=data))
            case _:
                yield notification
                continue
        entity = (session_id, *key)
        if whole is not None and entity not in known:
            known.add(entity)
            yield v2.UpdateSessionNotification(session_id=session_id, update=whole)
            continue
        if is_whole:
            known.add(entity)
        yield notification


@dataclass
class _TurnMessageIds:
    """The message ids of one replayed turn: one for its user, agent and thought text.

    Clients coalesce chunks by message id, so turns sharing one would merge.
    """

    user: str = field(default_factory=lambda: str(uuid4()))
    agent: str = field(default_factory=lambda: str(uuid4()))
    thought: str = field(default_factory=lambda: str(uuid4()))


def _returns_tools(message: ModelMessage) -> bool:
    return any(isinstance(part, ToolReturnPart | NativeToolReturnPart) for part in message.parts)


def _starts_turn(message: ModelMessage) -> bool:
    """Whether ``message`` is a user's prompt (not tool results the turn goes on with)."""
    if not isinstance(message, ModelRequest) or _returns_tools(message):
        return False
    return any(isinstance(part, UserPromptPart) for part in message.parts)


def _message_updates(
    message: ModelMessage,
    tool_call_inputs: dict[str, dict[str, Any]],
    ids: _TurnMessageIds,
) -> Iterator[v2.SessionUpdate]:
    """The v2 session updates of one message's parts."""
    # A user prompt next to tool returns is the tools' content (pydantic-ai's
    # ``ToolReturn.content``), with the messages the user sent mid-turn in it
    returns_tools = _returns_tools(message)
    if not returns_tools and (prompt := _prompt_blocks(message)):
        yield v2.UserMessage(message_id=ids.user, content=prompt)
    for part in message.parts:
        match part:
            case UserPromptPart(content=content) if returns_tools:
                items = [content] if isinstance(content, str) else content
                for text in _steered_messages(items):  # Each was a message of its own
                    content_blocks = [v2.TextContent(text=text)]
                    yield v2.UserMessage(message_id=str(uuid4()), content=content_blocks)

            case UserPromptPart():  # Above
                pass

            case TextPart(content=content):
                yield v2.AgentMessageChunk(
                    message_id=ids.agent, content=v2.TextContent(text=content)
                )

            case ThinkingPart(content=content):
                yield v2.AgentThoughtChunk(
                    message_id=ids.thought, content=v2.TextContent(text=content)
                )

            case (
                ToolCallPart(tool_call_id=tool_call_id, tool_name=tool_name)
                | NativeToolCallPart(tool_call_id=tool_call_id, tool_name=tool_name)
            ):
                tool_input = safe_args_as_dict(part)
                tool_call_inputs[tool_call_id] = tool_input
                title = generate_tool_title(tool_name, tool_input)
                yield v2.ToolCallSessionUpdate(
                    tool_call_id=tool_call_id,
                    name=tool_name,
                    status="pending",
                    title=title,
                    kind=infer_tool_kind(tool_name),
                    raw_input=tool_input,
                )

            case FilePart(content=content) if content.is_image:
                encoded = base64.b64encode(content.data).decode()
                yield v2.AgentMessageChunk(
                    message_id=ids.agent,
                    content=v2.ImageContent(data=encoded, mime_type=content.media_type),
                )

            case FilePart(content=content) if content.is_audio:
                encoded = base64.b64encode(content.data).decode()
                yield v2.AgentMessageChunk(
                    message_id=ids.agent,
                    content=v2.AudioContent(data=encoded, mime_type=content.media_type),
                )

            case FilePart():
                pass

            case (
                ToolReturnPart(content=content, tool_name=tool_name, tool_call_id=tool_call_id)
                | NativeToolReturnPart(
                    content=content, tool_name=tool_name, tool_call_id=tool_call_id
                )
            ):
                converted = to_acp_content_blocks(content)
                tool_input = tool_call_inputs.get(tool_call_id, {})
                acp_content = [v2.Content(content=block) for block in converted]
                locations = [
                    v2.ToolCallLocation(path=value)
                    for key, value in tool_input.items()
                    if key in {"path", "file_path", "filepath"} and isinstance(value, str)
                ]
                title = generate_tool_title(tool_name, tool_input)
                yield v2.ToolCallSessionUpdate(
                    tool_call_id=tool_call_id,
                    title=title,
                    status="completed",
                    locations=locations or MISSING,
                    content=acp_content or MISSING,
                    raw_output=[v2.to_wire(b) for b in converted],
                )
                tool_call_inputs.pop(tool_call_id, None)

            case (
                SystemPromptPart()
                | RetryFeedbackPart()
                | CompactionPart()
                | SpeechPart()
                | ToolAvailabilityDeltaPart()
                | CapabilityLoadDeltaPart()
                | ModelSettingsDeltaPart()
                | InstructionDeltaPart()
                | InstructionBaselinePart()
                | CapabilityPart()
                | RetryPromptPart()  # ty: ignore[deprecated]
            ):
                pass
            case _ as unreachable:
                assert_never(unreachable)


def _prompt_blocks(message: ModelMessage) -> list[v2.ContentBlock]:
    """What the user wrote, without the context agentpool added (rules, staged content)."""
    items: list[UserContent] = []
    for part in message.parts:
        if isinstance(part, UserPromptPart):
            items += [part.content] if isinstance(part.content, str) else part.content
    return to_acp_content_blocks([item for item in items if not is_injected(item)])


_STEERED = re.compile(r"<injected-context>\n(.*?)\n</injected-context>", re.DOTALL)
"""A message the user sent during a turn, as tool content (``PromptInjectionManager``)."""


def _steered_messages(items: Sequence[UserContent]) -> Iterator[str]:
    """The user's mid-turn messages in tool-return content (the rest is the tools')."""
    for item in items:
        match item:
            case str(text) | TextContent(content=text):
                yield from _STEERED.findall(text)
            case _:
                pass
