"""ACP v2 history replay converter for ``session/resume`` with ``replayFrom``."""

import base64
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
    from collections.abc import Iterator, Sequence

    from pydantic_ai import ModelMessage, UserContent


def model_messages_to_session_updates(
    messages: Sequence[ModelMessage],
) -> Iterator[v2.SessionUpdate]:
    """Convert pydantic-ai ModelMessages to ACP v2 SessionUpdate objects.

    This is a pure conversion function with no I/O. It yields one or more
    v2 ``SessionUpdate`` instances for each message part, assigning each turn
    its own message IDs per chunk kind.

    Args:
        messages: Sequence of pydantic-ai model messages to convert.

    Yields:
        ACP v2 ``SessionUpdate`` instances ready to send on ``session/resume``.
    """
    tool_call_inputs: dict[str, dict[str, Any]] = {}
    ids = _TurnMessageIds()
    for message in messages:
        if _starts_turn(message):  # As a live turn does: its own message ids
            ids = _TurnMessageIds()
        yield from _message_updates(message, tool_call_inputs, ids)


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
    for part in message.parts:
        match part:
            case UserPromptPart(content=content) if returns_tools:
                items = [content] if isinstance(content, str) else content
                for text in _steered_messages(items):
                    yield v2.UserMessageChunk(
                        message_id=ids.user, content=v2.TextContent(text=text)
                    )

            case UserPromptPart(content=str(content)) if is_injected(content):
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

            case UserPromptPart(content=str(content)):
                yield v2.UserMessageChunk(message_id=ids.user, content=v2.TextContent(text=content))

            case UserPromptPart(content=content):
                # Without the context agentpool added (rules, staged content)
                user_items = [c for c in content if not is_injected(c)]
                for block in to_acp_content_blocks(user_items):
                    yield v2.UserMessageChunk(message_id=ids.user, content=block)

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
