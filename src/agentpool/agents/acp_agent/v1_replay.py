"""ACP v1 history replay converter (used by the v1 ACP server core).

Kept separate from the v2 client converters in ``acp_converters.py`` until the
ACP server core moves to v2.
"""

from dataclasses import dataclass, field
import re
from typing import TYPE_CHECKING, Any, assert_never
from uuid import uuid4

from aclientp.schema import (
    AgentMessageChunk,
    AgentThoughtChunk,
    AudioContentBlock,
    BlobResourceContents,
    ContentToolCallContent,
    EmbeddedResourceContentBlock,
    ImageContentBlock,
    ResourceContentBlock,
    TextContentBlock,
    TextResourceContents,
    ToolCallLocation,
    ToolCallProgress,
    ToolCallStart,
    UserMessageChunk,
)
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

    from aclientp.schema import SessionUpdate
    from pydantic_ai import ModelMessage, UserContent


def model_messages_to_session_updates(
    messages: Sequence[ModelMessage],
) -> Iterator[SessionUpdate]:
    """Convert pydantic-ai ModelMessages to ACP v1 SessionUpdate objects.

    This is a pure conversion function with no I/O. It yields one or more
    SessionUpdate instances for each message part.

    Args:
        messages: Sequence of pydantic-ai model messages to convert.

    Yields:
        SessionUpdate instances ready to be sent via a client.
    """
    tool_call_inputs: dict[str, dict[str, Any]] = {}
    ids = _TurnMessageIds()
    for message in messages:
        if _starts_turn(message):  # As a live turn does: its own message ids
            ids = _TurnMessageIds()
        for update in _message_updates(message, tool_call_inputs):
            yield ids.assign(update)


@dataclass
class _TurnMessageIds:
    """The message ids of one replayed turn: one for its user, agent and thought text.

    Clients coalesce chunks by message id, so turns sharing one would merge.
    """

    user: str = field(default_factory=lambda: str(uuid4()))
    agent: str = field(default_factory=lambda: str(uuid4()))
    thought: str = field(default_factory=lambda: str(uuid4()))

    def assign(self, update: SessionUpdate) -> SessionUpdate:
        """``update`` with its turn's message id, if it is a message chunk without one."""
        match update:
            case UserMessageChunk(message_id=None):
                return update.model_copy(update={"message_id": self.user})
            case AgentMessageChunk(message_id=None):
                return update.model_copy(update={"message_id": self.agent})
            case AgentThoughtChunk(message_id=None):
                return update.model_copy(update={"message_id": self.thought})
            case _:
                return update


def _returns_tools(message: ModelMessage) -> bool:
    return any(isinstance(part, ToolReturnPart | NativeToolReturnPart) for part in message.parts)


def _starts_turn(message: ModelMessage) -> bool:
    """Whether ``message`` is a user's prompt (not tool results the turn goes on with)."""
    if not isinstance(message, ModelRequest) or _returns_tools(message):
        return False
    return any(isinstance(part, UserPromptPart) for part in message.parts)


def _message_updates(
    message: ModelMessage, tool_call_inputs: dict[str, dict[str, Any]]
) -> Iterator[SessionUpdate]:
    """The session updates of one message's parts."""
    # A user prompt next to tool returns is the tools' content (pydantic-ai's
    # ``ToolReturn.content``), with the messages the user sent mid-turn in it
    returns_tools = _returns_tools(message)
    for part in message.parts:
        match part:
            case UserPromptPart(content=content) if returns_tools:
                items = [content] if isinstance(content, str) else content
                for text in _steered_messages(items):
                    yield UserMessageChunk.text(text=text)

            case UserPromptPart(content=str(content)) if is_injected(content):
                pass
            case TextPart(content=content):
                yield AgentMessageChunk.text(text=content)

            case ThinkingPart(content=content):
                yield AgentThoughtChunk.text(text=content)

            case (
                ToolCallPart(tool_call_id=tool_call_id, tool_name=tool_name)
                | NativeToolCallPart(tool_call_id=tool_call_id, tool_name=tool_name)
            ):
                tool_input = safe_args_as_dict(part)
                tool_call_inputs[tool_call_id] = tool_input
                title = generate_tool_title(tool_name, tool_input)
                yield ToolCallStart(
                    tool_call_id=tool_call_id,
                    status="pending",
                    title=title,
                    kind=infer_tool_kind(tool_name),
                    raw_input=tool_input,
                )

            case FilePart(content=content) if content.is_image:
                yield AgentMessageChunk.image(
                    data=content.data,
                    mime_type=content.media_type,
                )
            case FilePart(content=content) if content.is_audio:
                yield AgentMessageChunk.audio(
                    data=content.data,
                    mime_type=content.media_type,
                )
            case FilePart():
                pass

            case UserPromptPart(content=str(content)):
                yield UserMessageChunk.text(text=content)

            case UserPromptPart(content=content):
                # Without the context agentpool added (rules, staged content)
                user_items = [c for c in content if not is_injected(c)]
                yield from _user_content_to_updates(user_items)

            case (
                ToolReturnPart(content=content, tool_name=tool_name, tool_call_id=tool_call_id)
                | NativeToolReturnPart(
                    content=content, tool_name=tool_name, tool_call_id=tool_call_id
                )
            ):
                converted = to_acp_content_blocks(content)
                tool_input = tool_call_inputs.get(tool_call_id, {})
                acp_content = [ContentToolCallContent(content=block) for block in converted]
                locations = [
                    ToolCallLocation(path=value)
                    for key, value in tool_input.items()
                    if key in {"path", "file_path", "filepath"} and isinstance(value, str)
                ]
                title = generate_tool_title(tool_name, tool_input)
                yield ToolCallProgress(
                    tool_call_id=tool_call_id,
                    title=title,
                    status="completed",
                    locations=locations or None,
                    content=acp_content or None,
                    raw_output=converted,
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
                | CapabilityPart()  # What a capability tells the model
                # deprecated; only kept in the union for typing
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


def _user_content_to_updates(content: Sequence[UserContent]) -> Iterator[SessionUpdate]:
    """Convert multi-modal user content to ACP v1 session updates."""
    converted_content = to_acp_content_blocks(content)
    for block in converted_content:
        match block:
            case TextContentBlock(text=text):
                yield UserMessageChunk.text(text=text)
            case ImageContentBlock(annotations=annots) as img_block:
                yield UserMessageChunk.image(
                    data=img_block.data,
                    mime_type=img_block.mime_type,
                    uri=img_block.uri,
                    audience=annots.audience if annots else None,
                    last_modified=annots.last_modified if annots else None,
                    priority=annots.priority if annots else None,
                )
            case AudioContentBlock(annotations=annots) as audio_block:
                yield UserMessageChunk.audio(
                    data=audio_block.data,
                    mime_type=audio_block.mime_type,
                    audience=annots.audience if annots else None,
                    last_modified=annots.last_modified if annots else None,
                    priority=annots.priority if annots else None,
                )
            case ResourceContentBlock(annotations=annots) as resource_block:
                yield UserMessageChunk.resource(
                    uri=resource_block.uri,
                    name=resource_block.name,
                    description=resource_block.description,
                    mime_type=resource_block.mime_type,
                    size=resource_block.size,
                    title=resource_block.title,
                    audience=annots.audience if annots else None,
                    last_modified=annots.last_modified if annots else None,
                    priority=annots.priority if annots else None,
                )
            case EmbeddedResourceContentBlock(resource=resource):
                match resource:
                    case TextResourceContents(text=text, uri=uri, mime_type=mime_type):
                        yield UserMessageChunk.embedded_text_resource(
                            text=text, uri=uri or "", mime_type=mime_type
                        )
                    case BlobResourceContents(blob=blob, uri=uri, mime_type=mime_type):
                        yield UserMessageChunk.embedded_blob_resource(
                            data=blob, uri=uri or "", mime_type=mime_type
                        )
                    case _ as unreachable:
                        assert_never(unreachable)
            case _ as unreachable:
                assert_never(unreachable)
