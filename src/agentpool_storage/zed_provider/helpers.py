"""Helper functions for Zed storage provider.

Stateless conversion and utility functions for working with Zed format.
"""

import base64
from compression import zstd
from typing import TYPE_CHECKING, Literal

from pydantic_ai import (
    BinaryContent,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from agentpool.log import get_logger
from agentpool.messaging import ChatMessage
from agentpool.mime_utils import detect_image_media_type
from agentpool.utils.time_utils import parse_iso_timestamp
from agentpool_storage.zed_provider.models import (
    ZedAgentMessage,
    ZedCompaction,
    ZedFlatMessage,
    ZedFlatToolResult,
    ZedImage,
    ZedImageContent,
    ZedMentionContent,
    ZedNestedMessage,
    ZedRedactedThinkingBlock,
    ZedTextBlock,
    ZedTextContent,
    ZedThinkingBlock,
    ZedToolResultContent,
    ZedToolUseBlock,
    ZedUserMessage,
)


if TYPE_CHECKING:
    from datetime import datetime

    from pydantic_ai import ModelMessage

    from agentpool_storage.zed_provider.models import (
        ZedAgentContent,
        ZedThread,
        ZedToolResult,
        ZedUserContent,
    )


logger = get_logger(__name__)

COMPACTION_PREAMBLE = "The previous conversation was compacted. Use this summary as context:\n\n"
"""What Zed sends before a compaction's summary (``CompactionInfo::to_request``)."""


def decompress(data: bytes, data_type: Literal["zstd", "plain"]) -> bytes:
    """Decompress thread data (zstd from the standard library, Python 3.14+).

    Args:
        data: Compressed thread data
        data_type: Type of compression ("zstd" or plain)

    Returns:
        Decompressed bytes
    """
    if data_type == "zstd":
        return zstd.decompress(data)
    return data


def parse_user_content(
    items: list[ZedUserContent],
) -> tuple[str, list[str | BinaryContent]]:
    """Parse user message content blocks.

    Args:
        items: List of content blocks from Zed user message

    Returns:
        Tuple of (display_text, pydantic_ai_content_list)
    """
    display_parts: list[str] = []
    pydantic_content: list[str | BinaryContent] = []

    for item in items:
        match item:
            case ZedTextContent(Text=text):
                display_parts.append(text)
                pydantic_content.append(text)
            case ZedImageContent(Image=ZedImage(source=source)):
                binary_data = base64.b64decode(source)
                media_type = detect_image_media_type(binary_data)
                pydantic_content.append(BinaryContent(data=binary_data, media_type=media_type))
                display_parts.append("[image]")
            case ZedMentionContent(Mention=mention):
                formatted = mention.formatted()
                display_parts.append(formatted)
                pydantic_content.append(formatted)

    display_text = "\n".join(display_parts)
    return display_text, pydantic_content


def parse_agent_content(
    content_list: list[ZedAgentContent],
) -> tuple[str, list[TextPart | ThinkingPart | ToolCallPart]]:
    """Parse agent message content blocks.

    Args:
        content_list: List of content blocks from Zed agent message

    Returns:
        Tuple of (display_text, pydantic_ai_parts)
    """
    display_parts: list[str] = []
    pydantic_parts: list[TextPart | ThinkingPart | ToolCallPart] = []

    for item in content_list:
        match item:
            case ZedTextBlock(Text=text):
                display_parts.append(text)
                pydantic_parts.append(TextPart(content=text))
            case ZedThinkingBlock(Thinking=thinking):
                display_parts.append(f"<thinking>\n{thinking.text}\n</thinking>")
                pydantic_parts.append(
                    ThinkingPart(content=thinking.text, signature=thinking.signature)
                )
            case ZedRedactedThinkingBlock(RedactedThinking=_data):
                display_parts.append("<redacted_thinking/>")
            case ZedToolUseBlock(ToolUse=tool_use):
                display_parts.append(f"[Tool: {tool_use.name}]")
                part = ToolCallPart(
                    tool_name=tool_use.name,
                    args=tool_use.input,
                    tool_call_id=tool_use.id,
                )
                pydantic_parts.append(part)

    display_text = "\n".join(display_parts)
    return display_text, pydantic_parts


def parse_tool_results(tool_results: dict[str, ZedToolResult]) -> list[ToolReturnPart]:
    """Parse tool results into ToolReturnParts.

    Args:
        tool_results: Dictionary of tool results from Zed agent message

    Returns:
        List of ToolReturnPart objects
    """
    parts: list[ToolReturnPart] = []

    for tool_id, result in tool_results.items():
        # The content is what the model saw; the raw output only when it has no text
        match result.output:
            case _ if result.text:
                output_str = result.text
            case str(text):
                output_str = text
            case ZedToolResultContent(Text=str(text)):
                output_str = text
            case _:
                output_str = ""
        images = [
            BinaryContent(data=data, media_type=detect_image_media_type(data))
            for item in result.content
            if item.Image is not None
            for data in [base64.b64decode(item.Image.source)]
        ]
        content: str | list[str | BinaryContent] = (
            ([output_str, *images] if output_str else list(images)) if images else output_str
        )
        parts.append(
            ToolReturnPart(tool_name=result.tool_name, content=content, tool_call_id=tool_id)
        )

    return parts


def _convert_flat_message(
    msg: ZedFlatMessage,
    thread_id: str,
    model_name: str | None,
    updated_at: datetime,
    tool_names: dict[str, str],
) -> ChatMessage[str] | None:
    """Convert a v0.1.0 flat message to ChatMessage (None: nothing to show or send).

    ``tool_names`` (call id -> name) gets this message's calls: a result can be in it or
    in a later message.
    """
    msg_id = f"{thread_id}_{msg.id}"
    # Extract text from segments
    text_parts = [seg.text for seg in msg.text_segments]
    display_text = "\n".join(text_parts)
    tool_names |= {use.id: use.name for use in msg.tool_uses}
    returns = [
        ToolReturnPart(
            tool_name=tool_names.get(result.tool_use_id, "unknown"),
            content=_flat_result_text(result),
            tool_call_id=result.tool_use_id,
            outcome="failed" if result.is_error else "success",
        )
        for result in msg.tool_results
    ]

    if msg.role == "user":
        display_text = display_text or msg.context  # As Zed upgrades such a thread
        if not display_text and not returns:
            return None
        prompts = [UserPromptPart(content=display_text)] if display_text else []
        return ChatMessage[str](
            content=display_text,
            session_id=thread_id,
            role="user",
            message_id=msg_id,
            timestamp=updated_at,
            messages=[ModelRequest(parts=[*returns, *prompts])],
        )
    # assistant
    pydantic_parts: list[TextPart | ToolCallPart] = (
        [TextPart(content=display_text)] if display_text else []
    )
    pydantic_parts += [
        ToolCallPart(tool_name=use.name, args=use.input, tool_call_id=use.id)
        for use in msg.tool_uses
    ]
    display_text = "\n".join([*text_parts, *(f"[Tool: {use.name}]" for use in msg.tool_uses)])
    model_response = ModelResponse(parts=pydantic_parts, model_name=model_name)
    return ChatMessage[str](
        content=display_text,
        session_id=thread_id,
        role="assistant",
        message_id=msg_id,
        name="zed",
        model_name=model_name,
        timestamp=updated_at,
        messages=[model_response, *([ModelRequest(parts=returns)] if returns else [])],
    )


def _flat_result_text(result: ZedFlatToolResult) -> str:
    match result.content:
        case str(text) | {"Text": str(text)} | {"text": str(text)}:
            return text
    match result.output:
        case str(text) | ZedToolResultContent(Text=str(text)):
            return text
        case _:
            return ""


def _convert_nested_message(
    msg: ZedNestedMessage,
    thread_id: str,
    idx: int,
    model_name: str | None,
    updated_at: datetime,
) -> ChatMessage[str] | None:
    """Convert a v0.2.0+ nested message to ChatMessage (None: nothing to show or send)."""
    msg_id = f"{thread_id}_{idx}"
    match msg:
        case ZedNestedMessage(User=ZedUserMessage(content=content, id=user_msg_id)):
            display_text, pydantic_content = parse_user_content(content)
            part = UserPromptPart(content=pydantic_content)
            return ChatMessage[str](
                content=display_text,
                session_id=thread_id,
                role="user",
                message_id=user_msg_id or msg_id,
                timestamp=updated_at,
                messages=[ModelRequest(parts=[part])],
            )

        case ZedNestedMessage(Agent=ZedAgentMessage(content=content, tool_results=tool_results)):
            display_text, pydantic_parts = parse_agent_content(content)
            model_response = ModelResponse(parts=pydantic_parts, model_name=model_name)
            pydantic_messages: list[ModelMessage] = [model_response]
            if tool_return_parts := parse_tool_results(tool_results):
                pydantic_messages.append(ModelRequest(parts=tool_return_parts))
            return ChatMessage[str](
                content=display_text,
                session_id=thread_id,
                role="assistant",
                message_id=msg_id,
                name="zed",
                model_name=model_name,
                timestamp=updated_at,
                messages=pydantic_messages,
            )

        case ZedNestedMessage(Compaction=ZedCompaction(Summary=str(summary))):
            text = f"{COMPACTION_PREAMBLE}{summary}"
            return ChatMessage[str](
                content=text,
                session_id=thread_id,
                role="user",
                message_id=msg_id,
                timestamp=updated_at,
                messages=[ModelRequest(parts=[UserPromptPart(content=text)])],
            )

        case ZedNestedMessage(Compaction=ZedCompaction()):
            return None  # Provider-native: the provider's own items, nothing to send

        case _:  # A kind of message this version doesn't know (its fields were ignored)
            logger.warning(
                "Skipping a Zed message of an unknown kind", thread_id=thread_id, idx=idx
            )
            return None


def thread_to_chat_messages(thread: ZedThread, thread_id: str) -> list[ChatMessage[str]]:
    """Convert a Zed thread to ChatMessages.

    Handles both v0.1.0 flat format and v0.2.0+ nested format.

    Args:
        thread: Zed thread object
        thread_id: Thread identifier

    Returns:
        List of ChatMessage objects
    """
    messages: list[ChatMessage[str]] = []
    updated_at = parse_iso_timestamp(thread.updated_at)
    model_name = f"{thread.model.provider}:{thread.model.model}" if thread.model else None

    tool_names: dict[str, str] = {}
    for idx, msg in enumerate(thread.messages):
        match msg:
            case "Resume":
                continue  # Skip control messages
            case ZedFlatMessage():
                flat = _convert_flat_message(msg, thread_id, model_name, updated_at, tool_names)
                if flat is not None:
                    messages.append(flat)
            case ZedNestedMessage():
                if chat_msg := _convert_nested_message(msg, thread_id, idx, model_name, updated_at):
                    messages.append(chat_msg)

    return messages
