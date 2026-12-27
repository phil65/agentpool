"""Messages that ``tracestore`` read from another tool's history, as agentpool's."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, assert_never, get_args

from pydantic_ai import (
    AudioUrl,
    BinaryContent,
    DocumentUrl,
    FinishReason,
    ImageUrl,
    ModelRequest,
    ModelResponse,
    RequestUsage,
    RunUsage,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    VideoUrl,
)
import tracestore

from agentpool.messaging import ChatMessage
from agentpool.utils.time_utils import get_now


if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    from pydantic_ai import ModelMessage

    type Content = str | BinaryContent | ImageUrl | AudioUrl | VideoUrl | DocumentUrl


_URLS: dict[str, type[ImageUrl | AudioUrl | VideoUrl | DocumentUrl]] = {
    "image": ImageUrl,
    "audio": AudioUrl,
    "video": VideoUrl,
    "document": DocumentUrl,
}


_FINISH_REASONS: dict[str, FinishReason] = {r: r for r in get_args(FinishReason)}
"""What tools call as pydantic-ai does; other names are only in the provider details."""


def aware(value: datetime) -> datetime:
    """A time with a time zone, as tracestore needs it: local time if it has none."""
    return value.astimezone() if value.tzinfo is None else value


def to_chat_message(
    message: tracestore.Message, session_id: str, *, name: str, model: str | None
) -> ChatMessage[str]:
    """Convert a message.

    Args:
        message: The message
        session_id: The session it is in
        name: The name of the agent, for its answers
        model: The model's name, as agentpool has it
    """
    timestamp = message.timestamp or get_now()
    answered = message.role == "assistant"
    messages = _answer(message, model, timestamp) if answered else _prompt(message, timestamp)
    return ChatMessage[str](
        content=message.text,
        session_id=session_id,
        role=message.role,
        message_id=message.id,
        name=name if answered else None,
        model_name=model if answered else None,
        usage=run_usage(message.usage),
        timestamp=timestamp,
        parent_id=message.parent_id,
        messages=messages,
        finish_reason=_FINISH_REASONS.get(message.stop_reason or ""),
        provider_details={"finish_reason": message.stop_reason} if message.stop_reason else {},
    )


def total_input(usage: tracestore.Usage) -> int:
    """The input tokens as pydantic-ai counts them: with the cache's reads and writes."""
    return usage.input + usage.cache_read + usage.cache_write


def run_usage(usage: tracestore.Usage) -> RunUsage:
    return RunUsage(
        input_tokens=total_input(usage),
        output_tokens=usage.output,
        cache_read_tokens=usage.cache_read,
        cache_write_tokens=usage.cache_write,
    )


def _prompt(message: tracestore.Message, timestamp: datetime) -> list[ModelMessage]:
    parts: list[UserPromptPart | ToolReturnPart] = []
    for part in message.parts:
        match part:
            case tracestore.Text(text):
                parts.append(UserPromptPart(content=text, timestamp=timestamp))
            case tracestore.Content(items):
                parts.append(UserPromptPart(content=_contents(items), timestamp=timestamp))
            case tracestore.ToolResult():
                parts.append(_tool_return(part, timestamp))
            case tracestore.Thinking() | tracestore.ToolCall():
                pass  # Not in prompts
            case _ as unreachable:
                assert_never(unreachable)
    return [ModelRequest(parts=parts, timestamp=timestamp)] if parts else []


def _answer(
    message: tracestore.Message, model: str | None, timestamp: datetime
) -> list[ModelMessage]:
    """The answer as responses, each followed by the results of its tool calls, if any.

    Some tools store all of a turn as one message: what was used is on its last response.
    """
    rounds: list[_Round] = []
    for part in message.parts:
        if isinstance(part, tracestore.Content):
            continue  # Not in answers
        if not rounds or (rounds[-1].returns and not isinstance(part, tracestore.ToolResult)):
            rounds.append(_Round())
        said, returns = rounds[-1].said, rounds[-1].returns
        match part:
            case tracestore.Text(text):
                said.append(TextPart(content=text))
            case tracestore.Thinking(text, signature):
                said.append(ThinkingPart(content=text, signature=signature))
            case tracestore.ToolCall(call_id, tool_name, args):
                said.append(ToolCallPart(tool_name=tool_name, args=args, tool_call_id=call_id))
            case tracestore.ToolResult():
                returns.append(_tool_return(part, timestamp))
            case _ as unreachable:
                assert_never(unreachable)
    messages: list[ModelMessage] = []
    last: ModelResponse | None = None
    for said, returns in ((r.said, r.returns) for r in rounds):
        if said:
            last = ModelResponse(parts=said, model_name=model, timestamp=timestamp)
            messages.append(last)
        if returns:
            messages.append(ModelRequest(parts=returns, timestamp=timestamp))
    if last:
        last.usage = RequestUsage(
            input_tokens=total_input(message.usage),
            output_tokens=message.usage.output,
            cache_read_tokens=message.usage.cache_read,
            cache_write_tokens=message.usage.cache_write,
        )
    return messages


@dataclass
class _Round:
    """What a model said and the results of the tools it called."""

    said: list[TextPart | ThinkingPart | ToolCallPart] = field(default_factory=list)
    returns: list[ToolReturnPart] = field(default_factory=list)


def _tool_return(result: tracestore.ToolResult, timestamp: datetime) -> ToolReturnPart:
    """A tool's result: its text, and its files if it has any."""
    items = _contents(result.content)
    texts = [item for item in items if isinstance(item, str)]
    only_text = len(texts) == len(items)
    return ToolReturnPart(
        tool_name=result.name,
        content="\n".join(texts) if only_text else [item for item in items if item != ""],
        tool_call_id=result.call_id,
        timestamp=timestamp,
        outcome="failed" if result.is_error else "success",
    )


def _contents(items: Sequence[tracestore.ContentItem]) -> list[Content]:
    return [_content(item) for item in items]


def _content(item: tracestore.ContentItem) -> Content:
    match item:
        case str():
            return item
        case tracestore.Binary(media_type, data):
            return BinaryContent(data, media_type=media_type)
        case tracestore.Url(kind, url, media_type):
            return _URLS[kind](url=url, media_type=media_type)
        case tracestore.FileRef(
            file_id, name
        ):  # Only its ID is stored: the model's provider has the file
            return f"[File {name or file_id!r}, uploaded to the model's provider]"
        case _ as unreachable:
            assert_never(unreachable)
