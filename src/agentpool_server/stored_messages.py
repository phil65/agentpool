"""Stored conversations as the servers show them: prompts as text, answers as events.

An answer becomes the events of the run that gave it, so a server converts it like a live
run, and a conversation looks the same live and restored.
"""

from typing import TYPE_CHECKING, Any

from pydantic_ai.messages import (
    BaseToolCallPart,
    BaseToolReturnPart,
    ModelRequest,
    ModelResponse,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from agentpool.agents.events import (
    StreamCompleteEvent,
    ToolCallCompleteEvent,
    ToolCallStartEvent,
)
from agentpool.utils.pydantic_ai_helpers import safe_args_as_dict


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.messaging import ChatMessage


def user_text(message: ChatMessage[Any]) -> str:
    """Extract the user-visible text of a stored user message."""
    match message.content:
        case str() as text:
            return text
        case list() | tuple() as items:
            return "\n".join(item for item in items if isinstance(item, str))
        case _:
            return str(message.content)


def prompt_text(message: ChatMessage[Any]) -> str | None:
    """User prompt text of the first model request of an assistant message, if any."""
    for model_message in message.messages:
        if isinstance(model_message, ModelRequest):
            texts = [
                part.content if isinstance(part.content, str) else user_prompt_text(part.content)
                for part in model_message.parts
                if isinstance(part, UserPromptPart)
            ]
            return "\n".join(texts) if texts else None
    return None


def user_prompt_text(content: Sequence[Any]) -> str:
    """Text items of a multi-part user prompt."""
    return "\n".join(item for item in content if isinstance(item, str))


def _return_error(part: ToolReturnPart | BaseToolReturnPart) -> str | None:
    if isinstance(part, ToolReturnPart) and part.outcome != "success":
        return f"{part.outcome}: {part.model_response_str()}"
    return None


def answer_events(
    message: ChatMessage[Any], *, agent_name: str
) -> Iterator[RichAgentStreamEvent[Any]]:
    """The events of the run that ended with a stored answer."""
    tool_calls: dict[str, BaseToolCallPart] = {}
    for model_message in message.messages:
        match model_message:
            case ModelResponse(parts=parts):
                for index, part in enumerate(parts):
                    match part:
                        case TextPart() | ThinkingPart():
                            yield PartStartEvent(index=index, part=part)
                            yield PartEndEvent(index=index, part=part)
                        case ToolCallPart():
                            tool_calls[part.tool_call_id] = part
                            yield PartStartEvent(index=index, part=part)
                            yield PartEndEvent(index=index, part=part)
                            yield ToolCallStartEvent(
                                tool_call_id=part.tool_call_id,
                                tool_name=part.tool_name,
                                title=part.tool_name,
                                raw_input=safe_args_as_dict(part),
                            )
                        case _:
                            pass
            case ModelRequest(parts=parts):
                for request_part in parts:
                    if not isinstance(request_part, ToolReturnPart | BaseToolReturnPart):
                        continue
                    call = tool_calls.get(request_part.tool_call_id)
                    yield ToolCallCompleteEvent(
                        tool_name=request_part.tool_name,
                        tool_call_id=request_part.tool_call_id,
                        tool_input=safe_args_as_dict(call) if call else {},
                        tool_result=request_part.content,
                        agent_name=agent_name,
                        message_id=message.message_id,
                        error=_return_error(request_part),
                    )
    yield StreamCompleteEvent(message=message)
