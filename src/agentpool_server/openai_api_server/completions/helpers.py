"""Streamed chat completions: the turn's text (and its tool calls, as text) in chunks."""

import time
from typing import TYPE_CHECKING, Any

import anyenv
from openai.types.completion_usage import CompletionUsage
from pydantic_ai import PartDeltaEvent, PartStartEvent, TextPart, TextPartDelta

from agentpool.agents.events import (
    CompactionEvent,
    StreamCompleteEvent,
    ToolCallCompleteEvent,
    ToolCallStartEvent,
)
from agentpool.log import get_logger
from agentpool_server.openai_api_server.answer import answer_text
from agentpool_server.openai_api_server.errors import error_body


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from pydantic_ai import RunUsage, UserContent

    from agentpool_server.served_turns.conversations import Turn

logger = get_logger(__name__)

MAX_TOOL_RESULT = 500
"""Characters of a tool result shown in the stream."""


def _format_tool_call(tool_name: str, args: dict[str, Any]) -> str:
    """Format a tool call as readable text."""
    args_str = ", ".join(f"{k}={v!r}" for k, v in args.items()) if args else ""
    return f"\n🔧 **{tool_name}**({args_str})\n"


def _format_tool_result(tool_name: str, content: Any, is_error: bool = False) -> str:
    """Format a tool result as readable text."""
    result_str = str(content)
    if len(result_str) > MAX_TOOL_RESULT:
        result_str = result_str[:MAX_TOOL_RESULT] + "..."
    icon = "❌" if is_error else "✅"
    return f"{icon} {tool_name}: {result_str}\n\n"


def completion_usage(usage: RunUsage) -> CompletionUsage:
    """A turn's usage as Chat Completions reports it."""
    return CompletionUsage(
        prompt_tokens=usage.input_tokens,
        completion_tokens=usage.output_tokens,
        total_tokens=usage.input_tokens + usage.output_tokens,
    )


async def stream_response(
    turn: Turn,
    prompt: list[UserContent],
    model: str,
    *,
    include_usage: bool = False,
) -> AsyncGenerator[str]:
    """The chunks of ``turn``, as server-sent events; ``model`` names it.

    A failing turn ends the stream with an error object (OpenAI's SDKs raise it), not
    with a finished answer.

    Args:
        turn: The turn to run
        prompt: Its prompt
        model: What the chunks name as their model
        include_usage: End with a usage chunk (``stream_options.include_usage``)
    """
    response_id = f"chatcmpl-{turn.reply_id}"
    created = int(time.time())

    def _chunk(delta: dict[str, Any], finish_reason: str | None = None) -> str:
        choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
        return _data({"choices": [choice]})

    def _data(fields: dict[str, Any]) -> str:
        chunk = {
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            **fields,
        }
        return f"data: {anyenv.dump_json(chunk)}\n\n"

    usage: RunUsage | None = None
    try:
        yield _chunk({"role": "assistant"})
        announced: set[str] = set()
        streamed_text = False
        async for event in turn.run_stream(prompt):
            match event:
                case PartStartEvent(part=TextPart(content=delta)) if delta:
                    streamed_text = True
                    yield _chunk({"content": delta})
                case PartDeltaEvent(delta=TextPartDelta(content_delta=delta)) if delta:
                    streamed_text = True
                    yield _chunk({"content": delta})
                # Canonical tool lifecycle (all agent types); repeated starts only update
                case ToolCallStartEvent(tool_call_id=tc_id, tool_name=name, raw_input=args) if (
                    tc_id not in announced
                ):
                    announced.add(tc_id)
                    yield _chunk({"content": _format_tool_call(name, args)})
                case ToolCallCompleteEvent(tool_name=name, error=str() as error_msg):
                    text = _format_tool_result(name, error_msg, is_error=True)
                    yield _chunk({"content": text})
                case ToolCallCompleteEvent(tool_name=name, tool_result=out):
                    yield _chunk({"content": _format_tool_result(name, out)})
                case CompactionEvent(phase="starting"):
                    yield _chunk({"content": event.format()})
                case StreamCompleteEvent(message=message):
                    usage = message.usage
                    # A structured answer never arrives as text events: it is sent here, as JSON
                    if not isinstance(message.content, str) and not streamed_text:
                        yield _chunk({"content": answer_text(message.content)})
    except Exception as e:
        logger.exception("Error during streaming response")
        body = error_body(str(e), "model_error")
        yield f"data: {anyenv.dump_json(body)}\n\n"
        return
    yield _chunk({}, finish_reason="stop")
    if include_usage and usage is not None:
        yield _data({"choices": [], "usage": completion_usage(usage).model_dump(exclude_none=True)})
    yield "data: [DONE]\n\n"
