"""OpenAI-compatible responses endpoint."""

from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from openai.types.responses import (
    Response,
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseUsage,
)
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails

from agentpool.agents.events import StreamCompleteEvent


if TYPE_CHECKING:
    from openai.types.responses import ResponseOutputItem
    from pydantic_ai import UserContent

    from agentpool import ChatMessage
    from agentpool_server.openai_api_server.conversations import Turn
    from agentpool_server.openai_api_server.responses.models import ResponseRequest


async def final_message(turn: Turn, prompt: list[UserContent]) -> ChatMessage[Any]:
    """Run ``turn`` to its end: its final message."""
    message: ChatMessage[Any] | None = None
    async for event in turn.run_stream(prompt):
        if isinstance(event, StreamCompleteEvent):
            message = event.message
    if message is None:
        msg = "The turn ended without a final message"
        raise RuntimeError(msg)
    return message


async def handle_request(
    request: ResponseRequest,
    turn: Turn,
    prompt: list[UserContent],
    model: str,
) -> Response:
    """Run ``turn`` on ``prompt`` (validated input of ``request``); ``model`` names it."""
    message = await final_message(turn, prompt)
    text = ResponseOutputText(text=str(message.content), annotations=[], type="output_text")
    output_msg_id = f"msg_{uuid4().hex}"
    output_msg = ResponseOutputMessage(
        id=output_msg_id,
        role="assistant",
        content=[text],
        status="completed",
        type="message",
    )

    calls = [
        ResponseFunctionToolCall(
            type="function_call",
            arguments=str(tc.args),
            call_id=tc.tool_call_id,
            name=tc.tool_name,
        )
        for tc in message.get_tool_calls()
    ]
    output: list[ResponseOutputItem] = [*calls, output_msg]

    usage_info = ResponseUsage(
        input_tokens=message.usage.input_tokens,
        input_tokens_details=InputTokensDetails(
            cached_tokens=message.usage.cache_read_tokens,
            cache_write_tokens=message.usage.cache_write_tokens,
        ),
        output_tokens=message.usage.output_tokens,
        output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
        total_tokens=message.usage.total_tokens,
    )

    return Response(
        id=turn.response_id,
        created_at=int(datetime.now().timestamp()),
        model=model,
        object="response",
        output=output,
        parallel_tool_calls=True,
        tool_choice="auto",
        tools=[],
        status="completed",
        instructions=request.instructions,
        max_output_tokens=request.max_output_tokens,
        temperature=request.temperature,
        usage=usage_info,
        metadata=request.metadata,
    )
