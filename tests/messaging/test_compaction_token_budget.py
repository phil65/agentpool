"""TokenBudget with messages over the budget."""

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from agentpool.messaging.compaction import TokenBudget


async def test_token_budget_keeps_the_last_message_and_counts_tool_call_args() -> None:
    call = ToolCallPart(tool_name="write", args={"content": "word " * 1000}, tool_call_id="1")
    messages: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="write a file")]),
        ModelResponse(parts=[call]),
        ModelRequest(parts=[ToolReturnPart(tool_name="write", content="ok", tool_call_id="1")]),
        ModelResponse(parts=[TextPart(content="word " * 100)]),
    ]

    assert await TokenBudget(max_tokens=10).apply(messages) == messages[-1:]
    assert messages[1] not in await TokenBudget(max_tokens=500).apply(messages)
