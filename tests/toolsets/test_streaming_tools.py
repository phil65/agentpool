"""Tests for streaming tools."""

from typing import TYPE_CHECKING

from pydantic_ai.models.function import FunctionModel

from agentpool import Agent
from agentpool_toolsets.streaming_tools import streaming_tool


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from pydantic_ai import ModelMessage
    from pydantic_ai.models.function import AgentInfo

    from agentpool.agents.context import AgentContext
    from agentpool_toolsets.streaming_tools import StreamChunk


async def test_streaming_tool_receives_first_text_piece() -> None:
    """The first piece of the model's text reaches the tool's stream."""

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        for piece in ("#!/bin/sh\n", "echo hi\n", "exit 0\n"):
            yield piece

    @streaming_tool()
    async def write(ctx: AgentContext, stream: AsyncIterator[StreamChunk]) -> str:
        return "".join([chunk.text async for chunk in stream])

    async with Agent(name="a", model=FunctionModel(stream_function=model)) as agent:
        content = await write(agent.get_context(), "a script")

    assert content == "#!/bin/sh\necho hi\nexit 0\n"
