"""Tools that work on the text the agent streams."""

from typing import TYPE_CHECKING

from pydantic_ai.models.function import FunctionModel
import pytest

from agentpool import Agent, AgentContext
from agentpool_toolsets.streaming_tools import StreamChunk, streaming_tool


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from pydantic_ai import ModelMessage
    from pydantic_ai.models.function import AgentInfo


@pytest.mark.parametrize("sent", [["#!/bin/sh\n", "echo hi\n", "exit 0\n"], ["all at once"]])
async def test_the_tool_gets_all_of_the_text(sent: list[str]) -> None:
    """Its first piece comes with the start of the part."""

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        for text in sent:
            yield text

    chunks: list[StreamChunk] = []

    @streaming_tool()
    async def write(ctx: AgentContext, stream: AsyncIterator[StreamChunk]) -> str:
        chunks.extend([chunk async for chunk in stream])
        return "done"

    async with Agent(name="a", model=FunctionModel(stream_function=model)) as agent:
        assert await write(agent.get_context(), "a script") == "done"
    assert [chunk.text for chunk in chunks] == [*sent, ""]
    assert chunks[-1] == StreamChunk(text="", accumulated="".join(sent), is_complete=True)
