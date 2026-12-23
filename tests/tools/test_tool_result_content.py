"""What the model gets from a tool that returns an agentpool ToolResult."""

from typing import Any

from pydantic_ai import BinaryContent, ModelRequest, ToolReturnPart, UserPromptPart
from pydantic_ai.models.test import TestModel
import pytest

from agentpool import Agent
from agentpool.tools.base import ToolResult


IMAGE = BinaryContent(data=b"\x89PNG", media_type="image/png")


@pytest.mark.parametrize(
    ("result", "value", "extra"),
    [
        pytest.param(ToolResult("the file's text"), "the file's text", [], id="text"),
        pytest.param(ToolResult(["Resized", IMAGE]), ["Resized", IMAGE], [], id="text-and-image"),
        pytest.param(
            ToolResult("2 rows", structured_content={"rows": 2}),
            {"rows": 2},
            ["2 rows"],
            id="structured",
        ),
    ],
)
async def test_model_gets_the_content_once(
    result: ToolResult, value: Any, extra: list[Any]
) -> None:
    async def show() -> ToolResult:
        return result

    async with Agent(name="test", model=TestModel(), tools=[show]) as agent:
        await agent.run("Go")
        messages = [m for msg in agent.conversation.get_history() for m in msg.messages]

    requests = [m for m in messages if isinstance(m, ModelRequest)]
    parts = [part for request in requests[1:] for part in request.parts]
    assert [p.content for p in parts if isinstance(p, ToolReturnPart)] == [value]
    assert [p.content for p in parts if isinstance(p, UserPromptPart)] == extra
