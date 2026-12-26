"""The read tool shows SVG images as the text they are."""

from typing import TYPE_CHECKING

from exxec import LocalExecutionEnvironment

from agentpool import Agent, AgentContext
from agentpool.tool_impls.read import create_read_tool


if TYPE_CHECKING:
    from pathlib import Path


async def test_an_svg_file_is_read_as_text(tmp_path: Path) -> None:
    file = tmp_path / "logo.svg"
    svg = '<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0"/></svg>'
    file.write_text(svg, encoding="utf-8")
    tool = create_read_tool(env=LocalExecutionEnvironment())
    agent = Agent[None](name="a", model="test")
    ctx = AgentContext(node=agent, tool_call_id="call_1", tool_name="read", tool_input={})
    assert await tool.execute_and_unwrap(ctx=ctx, path=str(file)) == svg
