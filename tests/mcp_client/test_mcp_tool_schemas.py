"""MCP tools reach the model with their own input schema, and their arguments reach the server.

Parameter names that aren't Python identifiers (``from``, ``max-results``, ``class``) must
work: the tool is neither dropped nor renamed.
"""

import asyncio
import json
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

import fastmcp
from pydantic_ai import ModelMessage, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from agentpool import Agent, AgentPool
from agentpool.mcp_server.tool_bridge import ToolManagerBridge
from agentpool_config.mcp_server import StdioMCPServerConfig
from tests.mcp_server.raw_schema_server import SEARCH_SCHEMA


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from pydantic_ai import ToolDefinition


SERVER = Path(__file__).parent.parent / "mcp_server" / "raw_schema_server.py"
CONFIG = StdioMCPServerConfig(name="raw", command=sys.executable, args=[str(SERVER)])


def _calling(tool: str, args: dict[str, Any], seen: dict[str, Any]) -> FunctionModel:
    """A model that calls ``tool`` once, recording the tool defs it saw and the result."""

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        returns = [
            part
            for msg in messages
            for part in msg.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == tool
        ]
        if not returns:
            seen["tools"] = {t.name: t for t in info.function_tools}
            yield {0: DeltaToolCall(name=tool, json_args=json.dumps(args))}
            return
        seen["result"] = returns[0].model_response_str()
        yield "done"

    return FunctionModel(stream_function=model)


async def test_tool_with_non_identifier_params_is_kept() -> None:
    agent = Agent(name="caller", model="test", mcp_servers=[CONFIG])
    async with agent:
        tools = {t.name: t for t in await agent.tools.get_tools()}
    assert {"search", "echo"} <= tools.keys()
    assert tools["search"].schema["function"]["parameters"] == SEARCH_SCHEMA


async def test_model_sees_exact_schema_and_server_gets_args_unchanged() -> None:
    seen: dict[str, Any] = {}
    args = {
        "from": "a@b.c",
        "max-results": 3,
        "class": "spam",
        "model_config": "x",
        "filter": {"unread": True},
    }
    model = _calling("search", args, seen)
    agent = Agent(name="caller", model=model, mcp_servers=[CONFIG])
    async with agent:
        result = await agent.run("go")
    assert result.content == "done"
    search: ToolDefinition = seen["tools"]["search"]
    assert search.parameters_json_schema == SEARCH_SCHEMA
    assert search.description == "Search mail."
    assert json.loads(seen["result"]) == args


async def test_null_for_optional_param_is_not_sent() -> None:
    seen: dict[str, Any] = {}
    model = _calling("search", {"from": "a@b.c", "max-results": None}, seen)
    agent = Agent(name="caller", model=model, mcp_servers=[CONFIG])
    async with agent:
        await agent.run("go")
    assert json.loads(seen["result"]) == {"from": "a@b.c"}


async def test_regular_tool_keeps_working() -> None:
    seen: dict[str, Any] = {}
    model = _calling("echo", {"text": "ab", "repeat": 2}, seen)
    agent = Agent(name="caller", model=model, mcp_servers=[CONFIG])
    async with agent:
        await agent.run("go")
    echo: ToolDefinition = seen["tools"]["echo"]
    assert echo.parameters_json_schema["required"] == ["text"]
    assert set(echo.parameters_json_schema["properties"]) == {"text", "repeat"}
    assert seen["result"] == "abab"


async def test_bridge_passes_args_unchanged() -> None:
    """An MCP tool re-exposed through the tool bridge keeps its schema and arguments."""
    args = {"from": "a@b.c", "max-results": 3}
    async with asyncio.timeout(60), AgentPool() as pool:
        agent = Agent(name="caller", model="test", mcp_servers=[CONFIG])
        await pool.add_agent(agent)
        async with (
            ToolManagerBridge(node=agent) as bridge,
            fastmcp.Client(bridge.url, auth=bridge.token) as client,
        ):
            listed = {t.name: t for t in await client.list_tools()}
            assert listed["search"].input_schema == SEARCH_SCHEMA
            tool = await agent.tools.get_tool("search")
            result = await bridge.invoke_tool_with_context(tool, agent.get_context(), dict(args))
    assert json.loads(result.return_value) == args


async def test_codemode_calls_mcp_tools() -> None:
    """Code mode shows an MCP tool with its parameters and calls it.

    A tool whose parameters can't be Python parameters is left out of code mode only.
    """
    agent = Agent(name="caller", model="test", mcp_servers=[CONFIG], tool_mode="codemode")
    async with agent:
        (execute,) = await agent.tools.get_tools()
        assert "async def echo(*, text: str, repeat: int = 1) -> str" in execute.description
        assert "search" not in execute.description
        code = "async def main():\n    return await echo(text='ab', repeat=2)\n"
        result = await agent.tools._codemode_provider.execute(agent.get_context(), code, "t")
    assert result.return_value == "abab"
