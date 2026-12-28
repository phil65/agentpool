"""Tool filters for agents that connect to MCP servers themselves, and servers given as JSON."""

import asyncio
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any, Literal

from fastmcp import Client, FastMCP
from fastmcp.client.transports import StdioTransport
from fastmcp.exceptions import ToolError
from fastmcp.server.dependencies import get_http_headers
from fastmcp.utilities.tests import run_server_async
from pydantic import MISSING, HttpUrl
import pytest

from agentpool.agents.acp_agent.acp_converters import mcp_config_to_acp
from agentpool_config.mcp_filter import create_filter
from agentpool_config.mcp_server import (
    MCPServerConfig,
    SSEMCPServerConfig,
    StdioMCPServerConfig,
    StreamableHTTPMCPServerConfig,
    parse_mcp_servers_json,
)


if TYPE_CHECKING:
    from aclientp.schema.v2 import McpServerStdio


SERVER = Path(__file__).parent.parent / "mcp_server" / "filtered_server.py"
TIMEOUT = 60


@pytest.fixture(autouse=True)
def _patient_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give a server time to start on a busy machine.

    A client that gives up on discovery sends ``initialize``, which the server then refuses.
    """
    monkeypatch.setattr("mcp.client.session.DISCOVER_TIMEOUT_SECONDS", TIMEOUT)


def _start(server: McpServerStdio, cwd: Path) -> Client[StdioTransport]:
    """Start a server as an ACP agent does."""
    assert server.args is not MISSING
    assert server.env is not MISSING
    env = {variable.name: variable.value for variable in server.env}
    transport = StdioTransport(server.command, list(server.args), env=env, cwd=str(cwd))
    return Client(transport, init_timeout=TIMEOUT)


@pytest.mark.parametrize(
    "tools", [{"enabled_tools": ["get", "started_with"]}, {"disabled_tools": ["get_all"]}]
)
async def test_an_acp_agent_gets_the_allowed_tools_only(
    tools: dict[str, list[str]], tmp_path: Path
) -> None:
    config = StdioMCPServerConfig(
        name="s",
        command=sys.executable,
        args=[str(SERVER), "--root", "/my docs"],
        env={"API_KEY": "a;b=c"},
        **tools,  # ty: ignore[invalid-argument-type]
    )
    server = mcp_config_to_acp(config)
    assert server.args is not MISSING
    assert not any("a;b=c" in arg for arg in server.args)  # Others can see the arguments
    # An agent starts it in its project, whose files must not be taken for modules
    (tmp_path / "fastmcp.py").write_text("raise RuntimeError")
    async with asyncio.timeout(TIMEOUT), _start(server, tmp_path) as client:
        assert {tool.name for tool in await client.list_tools()} == {"get", "started_with"}
        result = await client.call_tool("started_with")
        assert result.structured_content == {"args": ["--root", "/my docs"], "key": "a;b=c"}
        with pytest.raises(ToolError, match="Unknown tool"):
            await client.call_tool("get_all")
        # One connection: the server keeps its state between the calls
        assert [(await client.call_tool("get")).data for _ in range(2)] == [1, 2]


@pytest.mark.parametrize("kind", ["http", "sse"])
async def test_the_filter_sends_the_headers(
    kind: Literal["http", "sse"], monkeypatch: pytest.MonkeyPatch
) -> None:
    server = FastMCP("remote")

    @server.tool
    def authorization() -> str | None:
        return get_http_headers(include_all=True).get("authorization")

    @server.tool
    def other() -> None:
        pass

    monkeypatch.setenv("MY_TOKEN", "a$b")
    config_type = SSEMCPServerConfig if kind == "sse" else StreamableHTTPMCPServerConfig
    async with asyncio.timeout(TIMEOUT), run_server_async(server, transport=kind) as url:
        config = config_type(
            url=HttpUrl(url),
            headers={"Authorization": "Bearer ${MY_TOKEN}"},
            enabled_tools=["authorization"],
        )
        wrapped = config.wrap_with_mcp_filter()
        assert not any("a$b" in arg for arg in wrapped.args)
        async with Client(create_filter(config)) as client:
            assert [tool.name for tool in await client.list_tools()] == ["authorization"]
            assert (await client.call_tool("authorization")).data == "Bearer a$b"


def test_headers_and_types_of_servers_given_as_json() -> None:
    headers = {"Authorization": "Bearer x"}
    url = "https://example.com/mcp"

    def parsed(**config: Any) -> MCPServerConfig:
        [server] = parse_mcp_servers_json({"mcpServers": {"s": config}})
        assert server.name == "s"
        return server

    assert parsed(url=url, headers=headers) == StreamableHTTPMCPServerConfig(
        name="s", url=HttpUrl(url), headers=headers
    )
    assert parsed(type="http", url=url).type == "streamable-http"
    assert parsed(type="streamable-http", url=url).type == "streamable-http"
    assert parsed(transport="sse", url=url).type == "sse"
    server = parsed(type="sse", url=url, headers=headers)
    assert server == SSEMCPServerConfig(name="s", url=HttpUrl(url), headers=headers)
    assert parsed(type="stdio", command="srv", args=["x"]).type == "stdio"
    with pytest.raises(ValueError, match="Unsupported transport"):
        parsed(type="carrier-pigeon", url=url)
