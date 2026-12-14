"""Tests for MCP tool loading options of Claude Code agents.

Covers ``always_load`` on MCP server configs, the tool bridge always loading
its tools, the ``enable_tool_search`` passthrough, and the servers' tool filters.
"""

from clawd_code_sdk.models import McpHttpServerConfig, McpSSEServerConfig, McpStdioServerConfig
from pydantic import HttpUrl
import pytest

from agentpool.agents.claude_code_agent import ClaudeCodeAgent
from agentpool.agents.claude_code_agent.converters import (
    convert_mcp_servers_to_sdk_format,
    mcp_tool_filters,
)
from agentpool.models.claude_code_agents import ClaudeCodeAgentConfig
from agentpool.sessions import Session
from agentpool_config.mcp_server import (
    SSEMCPServerConfig,
    StdioMCPServerConfig,
    StreamableHTTPMCPServerConfig,
)


def greet(name: str) -> str:
    """Greet someone by name."""
    return f"Hello, {name}!"


def test_always_load_is_mapped_for_every_transport() -> None:
    servers = [
        StdioMCPServerConfig(name="stdio", command="uvx", args=["srv"], always_load=True),
        SSEMCPServerConfig(name="sse", url=HttpUrl("http://localhost:1/sse"), always_load=True),
        StreamableHTTPMCPServerConfig(name="http", url=HttpUrl("http://localhost:2/mcp")),
    ]
    result = convert_mcp_servers_to_sdk_format(servers)

    stdio = result["stdio"]
    sse = result["sse"]
    http = result["http"]
    assert isinstance(stdio, McpStdioServerConfig)
    assert isinstance(sse, McpSSEServerConfig)
    assert isinstance(http, McpHttpServerConfig)
    assert stdio.alwaysLoad is True
    assert sse.alwaysLoad is True
    # Unset stays None, so the key is omitted from --mcp-config entirely
    assert http.alwaysLoad is None


def test_always_load_defaults_to_false() -> None:
    assert StdioMCPServerConfig(command="uvx").always_load is False


@pytest.mark.parametrize("value", [True, False, "auto", 20, None])
def test_enable_tool_search_reaches_sdk_options(value: bool | int | str | None) -> None:
    config = ClaudeCodeAgentConfig(name="cc", enable_tool_search=value)  # type: ignore[arg-type]
    agent = ClaudeCodeAgent.from_config(config)
    client = agent._get_client()
    assert client.options.enable_tool_search == value


async def test_tool_bridge_tools_are_always_loaded() -> None:
    config = ClaudeCodeAgentConfig(name="cc", tools=[f"{__name__}:greet"])
    agent = ClaudeCodeAgent.from_config(config)
    await agent._setup_toolsets()
    try:
        name = agent._tool_bridge.resolved_server_name
        bridge_cfg = agent._process_mcp_servers()[name]
        assert isinstance(bridge_cfg, McpHttpServerConfig)
        assert bridge_cfg.alwaysLoad is True
        assert bridge_cfg.url == agent._tool_bridge.url  # The default session's route
        session = Session.create("cc")
        with agent.use_session(session):  # Another session's process: its own route
            session_cfg = agent._process_mcp_servers()[name]
        assert isinstance(session_cfg, McpHttpServerConfig)
        assert session_cfg.url == agent._tool_bridge.url_for(session.session_id)
    finally:
        await agent._tool_bridge.stop()


async def test_tool_filters_of_mcp_servers() -> None:
    config = ClaudeCodeAgentConfig(
        name="cc",
        disallowed_tools=["Bash"],
        mcp_servers=[
            StdioMCPServerConfig(name="my files", command="x", disabled_tools=["delete"]),
            StdioMCPServerConfig(name="db", command="y", enabled_tools=["read"], timeout=5),
            StdioMCPServerConfig(name="off", command="z", enabled=False),
        ],
    )
    agent = ClaudeCodeAgent.from_config(config)
    await agent._setup_toolsets()
    options = agent._get_client().options
    assert options.disallowed_tools == ["Bash", "mcp__my_files__delete"]
    assert isinstance(options.mcp_servers, dict)
    assert list(options.mcp_servers) == ["my files", "db"]
    db = options.mcp_servers["db"]
    assert isinstance(db, McpStdioServerConfig)
    assert db.timeout == 5000

    # The CLI has no list of allowed tools per server: the others are denied when called
    assert options.hooks is not None
    [matcher] = options.hooks["PreToolUse"]
    assert matcher.matcher == "mcp__db__.*"
    [hook] = matcher.hooks

    async def decision(tool: str) -> str | None:
        output = await hook({"tool_name": tool}, None, {})  # type: ignore[typeddict-item, arg-type]  # ty:ignore[invalid-argument-type]
        specific = output.get("hookSpecificOutput") or {}
        return specific.get("permissionDecision")

    assert await decision("mcp__db__read") is None
    assert await decision("mcp__db__write") == "deny"


def test_filters_hold_for_their_own_server_only() -> None:
    filters = mcp_tool_filters([
        StdioMCPServerConfig(name="db", command="x", enabled_tools=["read"]),
        StdioMCPServerConfig(name="db__admin", command="y"),
        StdioMCPServerConfig(name="free", command="z"),
        StdioMCPServerConfig(name="free", command="old", enabled=False, enabled_tools=["a"]),
        StdioMCPServerConfig(name="files", command="old", enabled=False, disabled_tools=["b"]),
    ])
    assert filters.denies("mcp__db__write")
    assert not filters.denies("mcp__db__read")
    assert not filters.denies("mcp__db__admin__status")
    assert not filters.denies("mcp__free__b")
    assert filters.disallowed == []


def test_subagent_text_is_forwarded_unless_turned_off() -> None:
    agent = ClaudeCodeAgent(name="cc")
    assert agent._get_client().options.forward_subagent_text
    quiet = ClaudeCodeAgent(name="cc", sdk_options={"forward_subagent_text": False})
    assert not quiet._get_client().options.forward_subagent_text
