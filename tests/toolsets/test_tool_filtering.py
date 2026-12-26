"""Tests for tool filtering in toolset configurations."""

from agentpool_config.toolsets import (
    AggregatingToolsetConfig,
    CodeToolsetConfig,
    NotificationsToolsetConfig,
    SkillsToolsetConfig,
    SubagentToolsetConfig,
)


async def test_subagent_tool_filtering():
    """Test filtering tools in subagent toolset."""
    config = SubagentToolsetConfig(tools={"task": True, "list_available_nodes": False})
    provider = config.get_provider()
    tools = await provider.get_tools()
    tool_names = {t.name for t in tools}

    assert "task" in tool_names
    assert "list_available_nodes" not in tool_names


async def test_skills_tool_filtering():
    """Test filtering tools in skills toolset."""
    config = SkillsToolsetConfig(tools={"load_skill": False})
    provider = config.get_provider()
    tools = await provider.get_tools()
    tool_names = {t.name for t in tools}

    assert "load_skill" not in tool_names
    assert "list_skills" in tool_names


async def test_code_toolset_filtering():
    """Test filtering tools in code toolset."""
    config = CodeToolsetConfig(tools={"format_code": True, "run_diagnostics": False})
    provider = config.get_provider()
    tools = await provider.get_tools()
    tool_names = {t.name for t in tools}

    assert "format_code" in tool_names
    assert "run_diagnostics" not in tool_names


async def test_filtering_provider_delegates_attributes():
    """Test that FilteringResourceProvider delegates attributes correctly."""
    config = SubagentToolsetConfig(tools={"task": True})
    provider = config.get_provider()

    # Should delegate name attribute
    assert provider.name == "subagent_tools"
    # Should have log attribute from ResourceProvider
    assert hasattr(provider, "log")


async def test_namespaces_distinguish_tools_after_filtering() -> None:
    """Filters use local names even when the same toolset is configured twice."""
    config = AggregatingToolsetConfig(
        toolsets=[
            CodeToolsetConfig(namespace="local", tools={"run_diagnostics": False}),
            CodeToolsetConfig(namespace="remote"),
        ],
    )
    provider = config.get_provider()
    tools = await provider.get_tools()
    assert sorted(t.name for t in tools) == [
        "local_format_code",
        "remote_format_code",
        "remote_run_diagnostics",
    ]
    tool = await provider.get_tool("remote_format_code")
    assert tool.name == "remote_format_code"


async def test_namespace_preserves_cached_tool_schema() -> None:
    """Repeated discovery must not prefix a cached name twice."""
    provider = NotificationsToolsetConfig(namespace="alerts").get_provider()
    for _ in range(2):
        (tool,) = await provider.get_tools()
        assert tool.name == "alerts_send_notification"
        assert tool.schema["function"]["name"] == tool.name


async def test_namespace_keeps_disabled_tools_disabled() -> None:
    from agentpool.tools.manager import ToolManager

    manager = ToolManager()
    manager.add_provider(NotificationsToolsetConfig(namespace="alerts").get_provider())
    await manager.disable_tool("alerts_send_notification")
    assert not await manager.get_tools("enabled")
    await manager.enable_tool("alerts_send_notification")
    assert await manager.get_tools("enabled")
