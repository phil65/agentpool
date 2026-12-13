"""Tests for AG-UI remote agent."""

import pytest

from agentpool.agents.agui_agent import AGUIAgent
from agentpool.agents.agui_agent.agui_converters import to_agui_tool
from agentpool.agents.tool_call_accumulator import ToolCallAccumulator
from agentpool.talk.stats import MessageStats
from agentpool.tools import FunctionTool


async def test_agui_agent_initialization():
    """Test AGUIAgent initialization."""
    agent = AGUIAgent(endpoint="http://localhost:8000/run", name="test-agent")
    assert agent.endpoint == "http://localhost:8000/run"
    assert agent.name == "test-agent"
    # session_id is None until first run (lazy initialization)
    assert agent.session_id is None
    assert agent._client is None
    assert agent._sdk_session_id is None


async def test_agui_agent_context_manager():
    """Test AGUIAgent context manager."""
    async with AGUIAgent(endpoint="http://localhost:8000/run", name="test-agent") as agent:
        assert agent._client is not None
        # _thread_id is None until first run (lazy initialization of session_id)
        assert agent._sdk_session_id is None

    # After exit, should be cleaned up
    assert agent._client is None
    assert agent._sdk_session_id is None


async def test_agui_agent_get_stats():
    """Test getting agent statistics."""
    async with AGUIAgent(endpoint="http://localhost:8000/run", name="test-agent") as agent:
        stats = await agent.get_stats()
        assert isinstance(stats, MessageStats)
        assert stats.message_count == 0
        assert isinstance(stats.messages, list)


async def test_agui_agent_register_tool():
    """Test registering tools dynamically."""

    def my_tool(text: str) -> str:
        """Uppercase a string."""
        return text.upper()

    async with AGUIAgent(endpoint="http://localhost:8000/run", name="test-agent") as agent:
        # Register tool dynamically
        tool = agent.tools.register_tool(my_tool)
        assert tool.name == "my_tool"

        # Verify it's in the tool manager
        tools = await agent.tools.get_tools()
        assert len(tools) == 1
        assert tools[0].name == "my_tool"


def test_tool_call_accumulator():
    """Test ToolCallAccumulator for streaming tool arguments."""
    accumulator = ToolCallAccumulator()
    # Start a tool call
    accumulator.start("call1", "my_tool")
    # Add argument deltas
    accumulator.add_args("call1", '{"arg1":')
    accumulator.add_args("call1", ' "value1"')
    accumulator.add_args("call1", ', "arg2": 42}')
    # Complete and parse
    result = accumulator.complete("call1")
    assert result is not None
    tool_name, args = result
    assert tool_name == "my_tool"
    assert args == {"arg1": "value1", "arg2": 42}
    # Tool call should be removed after completion
    assert accumulator.get_pending("call1") is None


def test_tool_call_accumulator_invalid_json():
    """Test ToolCallAccumulator with invalid JSON."""
    accumulator = ToolCallAccumulator()
    accumulator.start("call1", "test_tool")
    accumulator.add_args("call1", "invalid json {")
    result = accumulator.complete("call1")
    assert result is not None
    tool_name, args = result
    assert tool_name == "test_tool"
    # Should wrap in raw key when parsing fails
    assert "_raw" in args


def test_tool_call_accumulator_multiple_calls():
    """Test ToolCallAccumulator with multiple concurrent tool calls."""
    accumulator = ToolCallAccumulator()
    # Start multiple tool calls
    accumulator.start("call1", "tool1")
    accumulator.start("call2", "tool2")
    # Add args to both
    accumulator.add_args("call1", '{"x": 1}')
    accumulator.add_args("call2", '{"y": 2}')
    # Check pending
    pending1 = accumulator.get_pending("call1")
    assert pending1 is not None
    assert pending1[0] == "tool1"

    pending2 = accumulator.get_pending("call2")
    assert pending2 is not None
    assert pending2[0] == "tool2"

    # Complete both
    result1 = accumulator.complete("call1")
    result2 = accumulator.complete("call2")

    assert result1 is not None
    assert result1[0] == "tool1"
    assert result1[1] == {"x": 1}

    assert result2 is not None
    assert result2[0] == "tool2"
    assert result2[1] == {"y": 2}


def test_to_agui_tool():
    """Test converting native Tool to AG-UI Tool format."""

    def example_tool(name: str, count: int = 1) -> str:
        """Process a name with count."""
        return name * count

    tool = FunctionTool.from_callable(example_tool)
    agui_tool = to_agui_tool(tool)

    assert agui_tool.name == "example_tool"
    assert "Process a name" in agui_tool.description
    assert agui_tool.parameters is not None
    assert "type" in agui_tool.parameters
    assert "properties" in agui_tool.parameters
    # Should have parameters for name and count
    assert "name" in agui_tool.parameters["properties"]
    assert "count" in agui_tool.parameters["properties"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
