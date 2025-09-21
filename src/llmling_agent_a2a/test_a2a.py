"""Basic tests for A2A integration."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from llmling_agent_a2a.converters import (
    extract_file_content,
    format_agent_detail_tools,
    from_a2a_message,
    to_chat_message_from_framework_message,
)
from llmling_agent_a2a.server import A2AServer
from llmling_agent_a2a.wrappers import A2AAgentWrapper


class MockMessagePart:
    """Mock A2A MessagePart for testing."""

    def __init__(self, kind: str, content: str, name: str = "test_file"):
        self.root = MockMessageRoot(kind, content, name)


class MockMessageRoot:
    """Mock A2A MessageRoot for testing."""

    def __init__(self, kind: str, content: str, name: str = "test_file"):
        self.kind = kind
        if kind == "text":
            self.text = content
        else:
            self.content = content
            self.name = name
            self.content_type = "text/plain"
            self.size = len(content) if content else 0


class MockMessage:
    """Mock A2A Message for testing."""

    def __init__(self, content: str, kind: str = "text", file_name: str = "test_file"):
        self.parts = [MockMessagePart(kind, content, file_name)]


class MockRunContext:
    """Mock A2A RunContext for testing."""

    def __init__(self, context_id: str = "test-context"):
        self.context_id = context_id
        self.session_id = context_id  # Fallback


class MockTool:
    """Mock tool for testing."""

    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description or f"Tool: {name}"

    def __call__(self, **kwargs):
        return f"Tool {self.name} called with {kwargs}"


def test_from_a2a_message():
    """Test converting A2A message to prompt string."""
    # Test text message
    message = MockMessage("Hello world")
    result = from_a2a_message(message)
    assert result == "Hello world"

    # Test file message
    file_message = MockMessage("file content", kind="file", file_name="test.txt")
    result = from_a2a_message(file_message)
    assert "[File: test.txt]" in result


def test_extract_file_content():
    """Test extracting file content from A2A message."""
    # Message with file
    message = MockMessage("file content", kind="file", file_name="document.pdf")
    files = extract_file_content(message)

    assert len(files) == 1
    assert files[0]["name"] == "document.pdf"
    assert files[0]["content"] == "file content"

    # Message with no files
    text_message = MockMessage("just text")
    files = extract_file_content(text_message)
    assert len(files) == 0


def test_format_agent_detail_tools():
    """Test formatting tools for A2A AgentDetail."""
    tools = [
        MockTool("search", "Search the web"),
        MockTool("calculate", "Perform calculations"),
    ]

    formatted = format_agent_detail_tools(tools)

    assert len(formatted) == 2  # noqa: PLR2004
    assert formatted[0]["name"] == "search"
    assert formatted[0]["description"] == "Search the web"
    assert formatted[1]["name"] == "calculate"
    assert formatted[1]["description"] == "Perform calculations"


def test_to_chat_message_from_framework_message():
    """Test converting framework message to ChatMessage."""
    # Test with dict-like message (A2A format)
    framework_msg = {
        "text": "Test content",
        "role": "user",
    }

    result = to_chat_message_from_framework_message(framework_msg, "test_agent")
    assert result.content == "Test content"
    assert result.role == "user"
    assert result.name == "test_agent"

    # Test with legacy content field
    legacy_msg = {
        "content": "Legacy content",
        "role": "assistant",
    }

    result = to_chat_message_from_framework_message(legacy_msg, "test_agent")
    assert result.content == "Legacy content"
    assert result.role == "assistant"


@pytest.mark.asyncio
async def test_a2a_agent_wrapper():
    """Test A2AAgentWrapper functionality."""
    # Create mock agent
    mock_agent = MagicMock()
    mock_agent.name = "test_agent"
    mock_agent.conversation = MagicMock()
    mock_agent.conversation.set_history = MagicMock()

    # Mock run method
    mock_result = MagicMock()
    mock_result.content = "Test response"
    mock_agent.run = AsyncMock(return_value=mock_result)

    # Create wrapper
    wrapper = A2AAgentWrapper(
        mock_agent,
        streaming=False,
        session_management=False,
    )

    # Test execution
    input_message = MockMessage("Test input")
    context = MockRunContext()

    results = [result async for result in wrapper(input_message, context)]

    assert len(results) == 1
    mock_agent.run.assert_called_once()


def test_a2a_server_creation():
    """Test A2AServer creation and basic functionality."""
    test_port = 8000
    server = A2AServer(host="localhost", port=test_port)

    assert server.host == "localhost"
    assert server.port == test_port
    assert len(server.list_agents()) == 0
    assert len(server.list_teams()) == 0


def test_a2a_server_agent_registration():
    """Test agent registration with A2AServer."""
    server = A2AServer()

    # Mock agent
    mock_agent = MagicMock()
    mock_agent.name = "test_agent"
    mock_agent.description = "Test agent"

    # Add agent manually for testing
    server._agents["test_agent"] = mock_agent

    assert server.get_agent("test_agent") == mock_agent
    assert "test_agent" in server.list_agents()


@pytest.mark.asyncio
async def test_agent_wrapper_error_handling():
    """Test error handling in agent wrapper."""
    # Create mock agent that raises an exception
    mock_agent = MagicMock()
    mock_agent.name = "failing_agent"
    mock_agent.conversation = MagicMock()
    mock_agent.run = AsyncMock(side_effect=Exception("Test error"))

    wrapper = A2AAgentWrapper(mock_agent, streaming=False)

    input_message = MockMessage("Test input")
    context = MockRunContext()

    results = [result async for result in wrapper(input_message, context)]

    assert len(results) == 1
    # Should contain error message
    result_text = getattr(results[0], "text", str(results[0]))
    assert "failed" in result_text.lower()


def test_server_context_managers():
    """Test server context manager functionality."""
    server = A2AServer()

    # Test sync context manager
    with server:
        assert server is not None

    # Agents should be cleared after exit
    assert len(server._agents) == 0


@pytest.mark.asyncio
async def test_server_async_context_manager():
    """Test server async context manager."""
    server = A2AServer()

    async with server:
        assert server is not None

    # Should cleanup properly
    assert len(server._agents) == 0


def test_message_conversion_edge_cases():
    """Test edge cases in message conversion."""
    # Empty message
    empty_message = MockMessage("")
    result = from_a2a_message(empty_message)
    assert result == ""

    # Multiple parts (not implemented in mock, but test structure)
    message = MockMessage("Test content")
    result = from_a2a_message(message)
    assert "Test content" in result


def test_chat_message_conversion_types():
    """Test different types of framework message conversion."""
    # String message
    result = to_chat_message_from_framework_message("Simple string", "agent")
    assert result.content == "Simple string"
    assert result.role == "user"  # Default

    # None/empty message
    result = to_chat_message_from_framework_message(None, "agent")
    assert result.content == "None"
    assert result.name == "agent"


@pytest.mark.asyncio
async def test_agent_wrapper_with_extensions():
    """Test A2AAgentWrapper with trajectory and citation extensions."""
    # Create mock agent
    mock_agent = MagicMock()
    mock_agent.name = "test_agent"
    mock_agent.conversation = MagicMock()
    mock_result = MagicMock()
    mock_result.content = "Test response"
    mock_agent.run = AsyncMock(return_value=mock_result)

    # Create mock extensions
    mock_trajectory = MagicMock()
    mock_trajectory.trajectory_metadata = MagicMock(return_value="trajectory_data")
    mock_citation = MagicMock()
    mock_citation.citation_metadata = MagicMock(return_value="citation_data")

    wrapper = A2AAgentWrapper(mock_agent, streaming=False)

    input_message = MockMessage("Test input")
    context = MockRunContext()

    results = [
        result
        async for result in wrapper(
            input_message, context, mock_trajectory, mock_citation
        )
    ]

    assert len(results) >= 1
    mock_agent.run.assert_called_once()


def test_file_message_processing():
    """Test processing messages with file content."""
    # Create message with file
    file_message = MockMessage(
        content="This is file content", kind="file", file_name="document.pdf"
    )

    # Test conversion
    result = from_a2a_message(file_message)
    assert "[File: document.pdf]" in result

    # Test file extraction
    files = extract_file_content(file_message)
    assert len(files) == 1
    assert files[0]["name"] == "document.pdf"
    assert files[0]["content"] == "This is file content"


def test_tool_formatting():
    """Test tool formatting for A2A registration."""
    # Test with various tool types
    tools = [
        MockTool("web_search", "Search the web for information"),
        MockTool("calculator"),  # No description
        "simple_tool",  # String tool
    ]

    formatted = format_agent_detail_tools(tools)

    assert len(formatted) == 3  # noqa: PLR2004
    assert formatted[0]["name"] == "web_search"
    assert formatted[0]["description"] == "Search the web for information"
    assert formatted[1]["name"] == "calculator"
    assert "Tool: calculator" in formatted[1]["description"]
    assert formatted[2]["name"] == "simple_tool"


if __name__ == "__main__":
    pytest.main([__file__])
