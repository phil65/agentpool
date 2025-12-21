"""Tests for A2A (Agent-to-Agent) protocol agent."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from pydantic import BaseModel
import pytest

from agentpool.agents.a2a_agent import A2AAgent, A2AInputRequiredError
from agentpool.agents.a2a_agent.a2a_converters import (
    convert_a2a_event,
    convert_a2a_message,
    convert_artifact_to_content_items,
    convert_parts_to_content_items,
    extract_structured_content,
    extract_text_content,
)
from agentpool.agents.events import (
    RunErrorEvent,
    StreamCompleteEvent,
    TextContentItem,
    ToolCallProgressEvent,
)
from agentpool.messaging import ChatMessage


# Test models for structured output - renamed to avoid pytest collection warning
class OutputModel(BaseModel):
    """Test output model."""

    message: str
    count: int


# ============================================================================
# Converter Tests
# ============================================================================


class TestExtractTextContent:
    """Tests for extract_text_content function."""

    def test_single_text_part(self):
        """Test extracting text from a single TextPart."""
        from a2a.types import Part, TextPart

        parts = [Part(TextPart(text="Hello world"))]
        result = extract_text_content(parts)
        assert result == "Hello world"

    def test_multiple_text_parts(self):
        """Test extracting text from multiple TextParts."""
        from a2a.types import Part, TextPart

        parts = [
            Part(TextPart(text="Hello")),
            Part(TextPart(text="World")),
        ]
        result = extract_text_content(parts)
        assert result == "Hello\nWorld"

    def test_mixed_parts(self):
        """Test that non-text parts are ignored."""
        from a2a.types import DataPart, Part, TextPart

        parts = [
            Part(TextPart(text="Text content")),
            Part(DataPart(data={"key": "value"})),
        ]
        result = extract_text_content(parts)
        assert result == "Text content"

    def test_empty_parts(self):
        """Test with empty parts list."""
        result = extract_text_content([])
        assert result == ""


class TestExtractStructuredContent:
    """Tests for extract_structured_content function."""

    def test_data_part(self):
        """Test extracting structured content from DataPart."""
        from a2a.types import DataPart, Part

        parts = [Part(DataPart(data={"message": "Hello", "count": 42}))]
        result = extract_structured_content(parts, OutputModel)
        assert isinstance(result, OutputModel)
        assert result.message == "Hello"
        assert result.count == 42

    def test_fallback_to_text_json(self):
        """Test fallback to parsing text as JSON."""
        from a2a.types import Part, TextPart

        parts = [Part(TextPart(text='{"message": "From text", "count": 10}'))]
        result = extract_structured_content(parts, OutputModel)
        assert isinstance(result, OutputModel)
        assert result.message == "From text"
        assert result.count == 10

    def test_invalid_data_raises(self):
        """Test that invalid data raises validation error."""
        from a2a.types import DataPart, Part

        parts = [Part(DataPart(data={"wrong_field": "value"}))]
        with pytest.raises(Exception):  # Pydantic validation error
            extract_structured_content(parts, OutputModel)


class TestConvertPartsToContentItems:
    """Tests for convert_parts_to_content_items function."""

    def test_text_part(self):
        """Test converting TextPart to TextContentItem."""
        from a2a.types import Part, TextPart

        parts = [Part(TextPart(text="Hello"))]
        items = convert_parts_to_content_items(parts)
        assert len(items) == 1
        assert isinstance(items[0], TextContentItem)
        assert items[0].text == "Hello"

    def test_data_part(self):
        """Test converting DataPart to JSON text."""
        from a2a.types import DataPart, Part

        parts = [Part(DataPart(data={"key": "value"}))]
        items = convert_parts_to_content_items(parts)
        assert len(items) == 1
        assert isinstance(items[0], TextContentItem)
        assert '"key"' in items[0].text
        assert '"value"' in items[0].text


class TestConvertArtifactToContentItems:
    """Tests for convert_artifact_to_content_items function."""

    def test_named_artifact(self):
        """Test converting named artifact with description."""
        from a2a.types import Artifact, Part, TextPart

        artifact = Artifact(
            artifact_id="art1",
            name="Report",
            description="A test report",
            parts=[Part(TextPart(text="Report content"))],
        )
        items = convert_artifact_to_content_items(artifact)
        # Should have header + content
        assert len(items) >= 2
        assert any("Report" in item.text for item in items if isinstance(item, TextContentItem))

    def test_unnamed_artifact(self):
        """Test converting artifact without name."""
        from a2a.types import Artifact, Part, TextPart

        artifact = Artifact(
            artifact_id="art1",
            parts=[Part(TextPart(text="Content"))],
        )
        items = convert_artifact_to_content_items(artifact)
        assert len(items) == 1


class TestConvertA2AMessage:
    """Tests for convert_a2a_message function."""

    def test_string_output(self):
        """Test converting message to string ChatMessage."""
        from a2a.types import Message, Part, Role, TextPart

        message = Message(
            message_id="msg1",
            role=Role.agent,
            parts=[Part(TextPart(text="Hello from agent"))],
        )
        result = convert_a2a_message(message, str, "ctx1")
        assert isinstance(result, ChatMessage)
        assert result.content == "Hello from agent"
        assert result.role == "assistant"
        assert result.conversation_id == "ctx1"

    def test_structured_output(self):
        """Test converting message to structured ChatMessage."""
        from a2a.types import DataPart, Message, Part, Role

        message = Message(
            message_id="msg1",
            role=Role.agent,
            parts=[Part(DataPart(data={"message": "Structured", "count": 5}))],
        )
        result = convert_a2a_message(message, OutputModel, "ctx1")
        assert isinstance(result, ChatMessage)
        assert isinstance(result.content, OutputModel)
        assert result.content.message == "Structured"
        assert result.content.count == 5


class TestConvertTaskStatusToEvent:
    """Tests for task status event conversion."""

    def test_working_state(self):
        """Test converting working state to progress event."""
        from a2a.types import TaskState, TaskStatus, TaskStatusUpdateEvent

        update = TaskStatusUpdateEvent(
            task_id="task1",
            context_id="ctx1",
            status=TaskStatus(state=TaskState.working),
            final=False,
        )
        result = convert_a2a_event(update, "agent", "run1", "ctx1")
        assert isinstance(result, ToolCallProgressEvent)
        assert result.status == "in_progress"

    def test_failed_state(self):
        """Test converting failed state to error event."""
        from a2a.types import TaskState, TaskStatus, TaskStatusUpdateEvent

        update = TaskStatusUpdateEvent(
            task_id="task1",
            context_id="ctx1",
            status=TaskStatus(state=TaskState.failed),
            final=True,
        )
        result = convert_a2a_event(update, "agent", "run1", "ctx1")
        assert isinstance(result, RunErrorEvent)

    def test_completed_state_returns_none(self):
        """Test that completed state returns None (handled via Message)."""
        from a2a.types import TaskState, TaskStatus, TaskStatusUpdateEvent

        update = TaskStatusUpdateEvent(
            task_id="task1",
            context_id="ctx1",
            status=TaskStatus(state=TaskState.completed),
            final=True,
        )
        result = convert_a2a_event(update, "agent", "run1", "ctx1")
        assert result is None

    def test_input_required_returns_none(self):
        """Test that input_required returns None (handled specially)."""
        from a2a.types import TaskState, TaskStatus, TaskStatusUpdateEvent

        update = TaskStatusUpdateEvent(
            task_id="task1",
            context_id="ctx1",
            status=TaskStatus(state=TaskState.input_required),
            final=False,
        )
        result = convert_a2a_event(update, "agent", "run1", "ctx1")
        assert result is None


class TestConvertArtifactUpdateToEvent:
    """Tests for artifact update event conversion."""

    def test_artifact_update(self):
        """Test converting artifact update to progress event."""
        from a2a.types import Artifact, Part, TaskArtifactUpdateEvent, TextPart

        update = TaskArtifactUpdateEvent(
            task_id="task1",
            context_id="ctx1",
            artifact=Artifact(
                artifact_id="art1",
                name="Result",
                parts=[Part(TextPart(text="Artifact content"))],
            ),
            append=False,
        )
        result = convert_a2a_event(update, "agent", "run1", "ctx1")
        assert isinstance(result, ToolCallProgressEvent)
        assert "Result" in (result.title or "")
        assert result.replace_content is True  # Not appending


class TestConvertA2AEventMessage:
    """Tests for Message event conversion."""

    def test_message_to_stream_complete(self):
        """Test converting Message to StreamCompleteEvent."""
        from a2a.types import Message, Part, Role, TextPart

        message = Message(
            message_id="msg1",
            role=Role.agent,
            parts=[Part(TextPart(text="Final response"))],
        )
        result = convert_a2a_event(message, "agent", "run1", "ctx1", str)
        assert isinstance(result, StreamCompleteEvent)
        assert result.message.content == "Final response"


# ============================================================================
# A2AAgent Tests - Using mocked internals
# ============================================================================


@pytest.fixture
def mock_a2a_agent():
    """Create a mock A2AAgent for testing without network calls."""
    with patch.object(A2AAgent, "__abstractmethods__", set()):
        agent = A2AAgent.__new__(A2AAgent)
        # Initialize required attributes manually
        agent._url = "https://example.com/agent"
        agent._timeout = 300.0
        agent._client = None
        agent._agent_card = None
        agent._name_override = None
        agent._description_override = None
        agent._httpx_client = None
        agent._owns_httpx_client = True
        agent._context_id = str(uuid4())
        agent._name = "a2a-agent"
        agent._description = None
        agent._output_type = str
        agent._input_provider = None
        # Add mock logger
        agent.log = MagicMock()
        return agent


class TestA2AAgentContextId:
    """Tests for context_id management."""

    def test_context_id_is_set(self, mock_a2a_agent):
        """Test that context_id is set."""
        assert mock_a2a_agent._context_id is not None
        assert len(mock_a2a_agent._context_id) > 0

    def test_reset_context(self, mock_a2a_agent):
        """Test resetting conversation context."""
        old_context = mock_a2a_agent._context_id
        mock_a2a_agent.reset_context()
        assert mock_a2a_agent._context_id != old_context


class TestA2AAgentProperties:
    """Tests for A2AAgent properties."""

    def test_model_name_without_card(self, mock_a2a_agent):
        """Test model_name returns 'a2a' without AgentCard."""
        assert mock_a2a_agent.model_name == "a2a"

    def test_model_name_with_card(self, mock_a2a_agent):
        """Test model_name includes card name when available."""
        mock_card = MagicMock()
        mock_card.name = "test-agent"
        mock_a2a_agent._agent_card = mock_card
        assert mock_a2a_agent.model_name == "a2a:test-agent"

    def test_name_from_override(self, mock_a2a_agent):
        """Test name uses override when provided."""
        mock_a2a_agent._name_override = "my-agent"
        assert mock_a2a_agent.name == "my-agent"

    def test_name_from_card(self, mock_a2a_agent):
        """Test name uses card when no override."""
        mock_card = MagicMock()
        mock_card.name = "card-agent"
        mock_a2a_agent._agent_card = mock_card
        mock_a2a_agent._name_override = None
        assert mock_a2a_agent.name == "card-agent"


class TestA2AAgentBuildMessage:
    """Tests for message building."""

    def test_build_message_from_string(self, mock_a2a_agent):
        """Test building A2A message from string prompt."""
        message = mock_a2a_agent._build_a2a_message(("Hello world",))

        from a2a.types import Role

        assert message.role == Role.user
        assert len(message.parts) == 1
        assert message.context_id == mock_a2a_agent._context_id

    def test_build_message_from_chat_message(self, mock_a2a_agent):
        """Test building A2A message from ChatMessage."""
        chat_msg = ChatMessage(content="Hello", role="user")
        message = mock_a2a_agent._build_a2a_message((chat_msg,))

        assert len(message.parts) == 1

    def test_build_message_multiple_prompts(self, mock_a2a_agent):
        """Test building A2A message from multiple prompts."""
        message = mock_a2a_agent._build_a2a_message(("Hello", "World"))

        assert len(message.parts) == 2


class TestA2AAgentInputRequired:
    """Tests for input_required handling."""

    @pytest.mark.asyncio
    async def test_input_required_without_provider_raises(self, mock_a2a_agent):
        """Test that input_required without InputProvider raises error."""
        from a2a.types import Task, TaskState, TaskStatus

        mock_task = Task(
            id=str(uuid4()),
            context_id=str(uuid4()),
            status=TaskStatus(state=TaskState.input_required),
        )

        with pytest.raises(A2AInputRequiredError):
            await mock_a2a_agent._handle_input_required(mock_task)

    @pytest.mark.asyncio
    async def test_input_required_with_provider_returns_input(self, mock_a2a_agent):
        """Test that input_required with InputProvider returns input."""
        from a2a.types import Task, TaskState, TaskStatus

        mock_task = Task(
            id=str(uuid4()),
            context_id=str(uuid4()),
            status=TaskStatus(state=TaskState.input_required),
        )

        # Set up mock input provider
        mock_provider = AsyncMock()
        mock_provider.get_input = AsyncMock(return_value="User response")
        mock_a2a_agent._input_provider = mock_provider

        result = await mock_a2a_agent._handle_input_required(mock_task)
        assert result == "User response"
        mock_provider.get_input.assert_called_once()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
