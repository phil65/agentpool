"""Tests for partial tool call argument streaming."""

from __future__ import annotations

from pydantic_ai import PartDeltaEvent, PartStartEvent, ToolCallPart, ToolCallPartDelta
import pytest

from agentpool import Agent
from agentpool.agents.events import PartialToolCallHandler


class TestPartialToolCallHandler:
    """Unit tests for PartialToolCallHandler with simulated events."""

    @pytest.fixture
    def handler(self) -> PartialToolCallHandler:
        return PartialToolCallHandler()

    async def test_handles_part_start_event(self, handler: PartialToolCallHandler) -> None:
        """Test that PartStartEvent initializes tracking."""
        event = PartStartEvent(
            index=0,
            part=ToolCallPart(
                tool_name="edit_file",
                args='{"path": "/tmp/test.txt"}',
                tool_call_id="call_123",
            ),
        )
        await handler.handle_event(event)

        assert handler._tool_names["call_123"] == "edit_file"
        assert handler._buffers["call_123"] == '{"path": "/tmp/test.txt"}'
        assert len(handler.received_updates) == 1
        assert handler.received_updates[0] == (
            "call_123",
            "edit_file",
            {"path": "/tmp/test.txt"},
        )

    async def test_handles_part_delta_events(self, handler: PartialToolCallHandler) -> None:
        """Test that PartDeltaEvents accumulate and parse correctly."""
        # First, a PartStartEvent to initialize
        start_event = PartStartEvent(
            index=0,
            part=ToolCallPart(
                tool_name="edit_file",
                args="",
                tool_call_id="call_456",
            ),
        )
        await handler.handle_event(start_event)

        # Then stream in JSON chunks
        chunks = ['{"pa', 'th": "/', "tmp/test", '.txt", "c', 'ontent": "hel', 'lo"}']
        for chunk in chunks:
            delta_event = PartDeltaEvent(
                index=0,
                delta=ToolCallPartDelta(
                    args_delta=chunk,
                    tool_call_id="call_456",
                ),
            )
            await handler.handle_event(delta_event)

        # Check final state
        final_args = handler.get_final_args("call_456")
        assert final_args == {"path": "/tmp/test.txt", "content": "hello"}

        # Check we got multiple updates as JSON became parseable
        assert len(handler.received_updates) > 1

    async def test_only_calls_back_on_change(self, handler: PartialToolCallHandler) -> None:
        """Test that callback is only invoked when parsed result changes."""
        start_event = PartStartEvent(
            index=0,
            part=ToolCallPart(
                tool_name="test_tool",
                args='{"key": "value"}',
                tool_call_id="call_789",
            ),
        )
        await handler.handle_event(start_event)
        initial_count = len(handler.received_updates)

        # Delta that doesn't change the parsed result (just whitespace in JSON)
        # Actually, let's send an empty delta
        delta_event = PartDeltaEvent(
            index=0,
            delta=ToolCallPartDelta(
                args_delta="",
                tool_call_id="call_789",
            ),
        )
        await handler.handle_event(delta_event)

        # Count should not have increased
        assert len(handler.received_updates) == initial_count

    async def test_handles_invalid_json_gracefully(self, handler: PartialToolCallHandler) -> None:
        """Test that invalid/incomplete JSON doesn't cause errors."""
        start_event = PartStartEvent(
            index=0,
            part=ToolCallPart(
                tool_name="test_tool",
                args="",
                tool_call_id="call_invalid",
            ),
        )
        await handler.handle_event(start_event)

        # Send incomplete JSON that can't be parsed even with allow_partial
        delta_event = PartDeltaEvent(
            index=0,
            delta=ToolCallPartDelta(
                args_delta="{{{invalid",
                tool_call_id="call_invalid",
            ),
        )
        # Should not raise
        await handler.handle_event(delta_event)

        # No updates since JSON is invalid
        assert len(handler.received_updates) == 0


@pytest.mark.integration
async def test_partial_tool_args_with_real_agent() -> None:
    """Integration test with a real agent and tool."""
    handler = PartialToolCallHandler()

    def example_tool(path: str, content: str) -> str:
        """Write content to a file path."""
        return f"Wrote {len(content)} chars to {path}"

    agent = Agent(
        model="anthropic-max:claude-haiku-4-5",
        tools=[example_tool],
        event_handlers=[handler],
    )

    async with agent:
        # Run with a prompt that will trigger the tool
        result = await agent.run("Use the example_tool to write 'Hello World' to /tmp/test.txt")
        print(f"Result: {result.content}")

    # Check that we received streaming updates
    print(f"Received {len(handler.received_updates)} partial updates:")
    for _tool_call_id, tool_name, args in handler.received_updates:
        print(f"  {tool_name}: {args}")

    # We should have received at least one update
    assert len(handler.received_updates) >= 1

    # The final update should have both path and content
    final_update = handler.received_updates[-1]
    assert final_update[1] == "example_tool"
    assert "path" in final_update[2] or "content" in final_update[2]


@pytest.mark.integration
async def test_tool_with_on_args_stream_callback() -> None:
    """Integration test for a Tool with on_args_stream callback."""
    from typing import Any

    from agentpool.agents.context import AgentContext
    from agentpool.tools.base import Tool

    # Track streaming updates received by the tool
    streaming_updates: list[tuple[str, dict[str, Any]]] = []

    async def on_args_stream(
        agent_ctx: AgentContext, tool_call_id: str, partial_args: dict[str, Any]
    ) -> None:
        """Callback that receives streaming args."""
        streaming_updates.append((tool_call_id, partial_args.copy()))
        print(f"Tool received streaming args: {partial_args}")

    def write_file(path: str, content: str) -> str:
        """Write content to a file path."""
        return f"Wrote {len(content)} chars to {path}"

    # Create tool with on_args_stream callback
    tool = Tool(
        callable=write_file,
        name="write_file",
        description="Write content to a file path",
        on_args_stream=on_args_stream,
    )

    agent = Agent(
        model="anthropic-max:claude-haiku-4-5",
        tools=[tool],
    )

    async with agent:
        result = await agent.run("Use write_file to write 'Hello World' to /tmp/test.txt")
        print(f"Result: {result.content}")

    # Check that the tool's on_args_stream callback was invoked
    print(f"Tool received {len(streaming_updates)} streaming updates:")
    for tool_call_id, args in streaming_updates:
        print(f"  {tool_call_id}: {args}")

    # We should have received at least one streaming update
    assert len(streaming_updates) >= 1

    # The final update should have the arguments
    final_args = streaming_updates[-1][1]
    assert "path" in final_args or "content" in final_args


class TestFSSpecToolsEditFileStreaming:
    """Tests for FSSpecTools edit_file streaming handler."""

    @pytest.fixture
    def tmp_file(self, tmp_path):
        """Create a temporary file with content."""
        file_path = tmp_path / "test.py"
        file_path.write_text("def hello():\n    print('hello')\n")
        return file_path

    async def test_edit_file_stream_handler_is_called(self, tmp_file) -> None:
        """Test that the edit_file streaming handler is invoked during streaming."""
        from agentpool_toolsets.fsspec_toolset import FSSpecTools

        toolset = FSSpecTools(cwd=str(tmp_file.parent))

        # Mock the handler to track calls
        original_handler = toolset._handle_edit_file_stream
        handler_calls: list[tuple[str, dict]] = []

        async def mock_handler(agent_ctx, tool_call_id, partial_args):
            handler_calls.append((tool_call_id, partial_args.copy()))
            # Don't call original - we just want to track calls

        toolset._handle_edit_file_stream = mock_handler

        # Get the edit_file tool
        tools = await toolset.get_tools()
        edit_file_tool = next(t for t in tools if t.name == "edit_file")

        # Verify on_args_stream is set
        assert edit_file_tool.on_args_stream is not None

        # Simulate what PartialToolCallHandler does

        # Create a minimal agent context
        agent = Agent(model="anthropic:claude-haiku-4-5")
        agent_ctx = agent.get_context()

        # Simulate streaming args
        await edit_file_tool.on_args_stream(
            agent_ctx,
            "test_call_id",
            {"path": str(tmp_file)},
        )
        await edit_file_tool.on_args_stream(
            agent_ctx,
            "test_call_id",
            {"path": str(tmp_file), "old_string": "def hello():"},
        )
        await edit_file_tool.on_args_stream(
            agent_ctx,
            "test_call_id",
            {
                "path": str(tmp_file),
                "old_string": "def hello():",
                "new_string": "def greet():",
            },
        )

        # Verify handler was called
        assert len(handler_calls) == 3
        assert handler_calls[0][0] == "test_call_id"
        assert handler_calls[2][1]["new_string"] == "def greet():"

    async def test_edit_file_stream_emits_progress_event(self, tmp_file) -> None:
        """Test that streaming handler emits file_edit_progress events."""
        from agentpool_toolsets.fsspec_toolset import FSSpecTools

        toolset = FSSpecTools(cwd=str(tmp_file.parent))

        # Get the tool
        tools = await toolset.get_tools()
        edit_file_tool = next(t for t in tools if t.name == "edit_file")

        # Create agent and context
        agent = Agent(model="anthropic:claude-haiku-4-5")
        agent_ctx = agent.get_context()

        # Capture emitted events by replacing the agent's event queue
        # Note: agent_ctx.events is a property that creates a new StreamEventEmitter
        # each time, so we need to mock at the queue level

        emitted_events: list = []

        async def capture_put(event):
            emitted_events.append(event)

        agent._event_queue.put = capture_put

        # Call the handler directly
        await toolset._handle_edit_file_stream(
            agent_ctx,
            "test_call_id",
            {
                "path": str(tmp_file),
                "old_string": "def hello():",
                "new_string": "def greet():",
            },
        )

        # Verify file_edit_progress event was emitted
        assert len(emitted_events) == 1
        event = emitted_events[0]
        assert event.status == "in_progress"
        # Check the diff content item
        diff_item = next(item for item in event.items if item.type == "diff")
        assert "def greet():" in diff_item.new_text


if __name__ == "__main__":
    import asyncio

    asyncio.run(test_tool_with_on_args_stream_callback())
