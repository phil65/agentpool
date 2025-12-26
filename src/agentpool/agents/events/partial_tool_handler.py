"""Handler for streaming partial tool call arguments.

This module provides infrastructure for tracking and parsing tool call arguments
as they stream in from the LLM, enabling real-time UI updates and previews.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic_ai import PartDeltaEvent, PartStartEvent, ToolCallPart, ToolCallPartDelta
import pydantic_core


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from agentpool.agents.context import AgentContext
    from agentpool.tools.base import Tool


@dataclass(eq=False)
class PartialToolCallHandler:
    """Accumulates streaming tool call arguments and invokes callbacks with partial parsed args.

    This handler processes pydantic-ai stream events and attempts to parse
    partial JSON arguments as they stream in. It can dispatch to:
    1. A general `on_args_update` callback for all tool calls
    2. Individual tool's `on_args_stream` callbacks via tool lookup

    Example with tool lookup:
        ```python
        tools = {"edit_file": edit_file_tool}  # Tool has on_args_stream set
        handler = PartialToolCallHandler(
            tool_lookup=lambda name: tools.get(name),
            get_agent_context=lambda: agent.get_context(),
        )

        # In agent.run_stream, add handler to event handlers
        # Tool's on_args_stream will be called as args stream in
        ```

    Example with general callback:
        ```python
        handler = PartialToolCallHandler()

        async def on_update(tool_call_id: str, tool_name: str, args: dict) -> None:
            print(f"Tool {tool_name} args updated: {args}")

        handler.on_args_update = on_update
        ```
    """

    tool_lookup: Callable[[str], Tool[Any] | None] | None = None
    """Optional function to look up a Tool by name.

    If provided and the tool has `on_args_stream` set, that callback will be invoked.
    """

    get_agent_context: Callable[[], AgentContext[Any]] | None = None
    """Optional function to get the current AgentContext.

    Required for tool callbacks that need AgentContext for file access, event emission, etc.
    """

    on_args_update: Callable[[str, str, dict[str, Any]], Awaitable[None]] | None = None
    """Optional general callback invoked when parsed arguments change.

    Signature: async def callback(tool_call_id: str, tool_name: str, partial_args: dict) -> None
    """

    _tool_names: dict[str, str] = field(default_factory=dict)
    """Mapping of tool_call_id -> tool_name."""

    _buffers: dict[str, str] = field(default_factory=dict)
    """Mapping of tool_call_id -> accumulated JSON string."""

    _last_parsed: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Last successfully parsed args per tool_call_id, for change detection."""

    received_updates: list[tuple[str, str, dict[str, Any]]] = field(default_factory=list)
    """All received updates as (tool_call_id, tool_name, args) tuples. Useful for testing."""

    async def __call__(self, ctx: Any, event: Any) -> None:
        """Event handler interface - processes stream events."""
        await self.handle_event(event)

    async def handle_event(self, event: Any) -> None:
        """Process a stream event, tracking partial tool call arguments."""
        if isinstance(event, PartStartEvent) and isinstance(event.part, ToolCallPart):
            tool_call_id = event.part.tool_call_id
            self._tool_names[tool_call_id] = event.part.tool_name
            self._buffers[tool_call_id] = event.part.args_as_json_str() if event.part.args else ""
            await self._try_callback(tool_call_id)

        elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, ToolCallPartDelta):
            delta_tool_call_id = event.delta.tool_call_id
            if delta_tool_call_id is not None and isinstance(event.delta.args_delta, str):
                self._buffers[delta_tool_call_id] = (
                    self._buffers.get(delta_tool_call_id, "") + event.delta.args_delta
                )
                await self._try_callback(delta_tool_call_id)

    async def _try_callback(self, tool_call_id: str) -> None:
        """Try to parse accumulated JSON and call callbacks if changed."""
        buffer = self._buffers.get(tool_call_id, "")
        if not buffer:
            return
        try:
            parsed = pydantic_core.from_json(buffer, allow_partial="trailing-strings")
            if isinstance(parsed, dict) and parsed != self._last_parsed.get(tool_call_id):
                self._last_parsed[tool_call_id] = parsed.copy()
                tool_name = self._tool_names.get(tool_call_id, "")

                # Store the update for testing/debugging
                self.received_updates.append((tool_call_id, tool_name, parsed.copy()))

                # Call tool's on_args_stream if available
                if self.tool_lookup and self.get_agent_context:
                    tool = self.tool_lookup(tool_name)
                    if tool and tool.on_args_stream:
                        agent_ctx = self.get_agent_context()
                        await tool.on_args_stream(agent_ctx, tool_call_id, parsed.copy())

                # Call general callback if provided
                if self.on_args_update:
                    await self.on_args_update(tool_call_id, tool_name, parsed.copy())
        except ValueError:
            # Not valid JSON yet, skip
            pass

    def get_final_args(self, tool_call_id: str) -> dict[str, Any] | None:
        """Get the final parsed arguments for a tool call."""
        return self._last_parsed.get(tool_call_id)

    def clear(self) -> None:
        """Clear all tracked state."""
        self._tool_names.clear()
        self._buffers.clear()
        self._last_parsed.clear()
        self.received_updates.clear()
