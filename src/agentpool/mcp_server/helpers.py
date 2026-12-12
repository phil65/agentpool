"""Helper functions for MCP server client operations.

This module contains stateless utility functions that support MCP tool conversion
and content handling for PydanticAI integration.
"""

from typing import TYPE_CHECKING, Any, cast

from agentpool.log import get_logger


if TYPE_CHECKING:
    from mcp.types import Tool as MCPTool
    from schemez import OpenAIFunctionDefinition


logger = get_logger(__name__)


def mcp_tool_to_input_schema(tool: MCPTool) -> OpenAIFunctionDefinition:
    """Convert MCP tool inputSchema to OpenAI function schema format (schema unchanged)."""
    parameters: dict[str, Any] = tool.input_schema or {"type": "object", "properties": {}}
    return cast(
        "OpenAIFunctionDefinition",
        {"name": tool.name, "description": tool.description or "", "parameters": parameters},
    )
