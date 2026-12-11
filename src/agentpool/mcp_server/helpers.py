"""Helper functions for MCP server client operations.

This module contains stateless utility functions that support MCP tool conversion
and content handling for PydanticAI integration.
"""

from typing import TYPE_CHECKING, Any, cast

from agentpool.log import get_logger


if TYPE_CHECKING:
    from mcp.types import ContentBlock, Tool as MCPTool
    from schemez import OpenAIFunctionDefinition


logger = get_logger(__name__)


def mcp_tool_to_input_schema(tool: MCPTool) -> OpenAIFunctionDefinition:
    """Convert MCP tool inputSchema to OpenAI function schema format (schema unchanged)."""
    parameters: dict[str, Any] = tool.input_schema or {"type": "object", "properties": {}}
    return cast(
        "OpenAIFunctionDefinition",
        {"name": tool.name, "description": tool.description or "", "parameters": parameters},
    )


def extract_text_content(mcp_content: list[ContentBlock]) -> str:
    """Extract text content from MCP content blocks.

    Args:
        mcp_content: List of MCP content blocks

    Returns:
        First available text content or fallback string
    """
    from mcp.types import TextContent

    for block in mcp_content:
        match block:
            case TextContent(text=text):
                return text

    # Fallback: stringify the content
    return str(mcp_content[0]) if mcp_content else "Tool executed successfully"
