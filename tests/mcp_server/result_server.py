"""FastMCP stdio server whose tools answer with the different kinds of MCP results.

Text only, several text blocks, structured content (object and wrapped string), an image,
text plus an image, an empty result and an error.
"""

from pathlib import Path
from typing import TypedDict

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from fastmcp.utilities.types import Image
from mcp.types import TextContent


PNG = (Path(__file__).parent / "test_image.png").read_bytes()
"""The image the image tools send."""


class Point(TypedDict):
    """A point."""

    x: int
    y: int


mcp = FastMCP("Result Server")


@mcp.tool(output_schema=None)
def text_only() -> str:
    """Answer with one text block and no structured content."""
    return "hello"


@mcp.tool(output_schema=None)
def two_texts() -> ToolResult:
    """Answer with two text blocks."""
    return ToolResult(
        content=[TextContent(type="text", text="a"), TextContent(type="text", text="b")]
    )


@mcp.tool
def point() -> Point:
    """Answer with structured content (an object) and its JSON as text."""
    return Point(x=1, y=2)


@mcp.tool
def word() -> str:
    """Answer with a string FastMCP wraps as ``{"result": ...}``."""
    return "abc"


@mcp.tool(output_schema=None)
def picture() -> Image:
    """Answer with an image only."""
    return Image(data=PNG, format="png")


@mcp.tool(output_schema=None)
def captioned_picture() -> ToolResult:
    """Answer with a text and an image."""
    image = Image(data=PNG, format="png").to_image_content()
    return ToolResult(content=[TextContent(type="text", text="a picture"), image])


@mcp.tool(output_schema=None)
def nothing() -> ToolResult:
    """Answer with no content at all."""
    return ToolResult(content=[])


@mcp.tool
def fails() -> str:
    """Answer with an error result."""
    raise ToolError("it broke")


if __name__ == "__main__":
    mcp.run(show_banner=False)
