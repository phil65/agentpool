"""FastMCP stdio server whose tools take parameters Python or pydantic can't name.

``from``, ``max-results`` and ``model_config`` are valid MCP parameter names.

Each tool answers with the arguments it received (JSON), so tests can check that they reach
the server unchanged.
"""

import json
from typing import Any

from fastmcp import FastMCP
from fastmcp.tools import Tool, ToolResult


SEARCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "from": {"type": "string", "description": "Sender address"},
        "max-results": {"type": "integer", "description": "Result limit", "default": 10},
        "class": {"type": "string", "enum": ["inbox", "spam"]},
        "model_config": {"type": "string"},
        "filter": {
            "type": "object",
            "properties": {"unread": {"type": "boolean"}},
            "required": ["unread"],
        },
    },
    "required": ["from"],
}
"""Input schema of the ``search`` tool."""


STRING_RESULT: dict[str, Any] = {
    "type": "object",
    "properties": {"result": {"type": "string"}},
    "required": ["result"],
    "x-fastmcp-wrap-result": True,
}
"""Output schema of a tool returning a string (as FastMCP builds it for ``-> str``)."""


class EchoArgsTool(Tool):
    """A tool with a hand-written input schema that returns its arguments."""

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        """Answer with the arguments as received."""
        text = json.dumps(arguments, sort_keys=True)
        return ToolResult(content=text, structured_content={"result": text})


mcp = FastMCP("Raw Schema Server")
mcp.add_tool(
    EchoArgsTool(
        name="search",
        description="Search mail.",
        parameters=SEARCH_SCHEMA,
        output_schema=STRING_RESULT,
    )
)


@mcp.tool
def echo(text: str, repeat: int = 1) -> str:
    """Return the text, repeated."""
    return text * repeat


if __name__ == "__main__":
    mcp.run(show_banner=False)
