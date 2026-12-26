"""MCP server with tools whose names start the same, for tests of tool filters."""

import itertools
import os
import sys
from typing import Any

from fastmcp import FastMCP


mcp = FastMCP("filtered")
numbers = itertools.count(1)


@mcp.tool
def get() -> int:
    """Get the next number."""
    return next(numbers)


@mcp.tool
def get_all() -> list[int]:
    """Get everything."""
    return []


@mcp.tool
def started_with() -> dict[str, Any]:
    """How the server was started."""
    return {"args": sys.argv[1:], "key": os.environ.get("API_KEY")}


if __name__ == "__main__":
    mcp.run(show_banner=False)
