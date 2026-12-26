"""MCP server whose process can end, and that then may not start again."""

import os
from pathlib import Path
import sys

from fastmcp import FastMCP


mcp = FastMCP("crashing")


@mcp.tool
def pid() -> int:
    """The process that answers."""
    return os.getpid()


@mcp.tool
def crash() -> str:
    """End the process."""
    os._exit(1)


@mcp.prompt
def hello() -> str:
    """Say hello."""
    return "hello"


if __name__ == "__main__":
    if Path(sys.argv[1]).exists():  # The test wants it to fail
        sys.exit(1)
    mcp.run(show_banner=False)
