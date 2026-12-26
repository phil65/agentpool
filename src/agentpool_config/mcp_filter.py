"""Lets an agent use only the allowed tools of a MCP server.

For agents that connect to MCP servers themselves and can't be told which tools to leave out:
they start this as a stdio server, which passes everything else on to the real one. The
server's config comes in an environment variable: arguments are visible to other users.
"""

import os
from typing import TYPE_CHECKING, assert_never, override

import anyio
from fastmcp.client.transports import SSETransport, StdioTransport, StreamableHttpTransport
from fastmcp.exceptions import NotFoundError
from fastmcp.server.middleware import Middleware
from fastmcp.server.providers.proxy import FastMCPProxy, StatefulProxyClient
from pydantic import TypeAdapter

from agentpool_config.mcp_server import (
    FILTERED_SERVER_ENV,
    MCPServerConfig,
    SSEMCPServerConfig,
    StdioMCPServerConfig,
    StreamableHTTPMCPServerConfig,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastmcp.client.transports import ClientTransport
    from fastmcp.server.middleware import CallNext, MiddlewareContext
    from fastmcp.tools import Tool, ToolResult
    import mcp.types as mt


class ToolFilter(Middleware):
    """Hides the tools a server's config doesn't allow, and refuses to call them."""

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config

    @override
    async def on_list_tools(
        self,
        context: MiddlewareContext[mt.ListToolsRequest],
        call_next: CallNext[mt.ListToolsRequest, Sequence[Tool]],
    ) -> Sequence[Tool]:
        return [tool for tool in await call_next(context) if self.config.is_tool_allowed(tool.name)]

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        if not self.config.is_tool_allowed(context.message.name):
            raise NotFoundError(f"Unknown tool: {context.message.name!r}")
        return await call_next(context)


def create_filter(config: MCPServerConfig) -> FastMCPProxy:
    """A server with the allowed tools of the configured one, which gets one connection."""
    transport: ClientTransport
    auth = None
    match config:
        case StdioMCPServerConfig(command=command, args=args):
            transport = StdioTransport(command=command, args=args, env=config.get_env_vars())
        case SSEMCPServerConfig(url=url, resolved_headers=headers):
            transport = SSETransport(url=str(url), headers=headers)
            auth = config.auth.to_fastmcp_auth() if config.auth.oauth else None
        case StreamableHTTPMCPServerConfig(url=url, resolved_headers=headers):
            transport = StreamableHttpTransport(url=str(url), headers=headers)
            auth = config.auth.to_fastmcp_auth() if config.auth.oauth else None
        case _ as unreachable:
            assert_never(unreachable)
    client = StatefulProxyClient(
        transport, timeout=config.timeout, init_timeout=config.init_timeout, auth=auth
    )
    return FastMCPProxy(
        client_factory=client.new_stateful,
        name=config.name or "mcp",
        provider_error_strategy="raise",
        middleware=[ToolFilter(config)],
    )


async def main() -> None:
    """Serve the server named in the environment on stdio."""
    config = TypeAdapter[MCPServerConfig](MCPServerConfig).validate_json(
        os.environ.pop(FILTERED_SERVER_ENV)
    )
    await create_filter(config).run_stdio_async(show_banner=False)


if __name__ == "__main__":
    anyio.run(main)
