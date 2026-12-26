"""Built-in stdio MCP proxy that filters tools from an upstream MCP server.

Spawned by :meth:`BaseMCPServerConfig.wrap_with_mcp_filter` via
``python -m agentpool.mcp_server.filter_proxy`` with the serialized
:data:`MCPServerConfig` JSON stored in ``AGENTPOOL_MCP_FILTER_CONFIG``.
"""

import os
from typing import TYPE_CHECKING, assert_never

from fastmcp.client.transports import SSETransport, StdioTransport, StreamableHttpTransport
from fastmcp.server import create_proxy
from fastmcp.server.transforms import Visibility
from pydantic import TypeAdapter

from agentpool_config.mcp_server import (
    MCP_FILTER_CONFIG_ENV,
    MCPServerConfig,
    SSEMCPServerConfig,
    StdioMCPServerConfig,
    StreamableHTTPMCPServerConfig,
)


if TYPE_CHECKING:
    from fastmcp import FastMCP
    from fastmcp.client.transports import ClientTransport


_CONFIG_ADAPTER: TypeAdapter[MCPServerConfig] = TypeAdapter(MCPServerConfig)


def _build_transport(config: MCPServerConfig) -> ClientTransport:
    """Build the FastMCP client transport for an upstream MCP server config."""
    match config:
        case StdioMCPServerConfig():
            env = {k: v for k, v in config.get_env_vars().items() if k != MCP_FILTER_CONFIG_ENV}
            return StdioTransport(
                command=config.command,
                args=config.args,
                env=env,
                keep_alive=False,
            )
        case SSEMCPServerConfig():
            auth = config.auth.to_fastmcp_auth() if config.auth.oauth else None
            return SSETransport(url=str(config.url), headers=config.resolved_headers, auth=auth)
        case StreamableHTTPMCPServerConfig():
            auth = config.auth.to_fastmcp_auth() if config.auth.oauth else None
            return StreamableHttpTransport(
                url=str(config.url),
                headers=config.resolved_headers,
                auth=auth,
            )
        case _ as unreachable:
            assert_never(unreachable)


def build_filter_proxy(config: MCPServerConfig) -> FastMCP:
    """Create a FastMCP proxy server with tool visibility transforms applied."""
    transport = _build_transport(config)
    proxy = create_proxy(transport, name=config.name or "mcp-filter-proxy")

    if config.enabled_tools is not None:
        proxy.add_transform(Visibility(False, components={"tool"}, match_all=True))
        if config.enabled_tools:
            proxy.add_transform(
                Visibility(True, names=set(config.enabled_tools), components={"tool"})
            )
    elif config.disabled_tools is not None and config.disabled_tools:
        proxy.add_transform(
            Visibility(False, names=set(config.disabled_tools), components={"tool"})
        )

    return proxy


def load_config_from_env() -> MCPServerConfig:
    """Deserialize the wrapped MCP server config from the environment."""
    raw = os.environ.get(MCP_FILTER_CONFIG_ENV)
    if not raw:
        msg = f"Environment variable {MCP_FILTER_CONFIG_ENV!r} is required"
        raise RuntimeError(msg)
    return _CONFIG_ADAPTER.validate_json(raw)


def main() -> None:
    """Run the filtering proxy over stdio."""
    config = load_config_from_env()
    proxy = build_filter_proxy(config)
    proxy.run(transport="stdio", show_banner=False)


if __name__ == "__main__":
    main()
