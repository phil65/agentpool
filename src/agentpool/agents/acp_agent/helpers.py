"""Helper functions for ACP v2 agent."""

from typing import TYPE_CHECKING

from aclientp.schema.v2 import McpServerAcp, McpServerHttp, supports


if TYPE_CHECKING:
    from collections.abc import Sequence

    from aclientp.schema.v2 import AgentCapabilities, McpServer
    import structlog


def filter_servers_by_capabilities(
    servers: Sequence[McpServer],
    agent_capabilities: AgentCapabilities | None,
    *,
    logger: structlog.stdlib.BoundLogger | None = None,
) -> list[McpServer]:
    """Filter MCP servers based on agent's supported transports.

    Args:
        servers: ACP v2 MCP servers to filter (not agentpool_config types)
        agent_capabilities: Agent's v2 capabilities (None = no HTTP/ACP support)
        logger: Optional logger for warnings about unsupported servers

    Returns:
        Servers compatible with the agent's capabilities
    """
    supports_http = supports(agent_capabilities, "session.mcp.http")
    supports_acp = supports(agent_capabilities, "session.mcp.acp")
    supported_servers: list[McpServer] = []
    unsupported_servers: list[tuple[McpServer, str]] = []

    for server in servers:
        match server:
            case McpServerHttp() if not supports_http:
                unsupported_servers.append((server, "HTTP"))
            case McpServerAcp() if not supports_acp:
                unsupported_servers.append((server, "ACP"))
            case _:
                # Stdio servers (always supported on v1 compat too) or supported transport types
                supported_servers.append(server)

    if unsupported_servers and logger:
        transports = ", ".join(sorted({t for _, t in unsupported_servers}))
        server_names = ", ".join(
            s.name if isinstance(s, McpServerHttp | McpServerAcp) else s.type
            for s, _ in unsupported_servers
        )
        logger.warning(
            "Agent does not support some MCP transports, skipping servers",
            unsupported_transports=transports,
            skipped_servers=server_names,
            unsupported_count=len(unsupported_servers),
            supported_http=supports_http,
            supported_acp=supports_acp,
        )

    return supported_servers
