---
sync:
  agent: doc_sync_agent
  dependencies:
    - src/agentpool_config/mcp_server.py
title: MCP Servers
description: MCP server configuration and integration
icon: material/server
---

MCP (Model Control Protocol) servers allow agents to use external tools through a standardized protocol. They can be configured at both agent and manifest levels.

## Overview

MCP servers provide a standardized way to expose tools and resources to agents. AgentPool supports multiple server types:

- **Stdio**: Command-line servers using standard input/output
- **SSE**: Server-Sent Events based servers
- **StreamableHTTP**: HTTP streaming servers

## Scope Levels

MCP servers can be configured at different levels:

- **Agent level**: Servers available only to specific agents
- **Team level**: Servers shared within a team
- **Manifest level**: Global servers available to all agents

Servers can use simple string syntax (e.g., `"python -m mcp_server"`) or detailed configuration for advanced use cases.

## Configuration Reference

/// mknodes
{{ "agentpool_config.mcp_server.MCPServerConfig" | union_to_markdown(display_mode="yaml", header_style="pymdownx") }}
///

## Example: Floo (remote Streamable HTTP server)

Floo is a platform that runs agents' web apps in production: hosting, Postgres,
sign-in for people and agents, scheduled jobs, file storage, secrets, and logs.
Its remote MCP server lets an agent create and deploy apps, inspect deploys and
logs, and set environment variables. Connect to it with a Floo API key sent as a
Bearer header (set the `FLOO_KEY` environment variable first; see the
[Floo MCP guide](https://getfloo.com/docs/guides/mcp)):

```yaml
agents:
  deployer:
    model: openai:gpt-5-mini
    mcp_servers:
      - type: streamable-http
        name: floo
        url: "https://api.getfloo.com/mcp"
        headers:
          Authorization: "Bearer ${FLOO_KEY}"
```

## Configuration Notes

- Stdio servers execute as subprocesses with the specified command and arguments
- SSE and StreamableHTTP servers connect to remote URLs
- All server types support timeout configuration
- Environment variables can be passed to stdio servers
- Servers can be enabled/disabled without removing configuration
- Command strings like `"python -m mcp_server"` are automatically parsed into command and args
- Use manifest-level servers for shared tools, agent-level for specialized tools
