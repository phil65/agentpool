---
title: A2A Server
description: Expose AgentPool agents to other agents via the A2A protocol
icon: lucide/network
---

# A2A Server

The A2A server exposes the pool's agents through the [Agent2Agent protocol](https://a2a-protocol.org/)
(version 1.0), so agents built with other frameworks can discover and call them.

```
POST http://localhost:8001/agent1                              -> JSON-RPC endpoint of agent 1
GET  http://localhost:8001/agent1/.well-known/agent-card.json  -> Its agent card
```

## Quick Start

```bash
# On this machine only
agentpool serve-a2a config.yml

# Reachable from other machines: needs a token
AGENTPOOL_A2A_TOKEN=<secret> agentpool serve-a2a config.yml --host 0.0.0.0 \
  --public-url https://agents.example.com
```

`--public-url` is the base URL the agent cards advertise. Set it behind a reverse proxy or
when binding to `0.0.0.0`: clients call the URL they find in the card.

See [`serve-a2a`](../cli/serve-a2a.md) for all CLI options.

## Tasks and streaming

- Messages with the same context ID are turns of one session and run one after another.
- `message/stream` sends the agent's text as chunks of one artifact while it is generated.
  If the result differs from that text (the agent said something before a tool call, or has
  structured output), a last update without `append` replaces it with the result.
- Data parts reach the agent as JSON text. Structured output is returned as a data part.
- `tasks/cancel` stops the running agent.
- Tasks and contexts are kept in memory: they are gone when the server stops.

## Authentication

With `--token` (or `AGENTPOOL_A2A_TOKEN`), every request must carry
`Authorization: Bearer <token>`, the one for the agent card included. The card names the
scheme. Without a token the server only binds to a loopback host. See
[AG-UI Server](agui-server.md#authentication), which works the same way.

## Programmatic Usage

```python
from agentpool import AgentPool
from agentpool_server.a2a_server import A2AServer


async def main():
    async with AgentPool("config.yml") as pool:
        server = A2AServer(pool, port=8001)
        async with server, server.run_context():
            ...
```
