---
title: AG-UI Server
description: Expose AgentPool agents via the AG-UI protocol
icon: material/message-text
---

# AG-UI Server

The AG-UI server exposes AgentPool agents through the [AG-UI protocol](https://docs.ag-ui.com/), enabling integration with AG-UI compatible clients and frontends.

## Overview

AG-UI (Agent User Interface) is a standardized protocol for building agent interfaces. The AG-UI server makes each agent in your pool available at its own endpoint, providing a consistent API for agent interaction.

```
POST http://localhost:8002/agent1  -> Agent 1
POST http://localhost:8002/agent2  -> Agent 2
GET  http://localhost:8002/        -> List all agents
```

## Quick Start

```bash
# Run with default settings
agentpool serve-agui config.yml

# Custom port
agentpool serve-agui config.yml --port 8002

# Reachable from other machines: needs a token
AGENTPOOL_AGUI_TOKEN=<secret> agentpool serve-agui config.yml --host 0.0.0.0
```

See [`serve-agui`](../cli/serve-agui.md) for all CLI options.

## Authentication

With `--token` (or `AGENTPOOL_AGUI_TOKEN`), every request must carry
`Authorization: Bearer <token>`; others get `401`. Without a token the server has no
auth: whoever reaches its address runs the agents and their tools, so it only binds to a
loopback host (`localhost`, `127.0.0.1`, `::1`) then and refuses to start on any other.
`AGUIServer(pool, token=...)` and `A2AServer(pool, token=...)` work the same way.

Browser requests sent by a page of another origin (an `Origin` other than the server's
own, or a cross-site navigation) are refused with `403` either way, so a web page can't
drive a local server through your browser; a frontend calls it from its own backend or
from a page the same origin serves.

## Programmatic Usage

```python
import anyio
from agentpool import AgentPool
from agentpool_server.agui_server import AGUIServer


async def main():
    pool = AgentPool()
    await pool.add_agent(Agent("assistant", model="openai:gpt-4"))
    
    server = AGUIServer(pool, host="localhost", port=8002)
    
    async with server, server.run_context():
        # Server running at http://localhost:8002
        # Agent available at POST http://localhost:8002/assistant
        await anyio.sleep_forever()


anyio.run(main)
```

## API Endpoints

### List Agents

```
GET /
```

Returns a list of all available agents:

```json
{
  "agents": [
    {
      "name": "assistant",
      "route": "/assistant",
      "model": "openai:gpt-4"
    },
    {
      "name": "coder",
      "route": "/coder",
      "model": "anthropic:claude-sonnet-4-20250514"
    }
  ],
  "count": 2
}
```

### Interact with Agent

```
POST /{agent_name}
```

Runs the agent on a thread ([`RunAgentInput`](https://docs.ag-ui.com/spec/1.0/basic/run-input))
and answers with the run's events (SSE). All agent types are served; the server speaks AG-UI 1.0
and works with 0.x clients.

## Threads and sessions

AG-UI clients send the whole conversation with every run. Each thread has a session of its own,
so several users (and threads) run at once and don't see each other:

- A request that goes on from the thread's last answer continues its session.
- One that went back in the conversation (an edited or regenerated message) branches it there.
- One whose messages the server doesn't know (after a restart, from another server) starts a new
  session: native and AG-UI agents take the messages over as their history, others are told the
  conversation so far in text.

| Request field | What the agent gets |
|---|---|
| `messages` | The user's new messages are the prompt, with images and files where the agent takes them; system and developer messages are instructions |
| `context`, `state` | Part of the instructions |
| `tools` | Tools the agent can call and the application runs (native agents) |
| `resume` | The answers to the turn's questions |

## Tools of the application

A native agent can call the tools a request brings along. The run then ends successfully, with the
calls in `pendingToolCallIds`; the next run brings their results as tool messages and goes on
with the turn.

## Approvals and questions

When an agent asks for something (to approve a tool call, for input an MCP server or a tool wants),
the run ends with an [interrupt](https://docs.ag-ui.com/concepts/interrupts). Answer it with
`resume` in the next run:

```json
{"interruptId": "...", "status": "resolved", "payload": {"approved": true}}
```

An approval may have `editedArgs` (run the call with these arguments instead), a `reason` (with a
denial: what the model is told) and a `scope` (`"session"` decides for later calls of the tool in
this thread too). When the agent's backend proposes rules (Claude Code, Codex), the approval's
`responseSchema` has a `rule` property listing them (`oneOf` with `const` ids and `title` labels):
name one with the approval to apply it from now on. A request that leaves a question open is refused with `RUN_ERROR`, and the
question stays open.

A turn waits 10 minutes for the application (`AGUIServer(wait_timeout=...)`, the interrupts'
`expiresAt`), then it is cancelled. Results of the application's tools may still come later:
native agents go on from them.

## Architecture

```mermaid
graph LR
    subgraph Clients
        AGUI["AG-UI Client"]
        Custom["Custom Frontend"]
    end
    
    subgraph Server["AG-UI Server"]
        Router["Router"]
        Threads["Threads"]
    end
    
    subgraph Pool["Agent Pool"]
        A1["Agent 1"]
        A2["Agent 2"]
    end
    
    AGUI -->|POST /agent1| Router
    Custom -->|POST /agent2| Router
    Router --> Threads
    Threads -->|session| A1
    Threads -->|session| A2
```

## Configuration

### Agent Configuration

```yaml
# config.yml
agents:
  assistant:
    type: native
    model: openai:gpt-5-mini
    system_prompt: "You are a helpful assistant."
    
  coder:
    type: claude_code
    model: sonnet
    tools:
      - type: file_access
      - type: process_management
```

Each agent becomes available at its own route (`/assistant`, `/coder`, etc.).

## Server Methods

The `AGUIServer` class provides helpful methods for working with agents:

```python
# Get URL for a specific agent
url = server.get_agent_url("assistant")
# Returns: "http://localhost:8002/assistant"

# List all agent routes
routes = server.list_agent_routes()
# Returns: {"assistant": "http://localhost:8002/assistant", ...}
```

## Use Cases

### Building Custom Frontends

AG-UI provides a standardized protocol for building agent interfaces, making it easy to create custom frontends:

```javascript
// JavaScript client example
const response = await fetch('http://localhost:8002/assistant', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    // AG-UI request format
    messages: [{ role: 'user', content: 'Hello!' }]
  })
});
```

### Multi-Agent Applications

Expose multiple specialized agents through a single server:

```yaml
agents:
  writer:
    model: openai:gpt-4
    system_prompt: "You are a creative writer."
    
  reviewer:
    model: anthropic:claude-sonnet-4-20250514
    system_prompt: "You review and improve text."
    
  translator:
    model: openai:gpt-4
    system_prompt: "You translate text between languages."
```

Each agent is independently accessible, allowing clients to route requests to the appropriate specialist.
