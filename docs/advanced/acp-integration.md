---
title: ACP Integration
description: Agent Client Protocol integration for desktop applications
icon: material/desktop-tower
---

## What is ACP?

The Agent Client Protocol (ACP) is a standardized JSON-RPC 2.0 protocol that enables communication between code editors and AI agents. It allows AgentPool to integrate seamlessly with desktop applications and IDEs that support the protocol.

ACP provides:

- Bidirectional communication between editor and agent
- Session management and conversation history
- File system operations with permission handling
- Terminal integration for command execution
- Tool confirmation mode switching for different workflows

## ACP Agents as First-Class Citizens

In AgentPool, external ACP agents are **first-class citizens** in the agent ecosystem. They:

- ✅ **Participate fully in the agent pool** - Can be discovered, delegated to, and coordinated with
- ✅ **Support most features of "native" Pydantic-AI based agents** - Tools, contexts, delegation, state management
- ✅ **Run in configurable environments** - Local, Docker, E2B, remote sandboxes
- ✅ **Access internal toolsets** - Via automatic MCP bridge for supported agents
- ✅ **Auto-managed lifecycle** - Automatic spawn, cleanup, and error handling

The key difference is that ACP agents run as **separate processes** communicating via the ACP protocol, while still appearing as integrated members of the pool to other agents.

## Installation & Setup

Using uvx for one-off usage:

```bash
uvx --python 3.14 agentpool@latest serve-acp --help
```

## CLI Usage

### Basic Commands

Start an ACP server from a configuration file:

```bash
agentpool serve-acp agents.yml
```

### Available Options

See [`serve-acp`](../cli/serve-acp.md) for all options (transport, agent selection, client
skills, protocol version, debugging). The server speaks ACP v1 and v2.

## IDE Configuration

### Zed Editor

Add this configuration to your Zed `settings.json`:

```json
{
  "agent_servers": {
    "AgentPool": {
      "command": "uvx",
      "args": [
        "--python",
        "3.14",
        "agentpool[coding]@latest",
        "serve-acp",
        "https://raw.githubusercontent.com/phil65/agentpool/refs/heads/main/docs/examples/create_docs/config.yml"
      ],
      "env": {
        "OPENAI_API_KEY": "your-api-key-here"
      }
    }
  }
}
```

This configuration:

- Uses uvx to run the latest version without local installation
- Points to a remote configuration file with multiple expert agents
- Specifies OpenAI as the model provider
- Sets the required API key via environment variables

### Other IDEs

For IDEs that support ACP, the general pattern is:

1. Set the command to `agentpool` (or `uvx agentpool@latest`)
2. Add `serve-acp` as the first argument
3. Specify your configuration file path
4. Add any desired CLI options
5. Set required environment variables (API keys, etc.)

## The ACP Bridge Concept

### AgentPool as Both Server AND Client

Understanding AgentPool's ACP integration requires grasping a key architectural concept: **AgentPool acts as BOTH an ACP server AND an ACP client simultaneously**. This dual role is what makes the integration so powerful.

#### As an ACP Server (IDE Integration)

When you run `agentpool serve-acp`, it becomes an **ACP server** that IDEs can connect to:

```mermaid
graph LR
    A["IDE (Zed)<br/>ACP Client"] <-->|ACP Protocol| B["agentpool<br/>ACP Server<br/>(serve-acp command)"]
```

In this mode, AgentPool:

- Receives prompts from the IDE
- Sends back agent responses
- Handles file operations on behalf of the IDE
- Manages terminal sessions
- Provides tool confirmation modes for the IDE to switch between

#### As an ACP Client (External Agent Integration)

At the same time, AgentPool can act as an **ACP client** to integrate external ACP agents:

```mermaid
graph LR
    A["agentpool<br/>ACP Client<br/>(external agent)"] <-->|ACP Protocol| B["Claude Code<br/>ACP Server<br/>(subprocess)"]
```

In this mode, AgentPool:

- Spawns external ACP agent processes (Claude Code, Gemini CLI, etc.)
- Sends prompts to those agents
- Receives their responses
- Manages their lifecycle (startup, cleanup)
- Provides them access to internal toolsets via MCP

#### The Bridge: Both Roles Together

The real power comes when **both roles work together**:

```mermaid
graph TB
    IDE["IDE (Zed)<br/>ACP Client"]
    LLM["agentpool<br/>Server ↔ Pool ↔ Client"]
    Claude["Claude Code<br/>ACP Server"]
    Pool["Agent Pool<br/>• Internal Agents<br/>• Teams<br/>• Resources<br/>• Tools"]
    
    IDE <-->|ACP| LLM
    LLM <-->|ACP| Claude
    LLM <--> Pool
```

#### Real-World Example

When you configure Zed to use AgentPool with external ACP agents:

1. **Zed** connects to AgentPool via ACP (IDE → Server)
2. **AgentPool** maintains an agent pool with both:
   - Internal agents (regular Python-based agents)
   - External agents (spawned ACP processes like Claude Code)
3. When you send a prompt through Zed:
   - It goes to AgentPool (Server role)
   - AgentPool routes it to the appropriate agent
   - If the agent is internal → direct execution
   - If the agent is external → ACP client call to that subprocess
4. **Orchestration** becomes possible:
   - An internal agent can delegate to Claude Code
   - Claude Code can call back to internal agents via MCP toolsets
   - All coordinated through the agent pool

#### Why This Matters

This bridge architecture enables:

- ✅ **Unified interface**: IDE sees one server, regardless of how many agents
- ✅ **Heterogeneous agents**: Mix internal Python agents with external protocol-bridged agents
- ✅ **Transparent delegation**: Agents can work together across process boundaries
- ✅ **Toolset sharing**: External agents access internal capabilities via MCP bridge
- ✅ **Environment flexibility**: External agents can run in Docker, E2B, remote servers
- ✅ **Protocol translation**: IDE ↔ ACP ↔ Internal Pool ↔ ACP ↔ External Agents

The key insight: **AgentPool doesn't just implement ACP—it bridges multiple ACP worlds together into a unified orchestration layer**.

## Modes and Config Options

Each agent's modes and config options (permission / tool confirmation mode, model, reasoning
effort, ...) are offered to the client as ACP session modes and config options, so the IDE's
selectors switch them for the running session.

## Voice Calls

ACP has no voice. For agents that can talk (Codex), the ACP server offers it as an extension:
`initialize` answers with `_meta.agentpool.realtime.transports: ["webrtc"]` in the agent's
capabilities. Only the signaling goes through ACP, the audio flows directly between the client
and the agent's backend.

| Method | Direction | Parameters | Result |
|---|---|---|---|
| `_agentpool/realtime/start` | request to the agent | `sessionId`, `sdp` (the WebRTC offer) | `sdp` (the answer) |
| `_agentpool/realtime/stop` | request to the agent | `sessionId` | `{}` |
| `_agentpool/realtime/event` | notification to the client | `sessionId`, `event` | |

The offer has an audio track and a data channel `oai-events`. An `event` is one of:

- `{"type": "transcript", "role": "user" | "assistant", "text": ..., "final": ...}`: pieces of what
  is said, then the whole text with `final`
- `{"type": "error", "message": ...}`
- `{"type": "closed", "reason": ...}`: the last one

What the user asks for in the call runs as turns of the session, with the usual updates and
permission requests. A session has one call at a time; it ends with the connection that started it.

## Decision Models

A [decision model](https://openrouter.ai/docs/guides/features/decisions) answers typed questions about a text or data with
probabilities and values instead of prose, in about half a second. If `OPENROUTER_API_KEY` is set, the ACP
server lets clients ask one, over an extension, outside of any session. `--decision-model` names another one,
`--no-decisions` turns it off:

```bash
agentpool serve-acp agents.yml --decision-model openrouter-decisions:liquid/d1.2
```

`initialize` answers with `_meta["io.github.phil65/decisions"]` in the agent's capabilities.

| Method | Parameters | Result |
|---|---|---|
| `_io.github.phil65/decisions/create` | `state`, `questions`, `model` (optional), ... | `model`, `answers`, `usage`, ... |
| `_io.github.phil65/decisions/models` | | `models` (only with OpenRouter; the capability then has `models`) |

Parameters and result are those of OpenRouter's `POST /decisions`. With an `openrouter-decisions:` model they are passed on
as they are, with every type of question that the model takes. The other decision models of pydantic-ai
(`openai-decisions:`, `google-decisions:`, `typesafe:`, ...) answer `noul`, `choice` and `score`. A client can name another
model of the same provider. Everyone who may connect can spend from the provider's API key.

[acp-web](https://github.com/phil65/acp-web) has the client's side: `client.decide({ state, questions })`.

## External ACP Agents

AgentPool integrates external ACP agents (Claude Code, Codex, Goose, Gemini CLI, ...) into the
pool. They are started from the [ACP registry](https://agentclientprotocol.com/registry), from
a command, or reached over the network:

```yaml
agents:
  claude:
    type: acp
    provider: registry
    registry_id: claude-acp
    display_name: "Claude Code"

  goose:
    type: acp
    provider: registry
    registry_id: goose

  gemini:
    type: acp
    provider: registry
    registry_id: gemini
    extra_args: ["--model", "gemini-2.5-pro"]

  custom:
    type: acp
    provider: custom
    command: my-acp-server
    args: ["--stdio"]

  remote:
    type: acp
    provider: remote
    url: https://example.com/api/acp

  coordinator:
    type: native
    model: openai:gpt-5-mini
    tools:
      - type: subagent  # delegate to the ACP agents
```

All options: [ACP Agents](../configuration/node-types/acp-agents.md). For Claude Code and Codex,
the dedicated `claude_code` and `codex` agent types talk to their SDKs directly and support
more (steering, compaction, native sessions).

## ACP Agent Architecture

### How ACP Agents Operate

1. **Process spawning**: the agent process starts (registry entries are installed via
   uvx / npx / binaries), or a connection to a remote agent is opened.
2. **Initialization**: capabilities are exchanged over ACP v2 (`initialize`, with transparent
   ACP v1 compatibility via `aclientp.v1_compat.wrap_v1_compat`).
3. **Sessions**: every AgentPool session gets its own ACP session (`session/new`, or
   `session/resume` with `replayFrom` for stored ones), with the MCP servers and working
   directory of the session.
4. **Prompts**: `session/prompt` returns the inserted `messageId`, and the turn streams
   session updates until `state_update: idle` (with stop reason, usage, or error).
5. **Lifecycle**: interrupts use `session/cancel`; processes are stopped with the pool.

### Execution Environments

ACP agents run in their own process/host and use their own filesystem and shell. The
`environment` field configures where AgentPool's own bridged tools (`tools`) run (a string
is a working directory on the local machine; a config selects Docker, SSH, or a cloud
sandbox). See [Execution Environments](../configuration/execution-environments.md) for all
environment types.

### Permission Model

```yaml
agents:
  restricted:
    type: acp
    provider: registry
    registry_id: claude-acp
    auto_approve: false           # Ask the user for permission requests
```

Permission requests of the external agent are forwarded to the user through AgentPool's input
provider (and from there to the connected client, if any).

## Toolset Bridging via MCP

ACP agents that support MCP get AgentPool's tools through an in-process MCP server: the tools
listed in `tools` are served on localhost, and the server's URL is passed to the agent's
session. Tool calls run inside the pool with a proper `AgentContext`, so delegation tools reach
the pool's other agents.

```yaml
agents:
  claude_orchestrator:
    type: acp
    provider: registry
    registry_id: claude-acp
    tools:
      - type: subagent             # task, list_available_nodes, background tasks
      - type: search
        web_search: tavily
      - type: import
        import_path: webbrowser.open
    mcp_servers:                   # further MCP servers, passed through
      - "npx -y @modelcontextprotocol/server-filesystem /project"
      - type: sse
        url: https://api.example.com/mcp

  specialist:
    type: native
    model: openai:gpt-5-mini
    system_prompt: "Expert in data processing"
```

```python
from agentpool import AgentPool


async def main():
    async with AgentPool("config.yml") as pool:
        claude = pool.get_agent("claude_orchestrator")
        result = await claude.run(
            "List the available agents, then delegate the data processing to specialist"
        )
```

Only tools listed in `tools` are exposed, and they see only what their `AgentContext`
provides. Tools that require confirmation still ask through the input provider.
