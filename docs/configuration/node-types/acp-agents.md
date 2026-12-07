---
sync:
  agent: doc_sync_agent
  dependencies:
    - src/agentpool/models/acp_agents.py
title: ACP Agents
description: External ACP agent integration
icon: material/connection
---

ACP (Agent Client Protocol) agents allow integration of external coding agents and AI assistants into the AgentPool pool. These agents run as separate processes and communicate via the ACP protocol.

## Overview

AgentPool supports integration with many popular coding agents:

- **Claude Code**: Anthropic's Claude-based coding agent
- **Google Antigravity (`agy`)**: Google's Antigravity CLI coding agent
- **Gemini CLI**: Google's Gemini-based coding agent
- **Codex**: OpenAI Codex-based agent
- **OpenCode**: Open-source coding agent
- **Goose**: Block's AI coding assistant
- **OpenHands**: Open-source AI coding agent
- **FastAgent**: Fast and lightweight coding agent
- **Amp**: Sourcegraph's AI coding assistant
- **Auggie**: AI pair programming assistant
- **Cagent**: AI coding agent
- **Kimi**: Moonshot's AI coding agent
- **Stakpak**: AI infrastructure assistant
- **VTCode**: Visual Studio Code AI assistant
- **Mistral**: Mistral AI's coding agent

These agents can be configured to work alongside AgentPool agents, enabling hybrid workflows that leverage specialized external tools.

## Configuration Reference

/// mknodes
{{ "agentpool.models.acp_agents.ACPAgentConfigTypes" | union_to_markdown(display_mode="yaml", header_style="pymdownx", as_listitem=False, wrapped_in="agentname") }}
///

## Configuration Notes

- ACP agents run as separate processes (or remote endpoints) communicating over ACP v2 (with automatic ACP v1 compatibility via `aclientp.v1_compat`)
- When an external ACP v2 agent advertises prompt delivery (`capabilities.session.prompt.delivery.steer`, ACP RFD #1261), `ACPAgent` enables native mid-turn steering (`capabilities.native_steer = True`) automatically after `initialize`, forwarding steers with `delivery: "steer"` and withdrawing pending steers via `$/cancel_request` (agents without the capability fall back to waiting for turn end; queueing stays owned by AgentPool)
- External ACP agents use their own filesystem and shell; AgentPool does not expose client `fs/*` or `terminal/*` handlers
- Each agent type has specific configuration options for its underlying tool
- Model selection depends on what the external agent supports
- MCP servers can be attached to capable agents for extended functionality
- Environment variables can be used for API keys and secrets
- Agents are started on-demand and terminated when the pool closes

## Google Antigravity (agy)

Google Antigravity's `agy` CLI provides a built-in ACP stdio server (`agy acp`) that authenticates with your existing Google login (run `agy acp --login` once if you are not yet signed in) and draws from that account's quota.

### Interactive configuration

```yaml
agents:
  gemini:
    type: acp
    provider: custom
    command: agy
    args: ["acp"]
    cwd: /path/to/project
```

Use this default configuration for interactive or supervised workflows: file reads work within `cwd`, while shell commands raise ACP permission requests that AgentPool routes through its `InputProvider` (or forwards as MCP elicitations when exposed via `agentpool serve-mcp`).

### Autonomous worker configuration

```yaml
agents:
  gemini_worker:
    type: acp
    provider: custom
    command: agy
    args: ["acp", "--sandbox", "--dangerously-skip-permissions"]
    cwd: /path/to/project
```

Use this variant for unattended or autonomous workers where no user is present to answer permission prompts: `--dangerously-skip-permissions` auto-approves tool requests while `--sandbox` enables terminal restrictions to constrain execution. Additional `agy acp` flags such as `--add-dir` (repeatable) and `--process-per-session` can also be added to `args`.

### `type: acp` (`agy`) vs. `type: antigravity`

- **`type: acp` with `command: agy`** (this page): runs the installed `agy` CLI over ACP using your Google account login and its quota, with no API key or extra Python dependency required.
- **[`type: antigravity`](antigravity-agents.md)**: uses the `google-antigravity` Python SDK (`agentpool[antigravity]`) directly with a Gemini Developer API key, Vertex AI credentials, or a local OpenAI-compatible server, exposing native structured output, policy presets, and SDK-level config options.

### ACP registry note

The ACP registry lists a standalone `antigravity-acp` binary distribution (`agy_acp_server.par`), but `provider: registry` with `registry_id: antigravity-acp` does not currently work out of the box—it does not reuse `agy`'s existing Google login (failing `session/new` with `Authentication required`) and `aclientp`'s extractor only unpacks `agy_acp_server.par` without the archive's sibling `localharness_external` binary—so use `provider: custom` with `command: agy` instead.

## Remote Agents (experimental)

With `provider: remote`, AgentPool connects to an ACP agent served over the network instead
of starting a process. It uses the client side of ACP's Streamable HTTP & WebSocket transport
(an RFD, supported by the TypeScript SDK's experimental server): `http(s)://` URLs use
Streamable HTTP, `ws(s)://` URLs WebSocket.

```yaml
agents:
  contexter:
    type: acp
    provider: remote
    url: https://contexter.net/api/acp
    headers:
      X-API-Key: ${CONTEXTER_API_KEY}
```

- `${VAR}` in header values is replaced by the environment variable when the agent starts
- The remote agent uses its own filesystem and shell (ACP v2 has no client `fs/*` or `terminal/*` methods)
- Tools exposed via `tools` are served on localhost, so only agents on the same machine can
  reach them
- Speaks ACP v2 natively and supports ACP v1 remote agents transparently via `wrap_v1_compat`
