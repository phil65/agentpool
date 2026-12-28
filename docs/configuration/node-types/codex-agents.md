---
sync:
  agent: doc_sync_agent
  dependencies:
    - src/agentpool/models/codex_agents.py
title: Codex Agents
description: Codex app-server integration
icon: material/robot
---

Codex agents provide AgentPool's integration with the Codex app-server, enabling advanced code editing, terminal access, and tool execution through Codex's JSON-RPC protocol.

## Overview

AgentPool integrates directly with Codex app-server via its JSON-RPC protocol, providing:

- **Native Codex features**: Full access to Codex's reasoning, tools, and model capabilities
- **Low latency**: Direct process communication via stdin/stdout
- **Toolset bridging**: Expose AgentPool's internal toolsets to Codex via MCP
- **Streaming events**: Real-time event propagation from Codex to AgentPool
- **Structured outputs**: Support for typed response schemas via JSON Schema

Codex agents are ideal for:

- Complex coding tasks with extended reasoning
- Terminal operations and shell command execution
- Multi-file refactoring and code generation
- Tasks benefiting from Codex's reasoning effort levels

## Configuration Reference

/// mknodes
{{ "agentpool.models.codex_agents.CodexAgentConfig" | schema_to_markdown(display_mode="yaml", header_style="pymdownx", as_listitem=False) }}
///

## Examples

### Basic Configuration

A minimal Codex agent for coding tasks:

```yaml
agents:
  codex_coder:
    type: codex
    environment: /path/to/project  # working directory (or an execution environment config)
    model: gpt-5.1-codex-max
    reasoning_effort: medium
```

### Reasoning Effort

Control how deeply Codex reasons about tasks (the levels the model offers, for example
`low`, `medium`, `high`):

```yaml
agents:
  quick_helper:
    type: codex
    model: gpt-5.1-codex-max
    reasoning_effort: low  # Fast responses

  deep_thinker:
    type: codex
    model: gpt-5.1-codex-max
    reasoning_effort: high  # Complex problem solving
```

OpenAI's models share their reasoning only as a summary. `reasoning_summary` says how much of
it clients get to see: `auto` (default), `concise`, `detailed` or `none`. Set it to `null` to
leave this to Codex's own config.

### Approval Policy and Sandbox

`approval_policy` decides when Codex asks before running a tool: `never` (default for
programmatic use), `on-request` (the model asks when it wants to) or `untrusted` (ask for
everything not known to be safe). Approvals reach the user through AgentPool's input
provider / the connected protocol client. `sandbox` limits file access (`read-only`,
`workspace-write`, `danger-full-access`).

```yaml
agents:
  auto_executor:
    type: codex
    approval_policy: never

  careful:
    type: codex
    approval_policy: untrusted
    sandbox: read-only
```

When Codex asks about a command, it proposes a command prefix as a rule ("commands starting
with `cargo test`"). For good, Codex keeps it in its own rules file (`~/.codex/rules`, every
project). For the session, AgentPool keeps it with the session and answers later requests for
single plain commands with that prefix. A command with shell operators, expansions or
redirections is always asked about. Hosts work the same way: for the session, or Codex's network
rules for good. A tool of an MCP server from Codex's own configuration can be allowed for good
there; one of the agent's `mcp_servers` can't.

With `never`, the tools of the agent's `mcp_servers` run without asking, too (by itself, Codex
would reject most of them, having nobody to ask).

`pre_tool_use` and `post_tool_use` [hooks](../hooks.md) run for AgentPool's tools, not for
Codex's own shell and edit tools: Codex only runs external commands as hooks (configured in
Codex itself). To control its own tools, use the approval policy and the sandbox.

### Plan Mode

With `collaboration_mode: plan`, Codex explores, asks, and ends its turn with a plan instead of
changes. This is apart from the approval policy, which says what it may run. Clients can switch
it like the other settings: plan first, then go back to `default` to have it done.

```yaml
agents:
  planner:
    type: codex
    collaboration_mode: plan
```

### Commands

Codex's reviewer and the skills it finds in the agent's working directory are slash commands,
which run as turns:

| Command | Does |
|---|---|
| `/review [instructions]` | Reviews the uncommitted changes, or what the instructions say |
| `/review-branch <branch>` | Reviews the changes against a branch |
| `/review-commit <sha>` | Reviews the changes of a commit |
| `/<skill> [prompt]` | Runs the prompt with a skill |

### MCP Servers

The first turn of a thread waits until the agent's MCP servers are up, at most their
`init_timeout`. `enabled_tools` and `disabled_tools` limit what Codex sees of a server:

```yaml
agents:
  careful:
    type: codex
    mcp_servers:
      - type: stdio
        name: files
        command: my-file-server
        disabled_tools: [delete_file]
```

### Subagents

Subagents Codex starts by itself show up in the turn that started them: their messages and tool
calls, and as running tasks (`/tasks`, `/tasks stop <id>`). Their approval requests reach the
user like the agent's own.

### Turns Codex Starts Itself

Codex can go on without a prompt: it works on a thread's goal turn after turn, and does what the
user asks for in a voice call. Such a turn runs like any other. It shows up in the session,
can be steered and interrupted, asks for approval, and is part of the history. A prompt sent
meanwhile steers it or waits for its end.

### Voice

With a ChatGPT login, the user can talk with Codex: `CodexAgent.start_realtime(offer)` answers
a WebRTC offer (SDP), and the audio then flows between the client and OpenAI. What Codex has to
work for runs as turns of the session. Over ACP, see
[Voice Calls](../../advanced/acp-integration.md#voice-calls).

### Toolset Integration

Expose AgentPool's tools and toolsets to Codex via an MCP bridge:

```yaml
agents:
  codex_coordinator:
    type: codex
    environment: /path/to/project
    tools:
      - type: subagent  # delegate to the pool's other agents
      - type: search
        web_search: tavily
      - my_module.my_tool  # a function as a tool
```

### Structured Output

Reference a [response definition](../responses.md):

```yaml
responses:
  bug_report:
    response_schema:
      type: inline
      fields:
        title:
          type: str
        severity:
          type: str
          description: "critical, high, medium or low"
        affected_files:
          type: list[str]

agents:
  bug_finder:
    type: codex
    output_type: bug_report
```

### MCP Servers

```yaml
agents:
  codex_with_fs:
    type: codex
    mcp_servers:
      - "uvx mcp-server-filesystem /path/to/workspace"  # stdio server shorthand
      - type: streamable-http
        url: http://localhost:8000/mcp
```

### Codex Executable

By default the agent runs `codex app-server` with `codex` from `PATH`. `executable` names
the binary explicitly:

```yaml
agents:
  pinned_codex:
    type: codex
    executable: /opt/codex/bin/codex
```

On Windows it has to be a real `codex.exe`. `npm install -g @openai/codex` puts a
`codex.cmd` shim on `PATH`, and batch scripts are refused: Windows runs them through
`cmd.exe`, which re-parses the arguments (MCP server config, ...) and could run commands
injected through them. The npm package ships the native binary in its platform package,
under `@openai\codex-win32-x64\vendor\x86_64-pc-windows-msvc\bin\codex.exe` (on ARM:
`codex-win32-arm64` and `aarch64-pc-windows-msvc`). Where that package lands depends on
the npm version and install options; to find it:

```powershell
Get-ChildItem -Recurse -Filter codex.exe (npm root -g)
```

```yaml
agents:
  codex_windows:
    type: codex
    # the path the search printed, for example:
    executable: C:/Users/me/AppData/Roaming/npm/node_modules/@openai/codex/node_modules/@openai/codex-win32-x64/vendor/x86_64-pc-windows-msvc/bin/codex.exe
```

### Passing Codex Options Through

`thread_options` passes parameters of Codex's `thread/start` request through unchanged (also
on resume and fork), for options AgentPool does not model itself.

## Runtime Switching

Model, reasoning effort, approval policy and collaboration mode are config options of the agent: protocol clients
(ACP, OpenCode) show them as switchable settings, and code can change them:

```python
from agentpool import AgentPool

async with AgentPool("config.yml") as pool:
    agent = pool.get_agent("codex_coder")
    for model in await agent.get_available_models() or []:
        print(model.id)
    await agent.set_model("gpt-5.1-codex-mini")
    await agent.set_mode("high", category_id="thought_level")
```

## Comparison with Claude Code Agents

| Feature | Codex Agent | Claude Code Agent |
|---------|-------------|-------------------|
| Protocol | Codex JSON-RPC | Claude Agent SDK |
| Reasoning control | Reasoning effort levels | Reasoning effort (adaptive thinking) |
| Tool approval | Approval policies (never / on-request / untrusted) | Permission modes |
| Planning | `collaboration_mode: plan`, apart from approvals | A permission mode (`plan`) |
| Tool hooks | AgentPool's tools only | All tools |
| Models | OpenAI (Codex) models | Claude models |

Choose Codex agents for:

- Access to Codex-specific models and reasoning
- Projects already using Codex
- Tasks benefiting from Codex's reasoning effort system

Choose Claude Code agents for:

- Pure Claude model access
- Extended thinking capabilities
- Tighter Claude ecosystem integration

## Related Configuration

- [Claude Code Agents](claude-code-agents.md) - Claude Agent SDK integration
- [ACP Agents](acp-agents.md) - ACP protocol integration
- [Toolsets](../toolsets/index.md) - Tool collections for agents
- [Responses](../responses.md) - Structured output types
