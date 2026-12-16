---
sync:
  agent: doc_sync_agent
  dependencies:
    - src/agentpool_config/nodes.py
title: Agent
description: Agent configuration options
icon: material/robot
---

Individual agent configurations define the behavior, capabilities, and settings for each agent in your manifest. Each agent entry in the `agents` dictionary represents a complete agent setup.

## Overview

Agent configuration includes:

- **Model settings**: LLM provider and model selection
- **System prompts**: Define agent behavior and personality
- **Tools and toolsets**: Capabilities available to the agent
- **Knowledge sources**: Context and information access
- **Output types**: Structured response definitions
- **Workers**: Sub-agents for delegation
- **Connections**: Message routing to other nodes
- **MCP servers**: Model Context Protocol integrations
- **Triggers**: Event-based activation

## Configuration Reference

/// mknodes
{{ "agentpool.models.agents.NativeAgentConfig" | schema_to_markdown(display_mode="yaml", header_style="pymdownx", as_listitem=False) }}
///

## Example

```yaml
agents:
  web_assistant:                     # Name of the agent
    description: "Helps with web tasks"
    model: openai:gpt-5-mini         # Model to use (string or model config)
    tools:
      - type: import
        import_path: webbrowser.open
        name: open_browser
        description: "Opens URLs in browser"
    system_prompt:
      - "You are a web assistant."
      - "Use open_browser to open URLs."
    retries: 2                       # Retries for failed tool calls / validations
```

To share settings between agents, use [`INHERIT`](../inheritance.md) or
[model variants](../model.md).

## pydantic-ai capabilities

`capabilities` adds [pydantic-ai capabilities](https://pydantic.dev/docs/ai/capabilities/) to
the agent's runs, written in the format of pydantic-ai's
[agent spec](https://pydantic.dev/docs/ai/agent-spec/): `Name`, `{Name: argument}` or
`{Name: {keyword: value}}`. A `capabilities` list from the pydantic-ai or
[pydantic-ai-harness](https://pydantic.dev/docs/ai/harness/) docs can be copied as it is.

```yaml
agents:
  coder:
    type: native
    model: openai:gpt-5-mini
    capabilities:
      - Thinking: high                 # name with one argument
      - WebFetch                       # name only
      - LocalWorkspace:                # name with keyword arguments
          working_dir: .
          read_only: true
      - AuditLog: {path: audit.jsonl}  # an own class, see capability_types
    capability_types:
      AuditLog: my_package.capabilities:AuditLog
```

A name resolves to, in this order: a class in `capability_types` (name: `module:Class`), a
capability an installed package registers in the `pydantic_ai.capabilities` entry point group,
one of pydantic-ai's own, or one of pydantic-ai-harness. The harness is not a dependency of
agentpool: install the release matching your pydantic-ai yourself
(`uv pip install pydantic-ai-harness`; it pins pydantic-ai exactly). Its capabilities then work
by name, such as `- FileSystem`, `- Shell` and `- Permissions: auto` next to a
`- LocalWorkspace: .`. An unknown name fails when the config is loaded; wrong arguments, or a
class that fails to import, fail when the agent is created.

Tool calls a capability holds for approval (such as those `Permissions` asks about) go to the
agent's input provider like the calls of agentpool's own tools. Tools that capabilities add
(`FileSystem`, `Shell`, ...) are not agentpool tools: they work in the capability's workspace
(`LocalWorkspace`), not the agent's execution environment, and tool hooks don't run for them.

These are not the agent's `AgentCapabilities`, which describe what an agent type supports.

## Field Reference

/// mknodes
{{ "agentpool.models.agents.NativeAgentConfig" | config_fields_table(exclude=["name"]) }}
///

## Related Configuration

- [Model Configuration](../model.md) - Configure LLM providers
- [Tools](../tools.md) and [Toolsets](../toolsets/index.md) - Capabilities of the agent
- [System Prompts](../prompts.md) - Define agent behavior
- [Workers](../toolsets/workers.md) - Sub-agent delegation
- [Connections](../connections.md) - Message routing
- [MCP Servers](../mcp.md) - MCP integration
- [Session](../session.md) - Loading earlier conversations
- [Execution Environments](../execution-environments.md) - Where the agent's tools run
