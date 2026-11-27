---
title: Home
description: A brand new AI framework. Fully async. Excellently typed. MCP & ACP Integration. Human in the loop. Unique messaging features.
icon: material/robot-outline
weight: -10
hide:
  - navigation
---

**Connect all the agents!**

![AgentPool Architecture](./assets/agentpool-architecture.svg)

## Key Features

### 🔌 ACP Integration

First-class support for the Agent Client Protocol (ACP):

- Integrate directly into IDEs like Zed, VS Code, and others
- Wrap external agents (Claude Code, Goose, Codex, fast-agent) as nodes
- Unified node abstraction - ACP agents work like native agents
- Compose ACP agents into teams with native agents

![AgentPool ACP streaming flow](./assets/agentpool-streaming.svg)

### 📝 Easy Agent Configuration

AgentPool excels at static YAML-based agent configuration:

- Define agents with extreme detail in pure YAML (Pydantic-backed)
- Expansive JSON schema for IDE autocompletion and validation, backed by an extremely detailed schema.
- Multi-Agent setups with native as well as remote (ACP / AGUI) agents


### 🧩 Unified Node Architecture

Everything is a MessageNode - enabling seamless composition:

- **Native** PydanticAI agents with a large set of tools and toolsets
- **Claude Code**, **Codex**, **OpenCode V2**, **Antigravity** and **T3 Code** agents
- **ACP** and **AG-UI** agents (local or remote)
- Teams (parallel and sequential)
- All nodes share the same interface: run, stream, steer, delegate, serve

### 🌐 One Pool, Many Protocols

The same pool is served to IDEs and tools: ACP (Zed, Toad), OpenCode (TUI / desktop), MCP
(Claude Code, Cursor, other agents), AG-UI, the OpenAI API and the Vercel AI protocol.

### 💬 Sessions

Each conversation is a session: one agent serves many at once, delegation runs in child
sessions, and sessions are stored, resumed and forked.


## Dependencies

/// mknodes
{{ "agentpool"| MkDependencyTable }}
///

## License

MIT License - see [LICENSE](https://github.com/phil65/agentpool/blob/main/LICENSE) for details.

## Quick Start

### Basic Agent Configuration

```yaml
# agents.yml
agents:
  assistant:
    display_name: "Technical Assistant"
    model: openai:gpt-5-mini
    system_prompt: You are a helpful technical assistant.
    tools:
      - type: file_access
```

### Python Usage

```python
from agentpool import AgentPool

async def main():
    async with AgentPool("agents.yml") as pool:
        agent = pool.get_agent("assistant")
        response = await agent.run("What is Python?")
        print(response.content)

if __name__ == "__main__":
    import anyio
    anyio.run(main)
```
