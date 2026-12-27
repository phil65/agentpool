---
sync:
  agent: doc_sync_agent
  dependencies:
    - src/agentpool_config/storage.py
title: Storage 
description: Database and storage setup
icon: material/database
---

The storage configuration defines how agent interactions, messages, and tool usage are logged. It's defined at the root level of the manifest.

## Providers

/// mknodes
{{ "agentpool_config.storage.StorageProviderConfig" | config_union_table }}
///

Besides AgentPool's own SQL and file storage, providers read and write the native session
stores of Claude Code, Codex, OpenCode, Zed, T3 Code, Google Antigravity and ACP agents, so their
conversations show up as AgentPool sessions.

The `codex`, `opencode` and `zed` providers are read-only and need none of these tools running:
they read their files with [tracestore](https://github.com/phil65/tracestore). A Codex thread or
an OpenCode session is read as the tool shows it: also what was said before a compaction, but not
what was rolled back or reverted.

The `antigravity` provider is read-only and needs neither a running app nor the Antigravity
SDK: it lists the conversations of the desktop app and the `agy` CLI from their index
(`conversation_summaries.db` under `~/.gemini/antigravity` and `~/.gemini/antigravity-cli`) and
reads messages, token usage and text from the transcripts Antigravity writes for each
conversation. A conversation without a transcript (one without steps, or of an old version) is
listed without messages.

## Configuration Reference

/// mknodes
{{ "agentpool_config.storage.StorageConfig" | schema_to_markdown(display_mode="yaml", header_style="pymdownx", as_listitem=False, wrapped_in="storage", header_level=3) }}
///

/// mknodes
{{ "agentpool_config.storage.StorageProviderConfig" | union_to_markdown(display_mode="yaml", header_style="pymdownx", header_level=3, wrapped_in="providers") }}
///

## Overview

Storage providers define how agent interactions, messages, and tool usage are persisted. The system supports multiple providers, from SQL databases and structured files to the session stores of other agents.

Key features:

- **Multiple Providers**: Use multiple storage backends simultaneously
- **Agent Filtering**: Control which agents are logged per provider
- **Flexible Logging**: Configure what gets logged (messages, conversations, commands, context)
- **Provider Selection**: Automatic or explicit provider selection for queries

## Usage Example

```yaml title="agents.yml"
--8<-- "docs/configuration/storage_example.yml"
```

## Configuration Notes

- Multiple providers can be used simultaneously
- Agent filtering works at both global and provider levels
- Provider flags are combined with global flags using AND logic
- SQL provider is recommended for production use
- Memory provider is useful for testing
- File storage writes YAML or JSON (format from the file extension)
