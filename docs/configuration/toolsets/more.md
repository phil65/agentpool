---
title: More Toolsets
description: Plan, debug, events, MCP discovery, cron and aggregating toolsets
icon: material/toolbox-outline
---

# More Toolsets

Smaller toolsets without a page of their own.

```yaml
agents:
  assistant:
    model: openai:gpt-5-mini
    tools:
      - type: plan  # keep a plan / todo list
      - type: debug  # inspect the agent, the pool and the logs at runtime
      - type: events  # publish_event(topic, data): served by serve-mcp as pool.event
      - type: mcp_discovery  # find and use MCP servers from the registry (extra: mcp-discovery)
        blocked_servers: ["some-server"]
      - type: cron  # schedule jobs at runtime (extra: bot)
      - type: aggregating  # several toolsets as one, optionally in code mode
        tool_mode: codemode
        toolsets:
          - type: file_access
          - type: process_management
```

## Cron

`type: cron` gives the agent `cron_add`, `cron_list` and `cron_remove`: it schedules prompts
for itself, once (`at`, an ISO 8601 time; without an offset it is read in `tz`, else UTC), at
an interval (`every_seconds`) or by a cron expression (`cron_expr`, read in `tz`, UTC by
default).

- The jobs belong to the agent the toolset is configured on, of any agent type. They start
  with the agent and stop with it. Each agent keeps its own store file
  (`<user data dir>/agentpool/cron/<agent>.json`); a `store_path` shared by several agents
  (`{agent}` is replaced by the agent's name) keeps their jobs apart, each runs only its own.
- Several processes can run an agent with one store file (two editor windows, say): each keeps
  the jobs that the others added, but runs only those that were there when it started and its
  own. A job that several of them know runs in one of them each time. If that process stops or
  crashes meanwhile, another one or the next start runs the job again (after a crash two
  minutes later). In doubt a job runs twice rather than not at all: when the store file can't
  be locked or written, or the machine slept during a run.
- A job runs in a standing session of its own, `cron/<agent>/<job id>`: its runs share a
  history (in the pool's storage), apart from the agent's other conversations.
- A job scheduled from a chat of the [chat server](../../servers/chat-server.md) sends its
  results to that chat. If it ran in a process without the chat (an editor), or sending failed,
  the last result waits in the store file until `serve-chat` delivers it.
- A one-shot job whose time passed while the agent wasn't running runs when it starts, and so
  does a job that was interrupted; recurring jobs skip missed runs. Times are stored in UTC.
- Store files are written atomically and after every job run, so a stop in the middle of a
  batch doesn't run the finished jobs again. A store file that can't be read is moved aside
  (`<name>.unreadable-<time>`) instead of being overwritten.

## Configuration Reference

/// mknodes
{{ "agentpool_config.toolsets.PlanToolsetConfig" | schema_to_markdown(display_mode="yaml", header_style="pymdownx", wrapped_in="tools", header_level=3) }}
///

/// mknodes
{{ "agentpool_config.toolsets.DebugToolsetConfig" | schema_to_markdown(display_mode="yaml", header_style="pymdownx", wrapped_in="tools", header_level=3) }}
///

/// mknodes
{{ "agentpool_config.toolsets.EventsToolsetConfig" | schema_to_markdown(display_mode="yaml", header_style="pymdownx", wrapped_in="tools", header_level=3) }}
///

/// mknodes
{{ "agentpool_config.toolsets.MCPDiscoveryToolsetConfig" | schema_to_markdown(display_mode="yaml", header_style="pymdownx", wrapped_in="tools", header_level=3) }}
///

/// mknodes
{{ "agentpool_config.toolsets.CronToolsetConfig" | schema_to_markdown(display_mode="yaml", header_style="pymdownx", wrapped_in="tools", header_level=3) }}
///

/// mknodes
{{ "agentpool_config.toolsets.AggregatingToolsetConfig" | schema_to_markdown(display_mode="yaml", header_style="pymdownx", wrapped_in="tools", header_level=3) }}
///
