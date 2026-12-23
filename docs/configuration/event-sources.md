---
sync:
  agent: doc_sync_agent
  dependencies:
    - src/agentpool_config/events.py
title: Event Sources
description: Event source configuration for triggering agent actions
icon: material/bell-alert
---

Triggers start an agent or team on events. They are listed in a node's `triggers:`; how they
run (sessions, prompts, restarts) is described in [Events & Triggers](../core-concepts/events.md).

## Overview

- **File** (`file`): files or directories change
- **Schedule** (`time`): a cron expression
- **Function** (`function`): your own Python function reports something
- **MCP event** (`mcp_event`): an MCP server publishes an event. This is the way in for
  everything outside: mail, webhooks, code forges, monitoring, ...
- **Connection** (`connection`): events of the connections between nodes

## Configuration Reference

### Event Sources

/// mknodes
{{ "agentpool_config.events.EventConfig" | union_to_markdown(display_mode="yaml", header_style="pymdownx") }}
///

### Connection Event Conditions

Connection events can be filtered using conditions:

/// mknodes
{{ "agentpool_config.events.ConnectionEventConditionType" | union_to_markdown(display_mode="yaml", header_style="pymdownx") }}
///

## Notes

- `paths` of a file trigger are files or directories, not glob patterns; they must exist. Narrow
  them with `extensions`, `ignore_paths` and `recursive: false`.
- Schedules use the system's time zone unless `timezone` is set, and follow daylight saving
  changes.
- There are no `webhook` and `email` triggers: use an MCP server that publishes these events
  (one for webhooks is planned: [#110](https://github.com/phil65/agentpool/issues/110)).
