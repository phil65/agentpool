---
title: Events & Triggers
description: Event system and handlers
icon: material/broadcast
---

Events allow agents to respond to external changes and automate actions based on various triggers.
AgentPool supports different types of triggers that can activate agents automatically.

- File system changes
- Schedules
- Your own Python functions
- Events of MCP servers (mail, webhooks, code forges, ...)
- Events of connections between agents (a message forwarded, a queue filled, ...)

## Basic Concepts

Events flow through the system in this order:

1. An event source detects a change (a trigger in an agent's or team's `triggers:`)
2. The event becomes a prompt (its `to_prompt()`), and the node the trigger belongs to runs it
3. Optional: the node's response flows on through its connections

## Event Types

### File Watch Events

Monitor file system changes and trigger agent actions:

```yaml
agents:
  code_monitor:
    model: openai:gpt-5-mini
    triggers:
      - type: "file"
        name: "python_watcher"        # Unique identifier
        enabled: true                 # Can be disabled without removal
        paths: ["src"]                # Files or directories (no glob patterns)
        extensions: [".py"]           # Optional file type filter
        ignore_paths: ["src/generated"]  # Optional; .git, __pycache__ etc. never count
        recursive: true               # Watch subdirectories
        debounce: 1600                # How long changes are collected (ms)
        prompt: "Review the change of {{ event.path }}"  # Optional template
```

### Schedules

```yaml
agents:
  reporter:
    model: openai:gpt-5-mini
    triggers:
      - type: time
        name: weekday_report
        schedule: "0 9 * * 1-5"
        timezone: Europe/Berlin       # Default: the system's
        prompt: "Write the weekday report"
```

A run that was due while the machine slept comes after waking up, once; `skip_missed: true`
leaves it out.

### Functions

Anything you can check in Python, without a server for it:

```yaml
agents:
  admin:
    model: openai:gpt-5-mini
    triggers:
      - type: function
        name: disk
        function: my_package.checks:disk_almost_full
        arguments: {threshold: 0.9}
        interval: 300                 # Seconds (or "PT5M") between calls
        prompt: "The disk is {{ event.data }} full. Find out what grew."  # Optional
```

```python
import shutil


def disk_almost_full(threshold: float) -> str | None:
    usage = shutil.disk_usage("/")
    used = usage.used / usage.total
    return f"{used:.0%}" if used > threshold else None  # None or False: nothing happened
```

The function may be sync (it runs in a thread) or async. An async generator is the other form:
each item it yields is an event, and it needs no `interval`:

```python
async def new_orders() -> AsyncIterator[str]:
    async with connect("wss://shop.example.com/orders") as socket:
        async for message in socket:
            yield message
```

An error is logged, and the function called again after `interval`; a generator without one
is over then.

### Mail, Webhooks and Everything Else

Events from outside come from MCP servers: see [MCP Event Triggers](#mcp-event-triggers). For
webhooks a small server of our own is planned
([#110](https://github.com/phil65/agentpool/issues/110)).

## Event Configuration

### Common Properties

All trigger types share these base properties:

```yaml
triggers:
  - type: time
    name: "my_trigger"               # Unique identifier
    enabled: true                    # Whether trigger is active
    session: target                  # Session policy (see below)
    schedule: "0 9 * * 1-5"
    prompt: "Write the weekday report"
```

The full list of trigger types and their options is in
[Event Sources](../configuration/event-sources.md).

### Multiple Triggers

Agents can have multiple triggers of different types:

```yaml
agents:
  project_assistant:
    model: openai:gpt-5-mini
    triggers:
      # Watch for code changes
      - type: "file"
        name: "code_watcher"
        paths: ["src"]
        extensions: [".py"]

      # Daily review
      - type: "time"
        name: "daily_review"
        schedule: "0 18 * * *"
        prompt: "Review today's changes"
```

## Event Handling

### In Configuration

Configure how agents handle events through system prompts:

```yaml
agents:
  file_monitor:
    model: openai:gpt-5-mini
    system_prompt: |
        You monitor file changes and analyze their impact.
        When receiving file change events:
        1. Check file type and content
        2. Assess impact of changes
        3. Recommend actions if needed
    triggers:
      - type: "file"
        name: "config_watch"
        paths: ["config"]
        extensions: [".yml"]
```

## Where Triggers Run

A pool runs the triggers of all its agents and teams: their sources start once the nodes are
up, and stop before they shut down. An agent used without a pool runs its own triggers while
it is entered (`async with agent:`).

### Trigger Sessions

By default an event runs in the node's own session. A trigger can pick another:

```yaml
agents:
  monitor:
    model: openai:gpt-6-luna
    triggers:
      - type: time
        name: daily_report
        schedule: "0 9 * * *"
        prompt: "Write the daily report"
        session: per_event   # target (default) | standing | per_event
```

- `target`: the node's own session.
- `standing`: one session for the trigger, kept and resumed (`trigger/<node>/<trigger>`).
- `per_event`: a new session for every event.

Other than `target` only for agents: a team runs its members in sessions of its own.

### Connection Triggers

A `connection` trigger has no source of its own. It fires on events of the pool's connections,
and runs its node in the background (the routing that caused the event doesn't wait for it):

```yaml
agents:
  writer:
    model: openai:gpt-6-luna
    connections:
      - type: node
        name: reviewer
  reviewer:
    model: openai:gpt-6-luna
  auditor:
    model: openai:gpt-6-luna
    triggers:
      - type: connection
        name: on_forward
        source: writer           # only connections from this node (optional)
        target: reviewer         # only connections to this node (optional)
        event: message_forwarded # message_received, message_processed, queue_filled, queue_triggered
        condition:               # optional
          type: content
          words: ["urgent"]
```

### MCP Event Triggers

An `mcp_event` trigger subscribes to events an MCP server publishes through the MCP Events
extension ([SEP-3415](https://github.com/modelcontextprotocol/modelcontextprotocol/pull/3415),
experimental), and runs its node on each:

```yaml
agents:
  triager:
    model: openai:gpt-6-luna
    mcp_servers:
      - type: streamable-http
        name: incidents
        url: https://incidents.example.com/mcp
        events: true               # opt into the server's events
    triggers:
      - type: mcp_event
        name: new_incidents
        server: incidents          # one of the node's or the pool's MCP servers
        event: incident.triggered  # as the server lists it
        arguments: {service: checkout}
        prompt: "New incident: {{ event.data.title }}"
        session: per_event
```

- The server has to offer the event, and `arguments` must match its input schema: both are
  checked when the trigger starts.
- `delivery: auto` (default) uses push when the server offers it, else poll (`push`, `poll`).
- `resume: true` (default) keeps the position after each handled event (in the agentpool data
  directory), so a restart first delivers what arrived meanwhile. An event whose run a stop cut
  short is delivered again. With `resume: false` a subscription starts from now.
- Without `prompt`, the prompt is the event's name and data, in an `<event-data>` block.
- Event data is untrusted, like a tool result (SEP-3415): every prompt starts with a line that
  says so. Keep templates to the fields you need, and let the agent fetch more with tools.

### Callbacks for One Connection

In Python, a connection (`Talk`) calls back on its own events:

```python
talk = writer.connect_to(reviewer)

def on_forward(event: ConnectionEventData) -> None:
    print(f"{event.connection_name}: {event.message.content}")

talk.on_event("message_forwarded", on_forward)
```

## CLI Usage

Run agents in event-watching mode to handle events:

```bash
# Start watching with default configuration
agentpool watch agents.yml

# With debug logging (a global option)
agentpool --log-level debug watch agents.yml
```

The agents will:

1. Start monitoring configured event sources
2. Handle events based on their configuration
3. Run until interrupted (Ctrl+C)

## Event Data

What a `prompt` template sees as `event`. Every event has `source` (the trigger's name) and
`timestamp`, and:

| Trigger | Fields | Prompt without a template |
|---|---|---|
| `file` | `path`, `type` (`added`, `modified`, `deleted`) | `File modified: src/app.py` |
| `function` | `data`: the function's result | the result as text |
| `mcp_event` | `name`, `data`, ... as the server sent it | name and data, in an `<event-data>` block |

A schedule's `prompt` is plain text.

## Common Patterns

### Code Review Automation

```yaml
agents:
  code_reviewer:
    model: openai:gpt-5-mini
    triggers:
      - type: "file"
        name: "pr_watch"
        paths: ["src"]
        extensions: [".py"]
    system_prompt: "You review Python code changes and provide feedback."
```

### Configuration Monitor

```yaml
agents:
  config_monitor:
    model: openai:gpt-5-mini
    triggers:
      - type: "file"
        name: "config_watch"
        paths: ["config"]
        debounce: 5000  # 5 second delay
```
