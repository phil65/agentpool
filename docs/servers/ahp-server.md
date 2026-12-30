---
title: AHP Server
description: Agent Host Protocol server, several clients on the same sessions
icon: material/monitor-multiple
---

# AHP Server

The AHP server speaks the [Agent Host Protocol](https://microsoft.github.io/agent-host-protocol/)
(Microsoft, spec 1.1.0). A session belongs to the server, and any number of clients can follow
and steer it at once. They all see the same state, any of them can approve a tool call, and a
turn goes on when none is connected.

## Quick Start

```bash
# Start the AHP server
agentpool serve-ahp config.yml

# Reachable from other machines: a token is required
agentpool serve-ahp config.yml --host 0.0.0.0 --token secret
```

It listens on `ws://127.0.0.1:8770`. See [`serve-ahp`](../cli/serve-ahp.md) for all CLI options.

## Connecting Clients

VS Code connects to remote agent hosts from its settings:

```json
{
  "chat.remoteAgentHosts": [
    { "name": "AgentPool", "address": "127.0.0.1:8770", "connectionToken": "secret" }
  ]
}
```

!!! note
    The server is tested with Microsoft's TypeScript client
    ([`@microsoft/agent-host-protocol`](https://www.npmjs.com/package/@microsoft/agent-host-protocol)).
    It was built with VS Code in mind, but has not been tried with it yet. VS Code opens a
    terminal for each session and shows an error for it, as the server has no terminals.

Any other client connects with a WebSocket, on any path. AHP versions 1.x and 0.9.x are accepted.

## Access

- The token goes in the `Authorization: Bearer <token>` header, or in the URL (`?tkn=<token>`)
  for clients that can't set headers. `AGENTPOOL_AHP_TOKEN` sets it, too. The server keeps the
  URL's token out of its log.
- Without a token the server only listens on a loopback host.
- Web pages can't connect, unless `--allow-origin https://ahp.example` names their origin.

Whoever can connect can have the agents do anything they are able to do.

## What Clients See

| AgentPool | AHP |
|-----------|-----|
| Agent | Provider. Its ID is the agent's name as a URI scheme (`My_Agent` is `my-agent`) |
| Models, reasoning effort | The provider's models, with the effort as an option of each |
| Other agent settings, e.g. tool confirmation | Settings of the session |
| Session | Session with one chat. Sessions of other servers of the same storage are listed, too |
| Tool confirmation | Tool call that waits, with the same choices as elsewhere (once, for the session, ...) |
| Question of an agent or MCP server | Input request |
| Message to a running turn | Steering message: the turn ends there and goes on as a new one |
| Edited files | Links to their content before and after |

Files can be read in the server's working directory and in the directories of open sessions;
directories can also be listed in the home directory.

## Not Supported Yet

- Teams, and chats of subagents
- Terminals, changesets, automations and searches
- Several chats per session, forking and truncating a chat
- Tools that clients bring along, and editing the input of a tool call before approving it
