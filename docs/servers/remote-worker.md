---
title: Remote Worker
description: serve-acp on another machine, as a coding agent you start, leave and come back to
icon: material/server-network-outline
---

# Remote Worker

`agentpool serve-acp` over WebSocket on a server makes a coding agent that runs off your
laptop: you start a task, close the lid, and later reconnect from anywhere to see where it
is. The pieces are in
[`distribution/remote-worker/`](https://github.com/phil65/agentpool/tree/main/distribution/remote-worker).

```mermaid
graph LR
    Laptop["acptui / scripts<br/>(laptop)"] <-->|"ACP over WebSocket<br/>Bearer token"| Server["agentpool serve-acp<br/>(server, user agent)"]
    Server --> CC["Claude Code<br/>per session"]
    CC --> WT["git worktrees<br/>~/work"]
    Laptop -.->|"SSH: worktrees,<br/>push / fetch"| WT
```

## Why it survives a closed laptop

Sessions belong to the server, not to the connection (ACP v2 allows both): when a client
disconnects, its sessions are detached and a running turn goes on. A client that comes back
with `session/resume` and `replayFrom` gets the stored history, what the running turn did
meanwhile, the current state, then the live updates. A permission request that comes up
while nobody is connected waits for the next client (refused after
`--detached-request-timeout`, 24 h by default); a session nobody is connected to is closed after `--detached-session-timeout` (30 min) once it
is idle, and stays resumable from storage. See [ACP Server](acp-server.md#detached-sessions).

Over stdio this changes nothing in practice: the server process ends with its client.

## Server setup

On a Linux server reachable from your machines (a VPN such as Tailscale keeps the port off
the internet):

1. A user of its own, without sudo or access to anything else on the box (the agent runs
   its tools as this user):

    ```bash
    useradd -m -s /bin/bash agent
    ```

2. As `agent`: [uv](https://docs.astral.sh/uv/), the Claude Code CLI and agentpool, pinned:

    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    curl -fsSL https://claude.ai/install.sh | bash
    uv tool install --python 3.14 agentpool==<version>
    ```

    Add the toolchains your projects' checks need (e.g. bun and a current Node for
    JavaScript projects).

3. The agents: `~agent/.config/agentpool/acp.yml`
   ([`acp.yml`](https://github.com/phil65/agentpool/blob/main/distribution/remote-worker/acp.yml)):

    ```yaml
    default_agent: claude
    agents:
      claude:
        type: claude_code
        model: opus
        use_subscription: true
      claude-auto:
        type: claude_code
        model: opus
        use_subscription: true
        permission_mode: bypassPermissions
    ```

4. The secrets: `~agent/.config/agentpool/acp.env`, mode 600
   ([`acp.env.example`](https://github.com/phil65/agentpool/blob/main/distribution/remote-worker/acp.env.example)):
   `AGENTPOOL_ACP_TOKEN` (a random token clients send as `Authorization: Bearer <token>`)
   and `CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token` on a machine with a browser).
   No `ANTHROPIC_API_KEY` there, or Claude Code bills the API instead of the subscription.

5. The service
   ([`agentpool-acp.service`](https://github.com/phil65/agentpool/blob/main/distribution/remote-worker/agentpool-acp.service)),
   bound to the address clients reach (not `0.0.0.0`), with a memory cap if the machine
   does other work:

    ```bash
    systemctl daemon-reload && systemctl enable --now agentpool-acp
    journalctl -u agentpool-acp -f
    ```

6. Worktrees: [`agent-worktree`](https://github.com/phil65/agentpool/blob/main/distribution/remote-worker/agent-worktree)
   in `~agent/.local/bin`. `agent-worktree <repo>` makes a fresh detached worktree of the
   repo's main in `~agent/work` and prints its path; `agent-worktree rm <dir>` removes it.
   Public repos are cloned from GitHub (`AGENT_WORKTREE_GITHUB=<user>` in
   `~agent/.config/agent-worktree.env`); private ones are pushed from the client into
   `~agent/repos/<repo>.git` first, so the server needs no Git credentials. The agent commits
   there; you fetch the commits over SSH, review and push from your machine.

7. MCP servers the remote tasks need: in `agent`'s Claude Code user scope
   (`claude mcp add --scope user …`), with keys of their own, read from `acp.env` instead of
   typed into a shell. An agent with `bypassPermissions` calls any of their tools without
   asking, so add only what the tasks need. Servers specific to one project belong in its
   `.mcp.json`; they come with every worktree.

## Clients

Each session works in a directory on the server; with `connect`, acptui (0.11 or later)
passes `--cwd` on as a server path:

```bash
acptui --cwd /home/agent/work/myrepo-1a2b3c connect ws://<server>:8765 \
  -H 'Authorization: Bearer ${TOKEN}'   # acptui expands ${TOKEN} itself
acptui --cwd /home/agent/work/myrepo-1a2b3c connect ws://<server>:8765 \
  -H 'Authorization: Bearer ${TOKEN}' --resume <session-id>
```

[`cloud-agent`](https://github.com/phil65/agentpool/blob/main/distribution/remote-worker/cloud-agent)
wraps the round trip (settings in `~/.config/cloud-agent.env`, see
[`cloud-agent.env.example`](https://github.com/phil65/agentpool/blob/main/distribution/remote-worker/cloud-agent.env.example)):

```bash
cloud-agent myrepo              # push origin/main if checked out locally, new worktree, acptui there
cloud-agent ls                  # worktrees on the server, with their last commit
cloud-agent fetch <server dir>  # the agent's commits into the local repo (FETCH_HEAD)
cloud-agent rm <server dir>
```

Programs drive it the same way: any ACP v2 client (e.g. `aclientp`) connects, creates a
session with the worktree as `cwd`, sends a prompt and waits for the `idle` state; if the
connection drops, `session/resume` with `replayFrom` picks the turn up again.
