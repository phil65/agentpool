---
title: Docker
description: Run AgentPool servers in a container
icon: material/docker
---

# Docker

Every release publishes a multi-arch image (`linux/amd64`, `linux/arm64`):

```
ghcr.io/phil65/agentpool/agentpool:latest      # or a version, e.g. :2.21.0
```

The image runs any `agentpool` command. By default it starts the
[OpenCode server](opencode-server.md) on port 4096 with the config at `/config/agentpool.yml`:

```bash
docker run -p 4096:4096 \
  -e OPENCODE_PASSWORD=change-me \
  -e OPENAI_API_KEY=sk-... \
  -v ./agentpool.yml:/config/agentpool.yml:ro \
  -v ./project:/workspace \
  ghcr.io/phil65/agentpool/agentpool

opencode --server http://localhost:4096
```

| Path / variable | Purpose |
|---|---|
| `/config/agentpool.yml` | The agent configuration (mount it read-only) |
| `/workspace` | Working directory, where agents read and write files |
| `OPENCODE_PASSWORD` | Basic auth password (username `opencode`). Required: the server refuses to listen on `0.0.0.0` without one |
| Model provider keys | `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, ... as the configured models need |

The image runs as an unprivileged user (uid 1000); history goes to
`/home/agentpool/.local/share/agentpool` (mount a volume there to keep it).

## Docker Compose

The repository's `compose.yml` runs the same setup from an `agentpool.yml` and a `.env` file
next to it:

```bash
docker compose up
```

## ACP

### From an editor (stdio)

An editor starts ACP agents as a subprocess and talks to them over stdio, so it can start the
container itself, with `-i` and no port. The agents' tools then run in the container, not on
your machine. The editor sends the project's absolute path, so mount the project at that same
path. In Zed's `settings.json`:

```json
{
  "agent_servers": {
    "AgentPool (Docker)": {
      "command": "docker",
      "args": [
        "run", "-i", "--rm",
        "-e", "OPENAI_API_KEY",
        "-v", "/home/you/agentpool.yml:/config/agentpool.yml:ro",
        "-v", "/home/you/project:/home/you/project",
        "-w", "/home/you/project",
        "ghcr.io/phil65/agentpool/agentpool",
        "serve-acp", "/config/agentpool.yml"
      ],
      "env": {
        "OPENAI_API_KEY": "sk-..."
      }
    }
  }
}
```

### As a server (WebSocket or HTTP)

For clients that connect to a running ACP server, a token is required on `0.0.0.0`:

```bash
docker run -p 8765:8765 -e AGENTPOOL_ACP_TOKEN=change-me \
  -v ./agentpool.yml:/config/agentpool.yml:ro ghcr.io/phil65/agentpool/agentpool \
  serve-acp /config/agentpool.yml --transport websocket --host 0.0.0.0 --port 8765
```

## Other servers

Pass the command after the image name. Inside the container, bind to `0.0.0.0`:

```bash
# OpenAI-compatible API (clients send AGENTPOOL_API_KEY as a bearer token)
docker run -p 8000:8000 -e AGENTPOOL_API_KEY=change-me \
  -v ./agentpool.yml:/config/agentpool.yml:ro ghcr.io/phil65/agentpool/agentpool \
  serve-api /config/agentpool.yml --host 0.0.0.0 --port 8000

# MCP server over streamable HTTP (set `auth` in the config, see the MCP server page)
docker run -p 8001:8001 -v ./agentpool.yml:/config/agentpool.yml:ro \
  ghcr.io/phil65/agentpool/agentpool \
  serve-mcp /config/agentpool.yml --transport streamable-http --host 0.0.0.0 --port 8001
```

Each server checks its own secret:

| Server | Secret |
|---|---|
| `serve-opencode` | `OPENCODE_PASSWORD` (or `--password`) |
| `serve-acp` (websocket/http) | `AGENTPOOL_ACP_TOKEN` (or `--token`) |
| `serve-api` | `AGENTPOOL_API_KEY` (or `--api-key`) |
| `serve-mcp` (HTTP) | `auth` in the config |

## Building with extras

The published image contains AgentPool's core dependencies. Optional features are extras
(`[project.optional-dependencies]` in `pyproject.toml`), passed as a build argument:

```bash
docker build --build-arg EXTRAS="coding mcp-discovery" -t agentpool .
```
