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
[OpenAI API server](openai-api-server.md) on port 8000 with the config at
`/config/agentpool.yml`:

```bash
docker run -p 8000:8000 \
  -e AGENTPOOL_API_KEY=change-me \
  -e OPENAI_API_KEY=sk-... \
  -v ./agentpool.yml:/config/agentpool.yml:ro \
  -v ./project:/workspace \
  ghcr.io/phil65/agentpool/agentpool
```

| Path / variable | Purpose |
|---|---|
| `/config/agentpool.yml` | The agent configuration (mount it read-only) |
| `/workspace` | Working directory, where agents read and write files |
| `AGENTPOOL_API_KEY` | Bearer token clients must send. Required: the server refuses to listen on `0.0.0.0` without one |
| Model provider keys | `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, ... as the configured models need |

The image runs as an unprivileged user (uid 1000); history goes to
`/home/agentpool/.local/share/agentpool` (mount a volume there to keep it).

## Docker Compose

The repository's `compose.yml` runs the same setup from an `agentpool.yml` and a `.env` file
next to it:

```bash
docker compose up
```

## Other servers

Pass the command after the image name. Always bind to `0.0.0.0` inside the container:

```bash
# OpenCode server (set a password: this server doesn't require one on its own)
docker run -p 4096:4096 -e OPENCODE_PASSWORD=change-me \
  -v ./agentpool.yml:/config/agentpool.yml:ro ghcr.io/phil65/agentpool/agentpool \
  serve-opencode /config/agentpool.yml --host 0.0.0.0 --port 4096

# MCP server over streamable HTTP (set `auth` in the config, see the MCP server page)
docker run -p 8001:8001 -v ./agentpool.yml:/config/agentpool.yml:ro \
  ghcr.io/phil65/agentpool/agentpool \
  serve-mcp /config/agentpool.yml --transport streamable-http --host 0.0.0.0 --port 8001
```

The ACP server talks over stdio, so it runs with `docker run -i` and no port.

## Building with extras

The published image contains AgentPool's core dependencies. Optional features are extras
(`[project.optional-dependencies]` in `pyproject.toml`), passed as a build argument:

```bash
docker build --build-arg EXTRAS="coding mcp-discovery" -t agentpool .
```
