# Backlog

Open work, roughly in order. Design documents are linked where one exists.

## Core

- **`Turn` as the unit of results and storage**: `ChatMessage` a plain conversation entry,
  the run's exchange and usage on `Turn`, `AgentResponse` / `TeamResponse` replaced by
  `Turn`, storage keeping turns. Plan in four steps: `docs/proposals/turn-as-unit.md`.

## Servers

- **Open WebUI against `serve-api`.** The OpenAI Python SDK works end to end (responses,
  `previous_response_id`, streaming, client tools, Chat Completions, models); Open WebUI's
  Open Responses connection (experimental there) and its Chat Completions connection are
  untested. Run it in Docker against `serve-api`, check conversations, tool call display
  (`agentpool:tool_call` vs `mcp_call`) and model selection.
- **Session tools for external agents.** `SessionEnvironment.providers` (a session's own
  tools) only reach native agents: the tool bridge registers one tool list per agent. Serve a
  session's own tools on its route, so external agents (Claude Code, Codex, ACP) see them:
  then `serve-api` client function tools work for them (now HTTP 400), and so do an ACP
  client's MCP servers in Claude Code / Codex sessions.
- **`serve_toolsets` for `serve-mcp`** (idea). The MCP server publishes agents
  (`serve_nodes`), prompts, skills and events, but not configured toolsets as plain MCP tools
  without an agent in between. An option like `serve_toolsets: [...]` on `MCPPoolServerConfig`
  would cover what the archived mcp-server-llmling did (a YAML-declared MCP server: OpenAPI,
  entry-point and import-path tools), built on the toolset providers agentpool already has.
- **`agentpool serve`**: several servers (OpenCode, ACP over WebSocket, Open Responses) from
  one process and pool, on `AggregatingServer`; one secret for all; then the Docker image's
  default command. Check first whether ACP's network transport (aclientp) fits its
  start/stop.
- **Native agents' session instructions with `on_change='append'`.** They rewrite their
  instructions when they change between turns (a prompt cache miss for the rest of the
  conversation); pydantic-ai's `system_prompt(on_change='append')` keeps the cached prefix.
  Changes where the instructions land for all three servers (a `<pyai:context>` element
  instead of the request's instructions; the OpenCode server's tests check the latter).

## Packaging

- **Avoidable manifest imports** (phase 1 of `docs/proposals/slim-package.md`): aclientp via
  `native_agent.helpers` → `acp_utils`, codexed field types in `codex_agents.py`,
  logfire/otel in `manifest.py`, bashlex / mcp types.
- **`agentpool-slim`** with a batteries-included `agentpool` (same proposal, later phases).
- **Python 3.15 minimum** once 3.15 is out and all extras install (lazy imports:
  `import agentpool` 0.17 s instead of 5.3 s).
- **Intel Mac binary**: blocked by cryptography (51+) and tree-sitter-language-pack shipping
  no darwin-x86_64 wheels.

## Housekeeping

- Delete the `docler` / `docler-api` container images once docler is archived.
