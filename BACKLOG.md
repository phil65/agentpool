# Backlog

Open work, roughly in order. Design documents are linked where one exists.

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
- **Open Responses WebSocket transport** (`response.create` at `/v1/responses`, same events).
  The compliance suite's 7 WebSocket tests (`scripts/open_responses_compliance.py` runs only
  the HTTP ones). Turns already outlive requests (`live_turns`), so a connection can stream
  several. Design: `docs/proposals/open-responses-server.md`.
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

## Tests

- **Flaky** `tests/agents/acp_agent/test_set_mode_and_startup.py::test_a_failed_start_stops_the_process`
  under load: a race between `initialize` and the process exiting
  (`ConnectionError: Connection closed: remote end sent EOF`).
- **Flaky** `tests/servers/opencode_v2_server/test_sessions.py::test_interrupt_while_waiting_for_permission`:
  failed once in a full run under load (2026-12-06), passed in every rerun since; the
  hook's short summary had no traceback.

## Housekeeping

- Delete the `docler` / `docler-api` container images once docler is archived.
