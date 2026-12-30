# Backlog

Open work, roughly in order. Design documents are linked where one exists.

## Core

- **`Turn` as the unit of results and storage**: `ChatMessage` a plain conversation entry,
  the run's exchange and usage on `Turn`, `AgentResponse` / `TeamResponse` replaced by
  `Turn`, storage keeping turns. Plan in four steps: `docs/proposals/turn-as-unit.md`.
- **Agent delegation daemon & CLI/MCP API**: local daemon + `start`, `wait`, `reply`,
  `decide`, `status`, `events`, `cancel` with named YAML roles (`reviewer`, `builder`) so
  coding agents like Claude Code can delegate without blocking turns. Detached ACP sessions
  (`src/agentpool_server/acp_server/DETACHED_SESSIONS.md`) already cover the session
  lifecycle. Idea note: `docs/proposals/agent-delegation.md`.
- **Prompt commands (templates send, actions act)**: manifest `commands:`
  (`Manifest.get_command_configs()`) are parsed but never registered. Unify the three
  current behaviours (stage vs send-as-turn vs act): expand templates (`static`, `file`,
  MCP prompts, prompt hub) in one place before command splitting and send them as the turn;
  actions (`callable`, built-ins) run and show output; keep staging only as an explicit
  choice (or drop it). Open: whether manifest templates get OpenCode-style `agent`/`model`
  routing.
- **Session & runtime architecture follow-ups**:
  - Finish `AgentDefinition` (`extras` for Python callables/models, session-scoped
    definitions with promotion, `pinned` resume policy next to `follow_latest`) and split
    `AgentRuntime` from `BaseAgent`.
  - Stable IDs per model response (OpenCode V2 step IDs and ACP `messageId` still differ
    from stored message IDs).
  - Protocol-neutral transcript replacing `MessageReconstructor` + pydantic-ai
    `ModelMessage` reconstruction for external agents.
  - Cross-runtime agent switching within one session (fingerprint sync record + quoted
    catch-up, optional transcript synthesis for Claude Code / Codex).
  - `concurrent_sessions` for Antigravity (the last serialized agent), then retire
    `AgentBinder` / `BaseAgent.start_new_session()` and remaining `pending_context`
    stopgaps in `opencode_v2_server/runner.py`.
- **Questions that don't wait** (idea, 2026-12-30): `wait: false` for the `question` tool. The agent
  asks, goes on with a stated assumption, and gets the answer later. The owner thinks about a
  deeper integration first; contexter has the same idea for `ask_user`
  (`planning:ideas/2026-12-30-ask-user-without-waiting.md`).
  - The call returns "pending" with the assumption, which is required: a new `default` on
    `Question`, sent as the form property's `default` (standard MCP). Only for choices that are
    cheap to undo.
  - `ctx.handle_elicitation()` runs as a background task; the answer goes in through
    `agent.steer()` with the question and the assumption. If it equals the assumption, it is only
    recorded.
  - `handle_elicitation` marks the session as `awaiting_user`: not for these.
  - To check: an answer after the turn ended has to start a new one (`steer()` needs a runtime of
    the session), and whether ACP clients keep a form open after the turn.
  - MCP servers' own questions could go the same way when the server returns a task (tasks
    extension: `input_required`, answered with `tasks/update`).

## Claude Code and Codex agents

What both SDKs (clawd-code-sdk 1.13, codexed 1.14) offer and agentpool doesn't use yet, as of
agentpool 2.42.0 (2026-12-23).

- **Plan approval choices.** Approving Claude Code's plan (`ExitPlanMode`) always returns to the
  mode from before planning; the CLI and Zed also offer accept-edits, auto and bypass mode, and
  starting over with only the plan. Codex has no request at all: its plan is the turn's answer,
  and the client switches `collaboration_mode` back. Offer the choices through the same option
  list as the rules (a `setMode` update), and for Codex a follow-up question after a plan
  (`ThreadItemPlan`). Zed's: `clear-context-coordinator.ts` in claude-agent-acp.
- **Login for MCP servers that need it.** Claude Code reports `needs-auth`
  (`get_mcp_server_info`); `mcp_authenticate(name)` returns the URL to open and
  `mcp_oauth_callback_url(name, url)` finishes the flow. Codex:
  `client.mcp_server_oauth_login(name)`, finished by `McpServerOauthLoginCompletedMessage`.
  Needed: `BaseAgent.login_mcp_server()`, `/mcp login <name>`, the URL shown as an URL
  elicitation (`ElicitRequestURLParams`), and the OpenCode V2 server's MCP login routes.
- **Undo files changed by shell commands.** Reverts use `pool.file_ops`, which only knows the
  edit tools' changes. Codex often writes files with its shell, so they stay after an undo
  (seen live with `printf hi > note.txt`). Codex's own turn diff (`turn/diff/updated`) doesn't
  help: it tracks `apply_patch` only. Idea: a snapshot of the working tree per turn (git tree
  objects outside the user's index, as OpenCode does), also for Claude Code's Bash and other
  agents. Until then a revert should name what it can't restore.
- **Tool hooks for Codex's own tools.** `pre_tool_use` / `post_tool_use` don't run for its shell and
  edit tools (documented in `docs/configuration/hooks.md`). Codex only runs commands as hooks: a
  small command that asks agentpool over a local socket would bridge them.
- **Smaller:**
  - Fork at a message for OpenCode V2 agents (the server's `before` takes its own message IDs) and
    for ACP clients (`session/fork` with `cursorId`, unstable in ACP v2, refused now).
  - Codex drops the user's words in a denial: its approval answers have no message field. Steer
    them into the turn instead.
  - Turns Codex starts by itself between runs (goals) aren't shown.
  - Rules of ACP and OpenCode V2 agents: their own "allow always" options (`allow_always` with
    names such as "Yes, and don't ask again for npm test commands", OpenCode's `save` patterns)
    are now answered as "every call of the tool for the session", which allows more than the
    option says. Offer them as rules (`AgentContext.rules`) with their own labels; their
    lifetime is unknown.
  - Claude Code keeps rules for the session in its process: after the CLI restarts for the
    session (model switch, fork, rewind), it asks again. Re-apply them at the next start.
  - Not checked live: Codex's command rule for good (writes the user's `~/.codex/rules`);
    generated images, audio input, more-permissions requests and an exhausted
    quota (Codex); auto mode and subagents' text (Claude Code).
  - Claude Code polish: surface `fast_mode_disabled_reason` in the fast-mode option
    description; feed `get_context_usage()`'s category breakdown into a context view;
    accept a new prompt while a background subagent is still running instead of waiting for
    `IdleWatcher.stop`; poll a backgrounded Bash command's output file; decide whether
    `per_task_stop_affordance` should default on.

## ACP and T3 agents

- **ACP subagent replay on `session/resume`**: replaying child sessions with `replayFrom`
  waits on persisted parent–child links (`docs/proposals/turn-as-unit.md`).
- **ACP idle-time remote turns (`ACPAgent`)**: observe unsolicited remote turns while idle
  via `BaseAgent.background_event` plus a `remote_idle` gate before starting a new prompt
  (mirroring `claude_code_agent/idle_watch.py`).
- **ACP server gaps**:
  - Cancelling a tool call that started no stoppable task.
  - Advertised ACP auth methods (`login` / `logout` in `acp_agent.py` are stubs; only
    `auth_status` is implemented) and deciding whether v1 failed turns should return a
    JSON-RPC error instead of `end_turn` + notice.
  - Detached sessions follow-ups (`src/agentpool_server/acp_server/DETACHED_SESSIONS.md`):
    `_seq` replay cursor for delta-only resume.
  - Several clients on one session (`src/agentpool_server/acp_server/MULTI_CLIENT.md`):
    v1 clients don't see other clients' prompts (dropped by `aclientp.v1_adapter`);
    `configOptions` in a `session/resume` of an active session are ignored; say who answered
    a request once ACP has an update for it (upstream PR #533, `permission_resolved`).
- **T3 Code**:
  - `t3_agent` attachments (prompts are text-only) and passing agentpool toolsets to T3
    threads.
  - Live checks against an isolated T3 server: `serve-acp` over ACP v2, Supervised-mode
    approvals, checkpoint rollback, native agents/teams as default agent, and
    `serve-opencode` as a T3 OpenCode provider.

## Servers

- **Open WebUI against `serve-api`.** The OpenAI Python SDK works end to end (responses,
  `previous_response_id`, streaming, client tools, Chat Completions, models); Open WebUI's
  Open Responses connection (experimental there) and its Chat Completions connection are
  untested. Run it in Docker against `serve-api`, check conversations, tool call display
  (`agentpool:tool_call` vs `mcp_call`) and model selection.
- **`serve_toolsets` for `serve-mcp`** (idea). The MCP server publishes agents
  (`serve_nodes`), prompts, skills and events, but not configured toolsets as plain MCP tools
  without an agent in between. An option like `serve_toolsets: [...]` on `MCPPoolServerConfig`
  would cover what the archived mcp-server-llmling did (a YAML-declared MCP server: OpenAPI,
  entry-point and import-path tools), built on the toolset providers agentpool already has.
- **`agentpool serve`**: several servers (OpenCode, ACP over WebSocket, Open Responses) from
  one process and pool, on `AggregatingServer`; one secret for all; then the Docker image's
  default command. Check first whether ACP's network transport (aclientp) fits its
  start/stop.
- **AHP server: after the first slice** (`serve-ahp`; `src/agentpool_server/ahp_server/README.md`).
  In this order: try it with VS Code (`chat.remoteAgentHosts`); terminals (VS Code shows an error
  without them); subagents as chats with a `tool` origin, then teams; an agent's own turns
  between prompts (`background_event`); changesets; truncating and forking a chat; tools of
  clients; completions for slash commands; automations.
- **Native agents' session instructions with `on_change='append'`.** They rewrite their
  instructions when they change between turns (a prompt cache miss for the rest of the
  conversation); pydantic-ai's `system_prompt(on_change='append')` keeps the cached prefix.
  Changes where the instructions land for all three servers (a `<pyai:context>` element
  instead of the request's instructions; the OpenCode server's tests check the latter).
- **MCP extensions (only if needed)**: webhook delivery for `mcp_event` triggers (for
  upstream servers that offer webhooks without push or poll), and runs living outside the
  tool call to support mid-task guard-pattern elicitation in `serve-mcp` background tasks.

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
