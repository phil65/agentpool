# Backlog

Open work, roughly in order. Design documents are linked where one exists.

## Core

- **`Turn` as the unit of results and storage**: `ChatMessage` a plain conversation entry,
  the run's exchange and usage on `Turn`, `AgentResponse` / `TeamResponse` replaced by
  `Turn`, storage keeping turns. Plan in four steps: `docs/proposals/turn-as-unit.md`.

## Claude Code and Codex agents

What both SDKs (clawd-code-sdk 1.12, codexed 1.13) offer and agentpool doesn't use yet, as of
agentpool 2.36.0 (2026-12-14). Older Claude Code points: `CLAUDE_CODE_BACKLOG.md`.

- **"Don't ask again for ..." rules** (first). "Allow always" covers the whole tool for the
  session (`SessionOverrides.tool_decisions`, by tool name): allowing one shell command
  allows every one. Both backends propose narrower rules with the request:
  - Claude Code: `ToolPermissionContext.suggestions` (rules such as `Bash(git status:*)`,
    directories, a mode), returned as `PermissionResultAllow(updated_permissions=[...])`. A
    suggestion's `destination` says where it is kept (session, or a settings file).
  - Codex: `proposed_execpolicy_amendment` (a command prefix) and
    `proposed_network_policy_amendments` (hosts), answered with
    `AcceptWithExecpolicyAmendment.of()` / `ApplyNetworkPolicyAmendment.of()`, when
    `available_decisions` has them. MCP tools: `meta.persist` of the elicitation.
  - Needed: proposed rules on `AgentContext`, a rule in `Approve` (`tools/decisions.py`), an
    option per rule in the input providers (ACP `DEFAULT_PERMISSION_OPTIONS`; OpenCode V2's
    `save`, now always `*`), and the mapping back in `ClaudeCodeAgent._on_permission` and
    `approval_response()` (Codex).
  - To decide: whether a rule may outlive the session (Codex writes it into its own rules,
    Claude Code into settings files), and "allow always" for shell tools without a proposal.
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
  - Not checked live: generated images, audio input, more-permissions requests and an exhausted
    quota (Codex); auto mode and subagents' text (Claude Code).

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
