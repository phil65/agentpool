# ACP v2 for the agentpool ACP server

Status: v2 is the core implementation (`serve-acp` serves v2 natively; v1 clients are served
transparently through `aclientp.v1_adapter`). Built against `aclientp 0.21.0`, which pins
`schema-v1.39.1` and `schema-v2.0.0-beta.9` (see the Specs table in `AGENTS.md`).

## Goal

`agentpool serve-acp` answers ACP v2 and v1 clients from one process and one implementation.
ACP negotiates the protocol version per connection in `initialize`:

- **v2 clients** (T3 Code, acptui, Zed with `"acp-beta": "on"`) talk directly to
  `AgentPoolACPAgent` over `aclientp.v2.agent.AgentSideConnection`.
- **v1 clients** (Zed by default, legacy ACP clients) connect to the exact same server and
  are translated on the wire by `aclientp.v1_adapter.wrap_v1_client` inside
  `aclientp.router.RoutedAgentConnection`.

## Architecture: v2 core, v1 via `aclientp.v1_adapter`

`ACPServer` (`src/agentpool_server/acp_server/server.py`) passes only `v2_agent=...` to
`aclientp.serve(...)` across all transports (stdio, WebSocket, Streamable HTTP, and custom
streams). For each connection, `RoutedAgentConnection` wraps the byte streams with
`aclientp.v1_adapter`:

- When `initialize` asks for `protocolVersion >= 2`, the adapter switches to zero-overhead
  pass-through.
- When `initialize` asks for `protocolVersion < 2`, the adapter translates v1 requests to v2
  (`initialize`, `authenticate` → `auth/login`, `logout` → `auth/logout`, `session/load` →
  `session/resume` with `replayFrom: start`, `session/set_mode` → `session/set_config_option`
  using the `category == "mode"` option, held blocking `session/prompt` answered on `idle`)
  and v2 updates/requests back to v1 (`tool_call_update` upserts → `tool_call` /
  `tool_call_update`, synthesized `modes` / `current_mode_update`, `plan_update` → `plan`,
  agent-owned terminals and child sessions folded into their referencing tool call,
  `availableCommands` delivered as `available_commands_update`).

There is no separate v1 handler, v1 output path, or v1↔v2 translation layer in agentpool.

## Module layout (`src/agentpool_server/acp_server/`)

- `acp_agent.py`: `AgentPoolACPAgent(aclientp.v2.agent.Agent)` — the single request handler,
  one per connection. The sessions are the server's (`ACPSessionManager`); the connection
  attaches to them (`session/new`, `session/resume`, `session/fork`, a `session/prompt` on a
  session it isn't attached to) and detaches from them when it goes away (`aclose`).
  Implements `initialize`, `auth/login`, `auth/logout`, `auth/status`, `session/new`,
  `session/resume` (with `replayFrom` history replay + `replay_complete`), `session/fork`,
  `session/close`, `session/delete`, `session/list`, `session/status`, `session/options`,
  `session/set_title`, `session/set_config_option`, `session/prompt` (detached turn with
  `idempotencyKey`, mid-turn steering/queueing, `state_update` running → idle including
  `stopReason: "error"`), `session/cancel`, `tool_call/cancel`, and `mcp/message`
  notifications. Owns the connection's `McpOverAcpCaller` and quota watching; sends what an
  attached session routes to it (`send_update`, `request_permission`, elicitations).
  Quota (unstable quota RFD): advertises `quota` when the default agent has
  `capabilities.quota` (Claude Code, Codex, OpenCode V2, an ACP agent that advertises it),
  answers `quota/status` from `BaseAgent.get_quota_status()`, forwards the agent's
  `quota_changed` signal as `quota/status_update` (full snapshots, none equal to the last
  one sent on the connection), and ends a turn whose `RunErrorEvent` carries
  `quota_exceeded` with `stopReason: "error"` and error `-32003` (`QuotaExceededErrorData`).
  Each pool carries the page where the user manages its usage as `url` (the pool's own,
  else `QuotaStatus.usage_url`); `ACPAgent` keeps only `http(s)` links from a remote agent.
  Mappings: `agents/claude_code_agent/quota.py`, `agents/codex_agent/quota.py`.
- `delivery.py`: `SessionDeliveryQueue` and `PendingPrompt` — per-session prompt delivery
  coordinator implementing ACP prompt delivery (`steer` / `queue`, RFD #1261): defers
  `session/prompt` responses and `user_message` emission until insertion, dispatches text
  steers via `BaseAgent.steer(..., fallback_to_queue=False)` (`SteerHandle` + inline
  `SteerInsertedEvent`), holds steers across `requires_action`, carries uninserted steers
  together into the next turn after `idle` (including after `session/cancel`), drains
  queued prompts one turn each, handles `$/cancel_request` withdrawal (`-32800`), drops
  pending prompts on session close, and keeps them when only their connection went away
  (`pending_with_key`: a retry with the same `idempotencyKey` waits for the queued one).
- `session.py`: `ACPSession` — per-session state, `LocalExecutionEnvironment` (tools always
  run on the server host; ACP v2 has no client-owned `fs/*` or `terminal/*`), workspace skills
  and rules loading, per-session MCP servers (including `"type": "acp"`), slash commands,
  turn execution (`run_turn`, the turn loop `start_turns` with `running` → `idle` and the
  queued prompts after it, in the session's own `tasks`), its delivery queue, and plain v2
  permission passthrough for nested `ACPAgent`s. Its link to the clients: `connections` (the
  attached ones, none while detached), `attach` / `detach`, `send_update` (queued for each
  attached connection, and into the running turn's buffer; `flushed` before a response), `request_permission` /
  `create_elicitation` (`requires_action` while they wait; they survive a disconnect).
- `client_link.py`: `Viewer` (an attached connection), its `Outbox` (a session's writes to
  it, by a task of their own: a client that stops reading stalls nothing else, and is
  detached after 60 s),
  `TurnBuffer` (the running turn's updates, for a connection attaching mid-turn) and
  `ClientRequests` (requests for the user: sent to every attached connection and to later
  ones, the first answer counts; refused after the detached-request timeout).
- `session_manager.py`: `ACPSessionManager` — the server's session registry (one per
  `ACPServer`), storage delegation, shared client MCP connections, the child-session
  registry, generated titles, attach / detach and the idle timeout of detached sessions.
- `event_converter.py`: `ACPEventConverter` — converts agentpool stream events directly into
  `aclientp.schema.v2.SessionUpdate` objects (chunks with `messageId`, `tool_call_update`
  upserts with patch semantics, `Diff` with `git_patch`, 1-based locations, `PlanUpdate`,
  `UsageUpdate`, `Notice`, `CompactionUpdate`, `PromptSuggestionsUpdate`, and `cancelled`
  tool calls on interruption). Token usage (unstable token usage RFD): a completed run
  reports its model calls as one `token_usage` update (with the model) before the state
  returns to idle, and the session's running total as `cumulativeUsage` on `usage_update`
  (`TokenTotals` in `converters.py`: what the session's own runs reported, split by model,
  counted from when the session was created or loaded here; sent with `cost` also when the
  context window is unknown). The idle state's `usage`, which ACP removed, is still sent
  for clients that don't read `token_usage` yet. On the client side `ACPAgent` adds a
  turn's `token_usage` updates up and falls back to the idle `usage` only when there were
  none (an agent in transition sends both, for the same tokens).
- `v2_output.py`: `V2SessionOutput` and `V2TurnOutput` — drives `ACPEventConverter`,
  `TerminalTracker`, `CancellableToolCalls`, and `SubagentSessions`, plus config option /
  command / slash-command tool call updates.
- `v2_terminals.py`: `TerminalTracker` — agent-owned display-only terminals
  (`terminal_update`, `terminal_output_chunk`) from process events and `_meta` terminal
  conventions.
- `v2_tasks.py`: `CancellableToolCalls` — advertises and withdraws `capabilities.cancel` on
  tool calls backed by stoppable tasks (`tool_call/cancel` → `BaseAgent.stop_task`).
- `v2_subagents.py`: `SubagentSessions` — represents subagent runs as child sessions
  (`subagent_update` on the parent, `SessionReference` on the starting tool call, updates
  under the child's session ID, state mirrored on the association, child `session/cancel`
  stopping its task, all other methods refused on children with `-32602`).
- `replay.py`: `history_to_session_updates` — replays stored history as v2 `SessionUpdate`s
  with per-turn message IDs (a user's prompt keeps its own), followed by `ReplayComplete` on
  `session/resume` with `replayFrom`. `whole_first` sets each replayed message, tool call and
  terminal as a whole before chunks append to it.
- `realtime.py`: `SessionRealtime` — a session's voice call, as the extension
  `_agentpool/realtime/*` (methods and events: the module's docstring). WebRTC signaling
  only; the audio never passes the server.
- `decisions.py`: `Decider` — typed questions to a decision model (OpenRouter's with its key, or `--decision-model`), as the
  extension `_io.github.phil65/decisions/*`; belongs to no session.
- `input_provider.py`: `ACPInputProvider` — v2 `session/request_permission` and
  `elicitation/create` / `elicitation/complete` (with permission-option fallbacks when a
  client does not advertise elicitation capabilities or the schema uses unsupported nested
  types).
- `converters.py`: v2 content blocks, MCP server configs (`stdio`, `http`, `acp`; unknown
  transports rejected with `-32602`), config options, auth status, session info, usage, and
  `git_patch`.
- `idempotency.py`: `SessionStorageIdempotencyBackend` — persists `session/prompt`
  `idempotencyKey` → `messageId` mappings in session storage across restarts.
- `mcp_over_acp.py`: `AcpMcpTransport` — FastMCP client transport for `"type": "acp"` MCP
  servers over `mcp/message` (MCP 2026-07-28); `detach` / `attach` follow the session's
  connection.
- `server.py`: `ACPServer` — `BaseServer` wrapping `aclientp.serve(v2_agent=...)`, owning
  the `ACPSessionManager` (options `detached_session_timeout`, `detached_request_timeout`),
  and pool hot-swapping (`swap_pool`).
- `commands/`: slash commands (`docs_commands/`, `debug_commands.py` on v2 updates).

## Behaviour highlights

- **Concurrent sessions & isolation:** ACP sessions sharing a pool agent run on their own
  pool `Session` and runtime for agents with `capabilities.concurrent_sessions` (native, T3,
  Codex, ACP, Claude Code). Cancel, steer, modes/config options, working directory,
  instructions, rules, workspace skills, and client MCP servers are isolated per session.
  Agents without `concurrent_sessions` serialize turns via `BaseAgent.session_turn()`.
- **Prompt delivery (`steer` / `queue`):** Advertises `capabilities.session.prompt.delivery`
  (`steer` and `queue`, RFD #1261). Every `session/prompt` is answered only once inserted
  into the conversation, paired with a `user_message` update carrying the same `messageId`
  (dropped by `v1_adapter` for v1 clients outside `session/load` replay). On an idle
  session, both modes insert immediately. While busy:
  - `delivery: "steer"` (and omitted/`null` `delivery`, which never joins the queue)
    dispatches text prompts to backends with `capabilities.native_steer` (Native, Claude
    Code, Codex, OpenCode V2, and nested `ACPAgent` instances whose remote advertises
    `capabilities.session.prompt.delivery.steer`) via
    `BaseAgent.steer(..., fallback_to_queue=False)`. Each
    backend emits an inline `SteerInsertedEvent` at its safe point (Native drains all
    waiting steers together at the `ModelRequestNode` boundary after running/denied tools;
    Claude Code on `command_lifecycle: started`; Codex on `ThreadItemUserMessage`;
    OpenCode V2 on `session.inbox.delivered`; `ACPAgent` on the remote `session/prompt`
    response / matching `user_message` update), guaranteeing `user_message` hits the wire
    before the reply. Multimodal steers, local slash commands, and non-`native_steer`
    backends wait in `waiting_steers`.
  - `delivery: "queue"` holds the prompt until the current turn reports `idle`, then
    inserts it and starts its own turn in arrival order. (`ACPAgent` never forwards
    `delivery: "queue"` — AgentPool owns the queue.)
  - If a turn ends before a steer reaches a safe point — for any reason, including
    `session/cancel` — the server reports `idle`, then inserts all waiting steers together
    in arrival order as the next turn, followed by queued prompts one per turn.
    (Claude Code `_interrupt` passes `cancel_queued=True`, OpenCode V2 cancels
    undelivered inbox items on interrupt, and `ACPAgent` withdraws pending steers via
    `$/cancel_request` before `session/cancel` and on `idle` — absorbing the remote's
    follow-up turn into the running stream with accumulated usage if `$/cancel_request`
    loses the race at `idle`.)
  - While `requires_action` (open permission or elicitation), prompts are accepted and
    never answer the pending interaction; steers wait until work resumes.
  - `$/cancel_request` withdraws a pending prompt before insertion (`-32800`, no
    `user_message`, idempotency key left unrecorded); after insertion starts it succeeds
    with `messageId`. Closing a session drops its pending prompts; a connection that goes
    away leaves them queued (see below).
  - Holding `IdempotencyStore.claim()` across insertion ensures a retry of a pending
    prompt waits and returns the same `messageId` once inserted (or becomes fresh if the
    original was withdrawn before insertion).
  - *Codex upstream quirks:* Codex has no `turn/unsteer` RPC, so once `turn/steer` is
    accepted `withdraw()` returns `False` (the prompt is answered with `messageId` if
    Codex inserts it, or dropped with `-32800` if the turn ends without inserting it).
    Also, when a Codex turn finishes without another model step while `pending_input` is
    non-empty, `codex-rs` (`on_task_finished`) still records the steer as a
    `ThreadItemUserMessage` in its rollout without answering it; the server counts that as
    inserted so the ACP transcript matches Codex's own.
- **Turns the backend starts itself:** an agent runs them through the session's runtime and
  reports them as `BackgroundEvent(own_turn=True)` (Codex: a goal, what the user says in a
  call; Claude Code: after a background task). The session gives them its turn slot (`_on_own_turn_event`): `running` → `idle`,
  prompts steer or queue, `session/cancel` interrupts, a client that attaches gets what it
  missed.
- **Disconnects (detached sessions, `DETACHED_SESSIONS.md`):** a connection that ends
  detaches from its sessions; nothing is cancelled. A running turn finishes and is
  stored, queued prompts run after it, its updates are buffered. A permission request or
  elicitation waits for the next connection (sent after its `state_update`) and is refused
  after `--detached-request-timeout` (default 24 h) without one. `session/resume` of a
  session still active in this process attaches it: with `replayFrom` the stored turns,
  the running turn's updates so far, `replay_complete`; then the current `state_update`,
  then live updates. An idle
  session without a connection closes after `--detached-session-timeout` (default 30 min;
  it stays resumable from storage). Over stdio the process ends with the client anyway.
- **Several clients (`MULTI_CLIENT.md`):** each `session/resume` adds its connection to the
  session. All get every update and may prompt; permission requests and elicitations go to
  all of them, the first answer counts and withdraws the request from the others
  (`$/cancel_request`). `session/close` leaves the session to the others; the last one's
  stops it.
- **MCP-over-ACP:** Both v2 and v1 clients can declare `"type": "acp"` MCP servers (v2
  `session.mcp.acp`, v1 `mcpCapabilities.acp`); requests wait until `open_acp_mcp_servers`
  so the client's admit check knows the session.
- **Tests:** `tests/servers/acp_server/test_v2_agent.py` (v2 wire tests plus a dual-protocol
  test with v1 and v2 clients connected to the same `ACPServer`), `test_v2_delivery.py`
  (wire tests for every prompt delivery rule), `tests/agents/acp_agent/test_native_steer.py`
  (nested `ACPAgent` native steer, withdrawal, turn-end race absorption, FIFO burst idle
  handling, and nested `serve-acp` → `ACPAgent` → `serve-acp` end-to-end tests),
  `test_v2_terminals.py`, `test_mcp_over_acp.py`, `test_mcp_transport_validation.py`,
  `test_tool_call_snapshots.py` (v1 wire snapshots through `RoutedAgentConnection` +
  `v1_adapter`), `test_acp_via_acp_snapshots.py`, and `test_detached_sessions.py`
  (disconnect mid-turn, resume mid-turn, idle timeout, waiting permission requests, retried
  prompts across connections) and `test_multi_client.py` (several clients on one session).

## Open

Tracked in `BACKLOG.md` (ACP section): subagent replay on `session/resume`, cancelling non-task
tool calls, idle-time remote turns on `ACPAgent`, and stable per-response message IDs.
