# Detached sessions: turns that outlive the connection

Status: built 2026-12-10 (owner: default on, timeouts as below). The design below is the
current behaviour; "As built" lists where the code settled details the design left open.
Why: an ACP server on another machine (`serve-acp --transport websocket` on the owner's
server) as a worker that a client starts, leaves and comes back to; and the local daemon of
`docs/proposals/agent-delegation.md` (`start` / `wait` / `reply`), which needs the same thing.

## Before (2026-12-10, `ef7f710ff`)

Everything a session needs belongs to its connection:

- `ACPServer` creates one `AgentPoolACPAgent` per connection (`server.py`), and that object
  owns an `ACPSessionManager` with the active sessions, `_deliveries` (each session's running
  turn and its steer/queue prompts), `_waiting` (open permission requests and elicitations),
  `subagents` (child sessions) and `mcp_caller` (the client's MCP-over-ACP servers).
- An `ACPSession` keeps that `acp_agent`: `send_update`, permission requests
  (`session.py`, the `ACPAgent` permission callback), MCP over ACP and subagents go straight
  to the connection.
- When the connection ends, `_close_when_disconnected` calls `aclose()`: pending prompts are
  dropped, every turn cancelled, the sessions closed.
- `session/resume` loads the session from storage and, with `replayFrom`, replays the stored
  conversation: finished turns only (a turn is stored when it ends).

## What ACP v2 allows (session-setup, prompt-lifecycle)

- "When the connection ends, its sessions stop being active. The Agent MAY continue or
  cancel their foreground work."
- Resuming a session with work still running: "Ongoing work continues"; the work is split at
  a cut point; after any replay the agent MUST send a current `state_update`, and that
  snapshot and the live changes after it arrive in order. `session/resume` doesn't imply idle.
- A permission request or elicitation pending when the connection is lost: the agent SHOULD
  reestablish it or safely resolve the wait. They are not history (never replayed as such).
- One session on several connections is up to the agent; it MAY end the session's activity
  on the other connection as if it were closed (a client reconnecting before the agent
  noticed the old connection is gone).
- `replayFrom` cursors: `start`, plus custom types starting with `_`.
- A client retries an unanswered prompt with the same `idempotencyKey` after `initialize` and
  `session/resume` (the keys are already stored per session, `idempotency.py`).

## Design

1. **Sessions belong to the server.** One `ACPSessionManager` per `ACPServer` (per pool; a
   pool swap closes them all, as today). A connection *attaches* to sessions: `session/new`,
   `session/resume`, `session/fork` attach the session to the calling connection. The
   session's link to the connection (`acp_agent`, and with it `send_update`, permission
   requests, MCP over ACP) is swappable: `attach(handler)` / `detach()`.
   Per-session state that lives on the connection today moves to the session: the delivery
   queue (`_deliveries`), the waiting requests (`_waiting`). Per-connection state stays on
   the connection: `initialize` data, quota watching, its set of attached sessions.
2. **A disconnect detaches, it doesn't cancel.** `aclose()` detaches the connection's sessions.
   A running turn goes on; its prompts already queued are kept (they belong to the session).
   `session/close` and `session/delete` still cancel and close, as now.
3. **Idle timeout.** A session with no connection is closed (not deleted: it stays in storage,
   resumable) once it has been idle and unattached for 30 minutes (`ACPServer`
   option, CLI `--detached-session-timeout`, default 1800 s; 0 = close at once when idle,
   i.e. today's behaviour minus the cancel). A running turn always ends first; the timer
   starts at idle. Over stdio this changes nothing in practice (the process ends with the
   client); the default applies to all transports.
4. **The running turn is buffered.** While a turn runs, the session keeps the updates it sent
   (in memory, numbered), whether or not a connection is attached. On `session/resume` of a
   session that is still active in this process: with `replayFrom` the stored history, then
   the buffered updates of the running turn (the cut point), then `replay_complete`, then the
   current `state_update`, then live updates; without `replayFrom` only the `state_update`
   and live updates. The buffer is dropped when the turn has been stored. Updates sent while
   no connection is attached go only to the buffer (a failed send never fails the turn).
5. **Waiting requests survive.** A permission request or elicitation raised while no
   connection is attached, or pending when it detaches, waits in the session and is sent to
   the next connection that attaches (after its `state_update`, so the client sees
   `requires_action`). Its answer resolves the original wait. Unanswered for 24 hours
   (option `--detached-request-timeout`, default 86400 s): resolved as a refusal (permission:
   the reject/cancelled outcome; elicitation: `decline`), and the turn goes on as it would
   after a refusal.
6. **Takeover.** `session/resume` from a connection while another one is attached detaches it
   from the old connection (as if closed there: the old connection gets nothing further for
   it). One connection per session; several viewers can come later.
7. **What needs the client.** MCP servers the client serves over the connection (`"type":
   "acp"`) can't be reached while detached: their calls fail with a clear tool error, and work
   again once a connection that serves them attaches (its `session/resume` sends the servers).
   Child sessions (subagents) belong to their parent session, so they move with it; a child
   whose events arrive while detached goes to the buffer like the parent's.
8. **v1 clients** go through the same path (`session/load` → `session/resume` with replay
   from start in `aclientp.v1_adapter`); their held `session/prompt` belongs to the
   connection that sent it and fails with it, the turn itself goes on.

## As built

Modules: `session_manager.py` (`ACPSessionManager`: one per `ACPServer`, owns the sessions,
the child-session registry, the idle timeout), `client_link.py` (`Outbox`, `TurnBuffer`,
`ClientRequests`), `session.py` (`ACPSession.attach` / `detach`, `send_update`, the turn
loop, `request_permission` / `create_elicitation`), `acp_agent.py` (per connection: request
handlers, `aclose` detaches), `mcp_over_acp.py` (`AcpMcpTransport.attach` / `detach`).
`ACPServer(detached_session_timeout=..., detached_request_timeout=...)`, CLI
`serve-acp --detached-session-timeout / --detached-request-timeout`.

Details the design left open:

- **Sending never waits for the client.** `send_update` puts the update into the
  session's `Outbox` for the attached connection (and into the buffer) and returns; one
  task per attached connection writes in order. A client that stops reading (a sleeping
  laptop, a half-open TCP connection) stalls only that task, not the turn, a takeover or
  a detach. A write that fails, or takes longer than 60 s (`client_link.SEND_TIMEOUT`,
  like aclientp's `max_output_stall`), counts as that connection gone: the session
  detaches from it (requests wait for the next one, the idle timeout runs). Its updates
  since then come from the buffer when it resumes. A takeover drops what the old
  connection had not been written yet. A request's response waits until the updates sent
  before it are written (`ACPSession.flushed`), so `user_message` / the replay still
  arrive first; requests for the user wait for the same (the `requires_action` first).

- **Which connection may act on a session.** The one it is attached to. `session/prompt`
  on an active session with no connection attaches it (without replay, like a prompt that
  recreates a stored session); `session/prompt`, `session/set_config_option`,
  `tool_call/cancel`, `session/close` and `session/delete` for a session another
  connection holds are refused with `-32600` (`session/cancel` is ignored). `session/close`
  of a detached session works (and cancels its turn, drops its queued prompts).
- **Replay of an active session** comes from the in-memory history, not from
  `agent.load_session` (which would reload it under a running turn). The history gains a
  turn's messages shortly before the turn ends; the buffer remembers how many chat
  messages the history had when the turn started and the replay stops there, so a resume
  in that window doesn't show the turn twice. After reading the history, `attach` does
  not await until all is queued: history slice, buffer, current state and the switch to
  the new connection fit together, every later update follows them.
- **What the buffer keeps:** every update of the running turn (its own and its child
  sessions', also title / commands / config updates sent meanwhile) except the session's
  own `state_update`s: the attaching connection gets the current state after
  `replay_complete`. Updates of background runs between turns are not buffered (no turn).
  The current state after a reattach is sent with or without `replayFrom`; a resume that
  restores a session from storage sends none (as before).
- **A write that fails for another reason** (e.g. an update that doesn't serialize) is
  logged and dropped; the connection stays.
- **Prompts of a vanished connection.** A cancelled `session/prompt` handler withdraws its
  prompt only while its connection is open (`$/cancel_request`); when the connection is
  gone the prompt stays queued. A retry with the same `idempotencyKey` on the next
  connection waits for that queued prompt (`SessionDeliveryQueue.pending_with_key`)
  instead of inserting it again; once inserted, the stored key answers. The
  `idempotencyKey` claim covers the decision and the queueing, not the wait: a retry
  reaches the waiting prompt even while the old connection's request still waits
  (half-open after a takeover), and its `$/cancel_request` withdraws it for both (the old
  request ends with `-32800` too). A steer cancelled while being handed to the backend is
  forgotten: a retry inserts it anew (if the backend had taken it, it may then appear
  twice; not seen in practice).
- **Refusing an unanswered request:** a permission request is answered with its
  `reject_once` option when it offers one (the turn goes on as after "deny"), else
  `cancelled`; an elicitation is declined; an elicitation asked as a permission request
  (clients without elicitation support) is `cancelled`, not answered "No". The timer runs
  only while no connection is attached, and restarts on each detach. A request whose
  write fails detaches the session from that connection (aclientp reports only EOF as a
  disconnect). Closing the session refuses the requests still waiting (an external
  agent's callback waits outside the session's tasks).
- **Takeover** cancels the old connection's outstanding requests for the session
  (`$/cancel_request`) and re-sends them on the new one after its `state_update`. A
  `session/prompt` the old connection is still waiting on is answered there when inserted.
- **MCP over ACP:** on detach the session's `"type": "acp"` transports fail every request
  at once ("... provided by the client, which is not connected"); `session/resume` points
  each at the new connection if its `mcpServers` names an `acp` server with the same name
  (its `serverId` may differ). Other MCP servers in the resume of an active session are
  ignored, as before.
- **Closing** (idle timeout, `session/close` / `session/delete`, pool swap, server stop)
  takes the session out of the active set at once; reopening the same ID (resume, prompt,
  fork) waits until the close is done, since it removes the pool session, file changes and
  permission callbacks of that ID. An attach that finds its session closed meanwhile
  fails (`SessionClosedError`); `session/resume` and `session/prompt` then restore it
  from storage. A timer armed while an attach waited is stopped once it attached.
- **The attaching client's** `client_capabilities` and `client_info` replace the
  previous ones (elicitation support, prompt suggestions follow the client now attached).
- **A turn claimed but not started** (its `session/prompt` failed or was cancelled
  between claiming the turn and recording its key) hands over to the prompts that came
  meanwhile, or lets the idle timeout run.
- **Subagents:** the child-session registry is the manager's (shared by its sessions); a
  closed session's children are dropped from it. A child's updates go through its root
  session's `send_update`, so they are buffered and routed like the parent's (no test of
  their own yet).
- **A connection that drops while attaching** (its `aclose` ran meanwhile) does not
  attach: `attach` and `create_session` check `AgentPoolACPAgent.closed` in the same step
  that would attach it.
- **Without an `ACPServer`** (an `AgentPoolACPAgent` built alone, as many tests do) the
  connection has its own `ACPSessionManager` and closes it with the connection: no other
  connection could reach those sessions. Pass `sessions=` to share one.
- **Pool swap** (`/switch-pool`) closes the sessions of every connection, since they run on
  the old pool's agents.

Not in scope: turns surviving a server restart (they live in the process; the stored session
stays resumable); several connections on one session; a `_seq` replay cursor (only what was
missed) — a natural follow-up once the buffer exists.

## Tests

`tests/servers/acp_server/test_detached_sessions.py` (several connections on one
`ACPSessionManager`):

- Disconnect mid-turn: the turn finishes (stored), a new connection's `session/resume` with
  `replayFrom` gets history + the rest; resume mid-turn gets history, the buffered part of
  the running turn, `replay_complete`, a running `state_update`, then the live remainder and
  `idle`, in order.
- Idle timeout closes an unattached session (still in storage); a running turn holds it open.
- Takeover: a second connection's resume detaches the first.
- A permission request raised while detached is sent on attach and its answer resolves the
  wait; one never answered is refused after the timeout.
- Prompt retried with the same `idempotencyKey` after reconnecting: inserted once.
- `session/close` while detached-and-running cancels as before; queued prompts of a detached
  session start their turns after the running one.
