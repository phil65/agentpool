# Detached sessions: turns that outlive the connection

Status: decided 2026-12-10 (owner: default on, timeouts as below), being built.
Why: an ACP server on another machine (`serve-acp --transport websocket` on the owner's
server) as a worker that a client starts, leaves and comes back to; and the local daemon of
`AGENT_DELEGATION.md` (`start` / `wait` / `reply`), which needs the same thing.

## Today (2026-12-10, `ef7f710ff`)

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

Not in scope: turns surviving a server restart (they live in the process; the stored session
stays resumable); several connections on one session; a `_seq` replay cursor (only what was
missed) — a natural follow-up once the buffer exists.

## Tests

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
