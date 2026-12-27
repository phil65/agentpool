# OpenCode V2 server

Serves an `AgentPool` through the [OpenCode](https://github.com/anomalyco/opencode) **V2** HTTP
API, so the OpenCode V2 TUI, web and desktop clients can drive pool agents.

```bash
agentpool serve-opencode [config.yml] --port 4096 [--password secret]
opencode --server http://127.0.0.1:4096          # OpenCode >= 2.x client
```

Auth is HTTP Basic with username `opencode` and the password from `--password` or
`OPENCODE_PASSWORD` (`OPENCODE_SERVER_PASSWORD` is accepted as well), sent in the `Authorization`
header or base64-encoded in the `auth_token` query parameter. Without a password, auth is off. The
PTY websocket (`auth.py`, checked in the route, since the HTTP middleware does not see websockets)
takes either the password or a single-use ticket from `connect-token` (which needs the
`x-opencode-ticket: 1` header), and refuses foreign `Origin`s, like OpenCode.
Like OpenCode's request-site check, a browser request to `/api` that another site sends
(`Sec-Fetch-Site` cross-site or same-site: a navigation, or a foreign `Origin`) is refused with
`403 ForbiddenError`, password or not: CORS stops such a page from reading answers, not from
sending a `no-cors` POST. `GET /api/fs/read` answers as a download (`Content-Disposition:
attachment`, sandboxing CSP, `nosniff`; HTML, scripts and XML as `text/plain`), so a served file
never runs as a page on the server's origin.

## Protocol version

| | |
|---|---|
| Pinned OpenCode tag | **v2.6.7** (`opencode_v2_sdk/_version.py`) |
| Spec | `schema/opencode-v2/openapi.json` (copy of `packages/protocol/openapi.json` at that tag) |
| Models | `src/opencode_v2_sdk/models.py`, generated, **do not edit** |

The spec calls itself experimental and changes often: routes were renamed between v2.3.0 and
v2.3.2, v2.4.0 added job cancelling, `experimental.job.updated` and machines, v2.4.4 a blob API,
v2.5.1 context usage, environment secrets and MCP Apps, v2.6.0 session assets, scratch locations,
speech/transcription generation, automation updates and `files`/`skills` on `session.generate`,
v2.6.7 removed the environment secrets again.
Stay on a pinned tag and bump on purpose (see "Upgrading to a new OpenCode version").

## Design

The server is **pool-wide**. Every pool node (agent or team) is an OpenCode agent. Each session
is bound to one node, and its agent and model can be switched at any time (V2 makes agent and
model session state).

Sessions are **event-sourced**, like in OpenCode:

```
HTTP route ──► V2Session.emit(EventClass, data)
                 ├─ durable event: seq++, applied to SessionProjection (messages, inbox)
                 │                 and SessionInfo, appended to the log (JSONL, EventStore)
                 └─ every event:   published on the EventBus (GET /api/event, SSE)
```

- `GET /api/session/{id}/message` is always derived from the durable log (`projector.py`, a port
  of OpenCode's `message-updater.ts`), so the live stream, the replayable log
  (`/api/experimental/session/{id}/log`) and the message list can't disagree.
- Prompts are admitted into the **inbox** (`session.inbox.enqueued`). The `SessionRunner` drains it
  and runs one execution per item: `execution.started` → `inbox.delivered` → steps →
  `execution.succeeded|failed|interrupted`. `delivery: "steer"` injects into a running turn
  (`agent.inject_prompt`), `"queue"` waits for the next one.
- `RunEventConverter` turns `run_stream` events into V2 step/text/reasoning/tool events. Each model
  request becomes one step (one assistant message). Tool calls are shown under OpenCode's tool
  names and argument names (`tool_display.py`), so the clients use their shell, read, edit, grep,
  … renderers. The original tool name is kept in the tool metadata (`agentpoolTool`). Tools follow
  the canonical lifecycle
  (`ToolCallStartEvent` → `ToolCallProgressEvent`* → `ToolCallCompleteEvent`) that every agent
  type emits.
- Event logs live in `DATA_DIR/opencode-v2/sessions/<id>.jsonl`. Sessions without a log (created
  through another protocol, or older ones) are rebuilt from AgentPool's stored conversation
  (`history.py`, which uses the same converter). Session summaries are also written to the pool's
  `SessionData` storage, so other protocols see V2 sessions.

## Modules

| Module | Role |
|---|---|
| `server.py` | `create_app()`, `OpenCodeV2Server(BaseServer)`, auth, CORS, error handlers |
| `state.py` | `ServerState`: session registry, loading and importing sessions, persistence, runners |
| `session.py` | `V2Session`: event-sourced session (emit, seq, persistence, log followers) |
| `projector.py` | Durable events → messages + inbox |
| `events.py` | Event builder, durable event union, ID helpers |
| `event_store.py` | JSONL event logs |
| `bus.py` | SSE fan-out for `/api/event` (slow subscribers are dropped) |
| `run_converter.py` | `RichAgentStreamEvent` → V2 session events |
| `children.py` | Subagent runs (`SubAgentEvent`, agent tasks) → child sessions (`parentID`) with their own transcript |
| `runner.py` | Inbox draining, executions, interrupts, manual compaction, `AgentBinder` |
| `history.py` | Stored `ChatMessage`s → durable events |
| `catalog.py` | Pool nodes → `Agent.Info`; models, providers, `ModelRef` resolution |
| `interactions.py` | Permissions (tool confirmation, saved rules) and forms (elicitation) |
| `prompt_input.py` | Prompt admission (attachments, skills, agent mentions) |
| `tool_display.py` | Maps tool names/arguments onto OpenCode's renderers (`bash` → `shell`, …) |
| `session_ops.py` | Fork, revert, diffs, import, stats, instruction entries |
| `session_environment.py` | A session's directory (execution environment) and instructions for its turns |
| `shells.py`, `ptys.py` | Background shell commands; PTYs with the OpenCode websocket protocol |
| `location.py` | Locations and projects (git root commit = project ID, else `global`) |
| `pagination.py`, `errors.py`, `deps.py` | Cursors, typed `{_tag, message}` errors, FastAPI deps |
| `routes/` | One module per API area. `misc.py` holds the unsupported ones |

## What is and isn't supported

All 214 operations of the pinned spec have a route (guarded by
`test_every_spec_operation_has_a_route`).

- **Implemented:** sessions (CRUD, agent/model switch, prompt, synthetic, interrupt, inbox,
  messages, context, durable log, fork, move, compact, revert, diff, generate, environment,
  instructions, stats, export/import, context usage: measured steps with an estimated breakdown,
  see `context_usage.py`), permissions + saved rules, forms, fs, vcs (git), worktrees,
  commands (slash commands), skills, MCP status/resources, shells, jobs (session shells and agent
  tasks such as subagent runs; see `tasks.py`; cancelled with `job.cancel`, changes published as
  `experimental.job.updated`), subagent child sessions (each subagent run is a child session with
  its own transcript, linked from the delegating call; see `children.py`), retries (`session.retry.scheduled`), usage limits
  (the main agent's quota meters as OpenCode Go meters; see `quota.py`), PTYs.
- **Answered with empty lists / typed `ServiceUnavailableError` (503)**, because AgentPool has no
  counterpart: plugins and plugin RPC (`RpcError`), integrations, credentials, text/image/video/
  speech/transcription/decision generation, voice, client MCP, MCP add/remove, persistent PTYs,
  media/blobs, session assets, automations, artifacts, references, web search, pairing, fs watch,
  heap dumps.
- **Machines** (`/api/experimental/machine*`) answer `ForbiddenError` (403), like an OpenCode server
  without the `machines` flag; the CLI then says machines are disabled. MCP Apps
  (`/api/experimental/mcp/{server}/app/*`) and scratch locations
  (`/api/experimental/location/scratch`, flag `no_project`) answer 403 the same way.
- Unknown routes answer `404` **without a JSON body**, like OpenCode. Clients use that to detect
  older servers.

## Known limitations

Tracked in `BACKLOG.md`:

- Pool agents are shared instances. Native agents and external agents with
  `capabilities.concurrent_sessions` run each V2 session concurrently on its own pool
  `Session` and turn state. `AgentBinder` serializes turns of agents without
  `concurrent_sessions` and re-binds the instance (`load_session` /
  `BaseAgent.start_new_session`).
- Manual compaction runs the summary turn, then `node.compact()`. Agents that can't compact on
  demand (`capabilities.native_compaction`, e.g. Claude Code) are refused before the summary.
- Native and Claude Code agents report steps (`StepStartedEvent` / `StepCompletedEvent`) with
  per-request usage. For Codex, ACP and AG-UI agents, step boundaries are inferred and the run's
  usage goes to the last step.
- Fork and revert cut AgentPool's storage and what the agent goes on from (`fork_backend`,
  `rewind_session`): Claude Code and Codex continue a copy of their own session, cut at the same
  turn. OpenCode V2 agents fork whole sessions only, and ACP and T3 agents keep remembering;
  turns stored before 2.36 don't say where they ended there (a warning is logged).
- Tool display mapping (`tool_display.py`) covers AgentPool's built-in tools and Claude Code's
  and Codex's common ones. Other tools use OpenCode's generic renderer.

## Later

Owner decisions to revisit, not planned yet:

- **Background shells** (OpenCode's ctrl+b and its background-shell list/read/kill API): could map
  onto AgentPool's process tools (exxec). Not now (2026-12-12): OpenCode's model is a persistent
  terminal, AgentPool's process tools run piped processes, so the semantics differ; the routes
  answer "not supported" until someone needs this from the OpenCode UI. Only for `opencode_v2`
  nodes `POST /api/session/{id}/background` works: it is passed on to the node's own server.
- **Shared, self-registering OpenCode servers** (a `service.json` registration with a password
  that rotates on restart, issue #82 finding 7): AgentPool spawns its own `opencode serve` or uses
  a fixed URL and password. Waiting for the reporter on how common that setup is.

## Upgrading to a new OpenCode version

See "Updating the OpenCode version" in the repository's `AGENTS.md` (commands, review checklist,
where to adapt).

## Testing against a real client

- Get the client binary for the pinned tag:
  `gh release download v2.6.7 -R anomalyco/opencode -p opencode-linux-x64.tar.gz`.
- Non-interactive: `opencode run --server http://127.0.0.1:PORT "hello"`,
  `opencode session list --server …`, `opencode models --server …`.
- TUI: `opencode --server http://127.0.0.1:PORT`. To see which endpoints the TUI calls, run uvicorn
  with access logging (`log_level="info"`).
- In tests, use a pool with `model: test` agents and `storage: {providers: [{type: memory}]}`, and
  pass `create_app(..., store=EventStore(tmp_path))` so nothing goes to the real data directory
  (see `tests/servers/opencode_v2_server/conftest.py`).

## Splitting into a separate package

- `opencode_v2_sdk` depends only on pydantic and can move as is.
- The server depends on this slice of AgentPool:
  - Core types: `BaseAgent`, `AgentPool`, `Team` / `TeamRun` / `BaseTeam`, `MessageNode`,
    `ChatMessage`.
  - Events: `agentpool.agents.events` (stream event types) and `InputProvider`.
  - Storage and sessions: `StorageManager`, `SessionData`.
  - Pool services: `SkillsManager`, `compact_conversation`, `FileOpsTracker`, slash commands
    (`agentpool_commands.base.NodeCommand`).
  - Utilities: `agentpool.utils.{identifiers,time_utils,pydantic_ai_helpers,diffs}`,
    `agentpool_config.storage.DATA_DIR`, and `agentpool_server.base.BaseServer`.

  These are reasonable candidates for a stable public API. The CLI entry point
  (`agentpool_cli/serve_opencode.py`) would become a plugin command.
