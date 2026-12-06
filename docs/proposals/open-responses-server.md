# Proposal: `serve-api` as a multi-session Open Responses agent server

Status: in progress (2026-12-04). Done: types (step 0), sessions (1), model mapping (2),
stateless Chat Completions (3), request `instructions` (per turn, through the session's
instructions), and step 4: responses, items and events built from the spec's types,
`agentpool:tool_call` items (`mcp_call` for OpenAI clients), reasoning items, error
objects, `/v1/responses/compact`, and client function tools (the turn waits for the
client, across responses; native agents), and step 5: the compliance suite's HTTP tests
run in CI (`scripts/open_responses_compliance.py`, all passing), and step 7's WebSocket
transport (all 17 compliance tests, HTTP and WebSocket, pass). The rest (Open WebUI, client
tools for external agents) is in `BACKLOG.md`.

## Why

AgentPool started as a layer over model APIs; the model API has since become the
do-it-yourself agent, one agent type among Claude Code, Codex, OpenCode, ACP and others. The
servers grew the same way: OpenCode V2 and ACP are session servers for agents (sessions,
forks, compaction, tool calls, model switching). `serve-api` is still shaped like a model
endpoint, and that shape no longer fits what it serves.

[Open Responses](https://www.openresponses.org/specification) is a vendor-neutral spec based on
the OpenAI Responses API, now with the Agentic AI Foundation (Linux Foundation, alongside MCP).
Its building blocks are an agent loop's: items as the unit of output and tool use, "internally
hosted tools" (the implementation lives with the server, which runs them and streams back the
results), `previous_response_id` continuation, a compaction endpoint, reasoning items and
semantic streaming events. It has a public compliance suite. pydantic-ai's maintainers point
the same way: "This should use https://www.openresponses.org/" on
[pydantic-ai#3321](https://github.com/pydantic/pydantic-ai/issues/3321) (agents served over
`/v1/responses`; design discussion continues in pydantic-ai#9164).

## Where `serve-api` is today

- **One conversation for the whole server.** Every request runs in the main agent's own
  history (`server.py`). Chat Completions uses only the last message (`request.messages[-1]`)
  and drops the history the client sends; two chats or two users share one conversation, and a
  client editing or regenerating an earlier message is not seen. Responses accepts
  `previous_response_id` only if it is the most recent response id (404 otherwise).
- **`model` is ignored.** `/v1/models` lists the agent's model choices
  (`get_available_models()`: the configured providers' catalogue for native agents, all of
  models.dev without providers), but every request runs the agent's configured model, and the
  response only echoes the requested id.
- **Tool calls** stream as OpenAI `mcp_call` items (`responses/stream_adapter.py`).
- About 1,150 lines (`src/agentpool_server/openai_api_server/`).

## Design

### Sessions: `previous_response_id` names a point in a session

| Request | AgentPool |
|---|---|
| No `previous_response_id` | A new session (`pool.sessions.create`) |
| The latest response of a session | Continue it (`pool.sessions.open`, then `run_stream(..., session=...)`) |
| An older response | Fork at that message (`pool.sessions.fork(..., at_message_id=...)`): a branch, as in "edit an earlier message" |
| The latest response while a turn of it still runs | Fork, so two clients never interleave one history |
| `store: false` | A session that is not persisted; its ids cannot be continued after it is dropped |

The spec requires that the server "MUST load both the input and output associated with that
prior response"; a fork at that message does exactly that. Sessions of one agent already run
concurrently (native agents on one instance; Claude Code, Codex, ACP and T3 agents with
`concurrent_sessions`), as `ARCHITECTURE_SESSIONS_AGENTS.md` describes.

**Response ids** carry the session id and the id of the response's last message (an opaque,
URL-safe encoding of both), so continuing needs no lookup table and works after a restart:
history comes from storage, as for the other servers.

### Models: the agent is fixed, `model` is one of its choices

- The served agent is set at startup (`--agent`, default: the pool's).
- `/v1/models` lists that agent's choices, plus the agent's own name, meaning "its configured
  model" (what a client gets that knows no catalogue).
- `model` selects the model for that turn (a per-session override, as OpenCode and ACP
  sessions switch models). An id that isn't in the agent's choices is a 400, so clients
  cannot reach models the configuration doesn't offer.
- Later, if wanted: `agent/model` ids to reach every agent of the pool through one endpoint.

A native agent without `providers` lists all of models.dev (about 9,750); the docs should tell
people to set `providers` for this server, and the list could be limited to providers with
credentials.

### Items and events

- Text and reasoning: the core message and reasoning items.
- The agent's own tools (bash, files, MCP, subagents) are internally hosted tools. By default
  `agentpool:`-prefixed items and events, as the spec requires for implementer extensions.
  Clients that ask for OpenAI compatibility get OpenAI's `mcp_call` items instead, which
  OpenAI-oriented clients render today (how a client asks: a request header, or detected from
  the request as pydantic-ai's prototype does; to be settled in the implementation).
- Client-provided `tools` (function tools in the request) are external tools: the agent's
  call ends the response with a `function_call` item, and the client continues with
  `function_call_output` and `previous_response_id`. This maps to deferred tool calls
  (pydantic-ai's `HandleDeferredToolCalls`).
- Usage, `in_progress`/`completed`/`failed`/`incomplete` states as the spec's state machines.

### `instructions`: for that turn only

A request's `instructions` apply to that response only (as in the OpenAI Responses API, they
are not carried over by `previous_response_id`), and never replace the agent's system prompt:
replacing it changes the start of every request, so the whole conversation would miss the
prompt cache.

Implemented through the session's instructions (`SessionEnvironment.instructions`, which the
OpenCode server uses for a client's own system prompt), so every agent type is covered:

- **Native agents**: added to their instructions per run. A client sending the same
  instructions every turn (the usual case) keeps the prompt cache.
- **Claude Code, Codex**: the process's system prompt or the thread's developer instructions;
  a change reaches them as text with the next turn's prompt (`instructions_update`).
- **Other agents** (no `session_instructions` capability): a block before the prompt.

Follow-up: native agents still rewrite their instructions when they change between turns
(a cache miss for the rest of the conversation). pydantic-ai's `system_prompt(on_change=
'append')` appends the change instead and keeps the cached prefix. That changes where native
agents' session instructions land for all three servers (a `<pyai:context>` element in the
history instead of the request's instructions; the OpenCode server's tests check the
latter), so it is a change of its own.

### Compaction

`POST /v1/responses/compact` returns a compacted input window (spec: "not a response ID").
AgentPool's compaction (`agentpool/messaging/compaction.py`) produces it; native compaction of
Claude Code and Codex sessions where those agents have it.

### Chat Completions: a compatibility layer

Stateless: the client's messages are the conversation. Each request runs in a fresh,
unpersisted session seeded with that history. What Chat Completions cannot carry (server-side
tool calls and results, reasoning, compaction) is not round-tripped; clients that need it use
`/v1/responses`. Same model mapping.

### Transport and auth

HTTP + SSE, and the WebSocket transport (`response.create` at `/v1/responses`, same events;
`websocket.py`): one response at a time per connection, the latest `store: false` response
kept on the connection to continue it there, error envelopes, the 60-minute limit, and an
`Origin` check (browsers don't apply CORS to WebSockets). Auth as now:
`AGENTPOOL_API_KEY`, required on a non-loopback host.

## Plan

0. **Types**: generated by our own script from a dated release of the spec's `openapi.json`
   (`public/openapi/<YYYY-MM-DD>/openapi.json`), like `opencode_v2_sdk` (datamodel-codegen with
   our fixes and names, a `duty` to re-pin), only for what `openai.types.responses` doesn't
   cover and for the `agentpool:` extensions. Not `openresponses-types` (mozilla-ai): it
   tracks the spec's `main`, has generated names (`Content1`, `Content2`) and one maintainer.
1. **Sessions** for `/v1/responses` (the table above, response ids, forks), with tests of
   concurrent conversations, continuation of an older response, and a restart.
2. **Model mapping** for both endpoints; `/v1/models` as above.
3. **Chat Completions** stateless, from the client's history.
4. **Open Responses items** (`agentpool:` tool items, reasoning, states), client function
   tools via deferred calls, `/v1/responses/compact`.
5. **Compliance**: run the Open Responses compliance suite (`bin/compliance-test.ts` in
   `openresponses/openresponses`) in CI against `serve-api` with a `model: test` agent; add the
   spec to the Specs table in `CLAUDE.md` (pinned to a dated release of the OpenAPI schema).
6. **Clients**: OpenAI SDK (`client.responses`), Open WebUI (Open Responses connection), a
   Chat Completions client; docs (`docs/servers/openai-api-server.md`, Docker page).
7. Later: WebSocket transport; `serve-api` as one of the servers of a combined
   `agentpool serve` (OpenCode, ACP, Open Responses on one pool).

Breaking for `serve-api` users: conversations are no longer shared server-wide, unknown
`model` ids are rejected. One release, with an upgrade note. The command keeps its name,
`serve-api`; its docs page says it serves Open Responses (plus Chat Completions).

## Decided (2026-12-04)

- **Tool items**: both, by client: `agentpool:` items by default, `mcp_call` on request.
- **`instructions`**: for that turn only, never replacing the agent's system prompt (see above).
- **Retention**: response ids stay continuable as long as their session's history is kept
  (normal history storage and `agentpool history` cleanup; no separate setting).
- **Naming**: `serve-api` stays.
- **Chat Completions**: kept, stateless (above), as compatibility only: no new features, and
  the docs point to `/v1/responses`. Revisit once the main clients support Open Responses.

## Open decisions

- **Reuse**: if pydantic-ai ships an Open Responses adapter (pydantic-ai#9164), whether to build
  on its types and event mapping.
