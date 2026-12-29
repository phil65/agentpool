# Idea: an Agent Host Protocol (AHP) server

Status: idea, 2026-12-29. Nothing built. Read at spec 1.1.0 (repo commit `47e5e83`,
2026-12-14; 1.2.0 in progress). The third-party bridges named below are from AHP's README and
were not tried.

## What AHP is

[Agent Host Protocol](https://microsoft.github.io/agent-host-protocol/) (Microsoft, MIT,
[repo](https://github.com/microsoft/agent-host-protocol)) is the protocol between a session
server (the "host") and its clients. It is not another ACP: ACP is one client and one agent,
AHP is many clients on one host, and the host talks to its agents with ACP or anything else
("a mutex over ACP", `docs/guide/ahp-and-acp.md`).

- State sync instead of an event stream. Everything is a URI channel (`ahp-root://`,
  `ahp-session:/<id>`, `ahp-chat:/<id>`, terminals, changesets, automations, search, OTLP).
  A client subscribes, gets a snapshot, then ordered actions with a `serverSeq`.
- Host and clients run the same pure reducers. Clients apply their own actions at once; the
  host echoes or rejects them.
- Reconnect with the last seen `serverSeq`: missed actions or a new snapshot.
- Clients see display-ready state only: no tool schemas, no agent loop.
- JSON-RPC 2.0, in practice over WebSocket. Reference server: VS Code's agent host. Client
  libraries (types, reducers, client): Rust, TypeScript, Kotlin, Go, Swift, .NET. No Python.

## How it relates to the ACP server

agentpool is a host in AHP's sense, and the ACP server solves the same problem inside ACP v2
(`src/agentpool_server/acp_server/DETACHED_SESSIONS.md`, `MULTI_CLIENT.md`): sessions belong
to the server, clients are equal, the first answer to a permission request wins, a client
that joins gets a replay. The semantics match; the wire model differs.

| | ACP server | AHP |
|---|---|---|
| Catching up | replay of the history and the running turn, then `state_update` | snapshot plus actions from `serverSeq` |
| Permission request | a JSON-RPC request to every client, the others get `$/cancel_request` | state; any client dispatches `chat/toolCallConfirmed`, later ones are rejected |
| Who answered, session deleted | the others are not told (known limits in `MULTI_CLIENT.md`) | in the state, `root/sessionRemoved` |
| Optimistic UI | none | write-ahead with reconciliation |
| Slow client | own outbox, detached after 60 s | windowed delivery with credit (experimental) |
| Client's MCP servers | MCP over ACP | client plugin customizations |

The known limits of `MULTI_CLIENT.md` come from ACP requests belonging to one connection.
Those are the cases AHP has in shared state.

## Why it could be worth it

- Clients for free: VS Code's Agent Sessions UI, phone clients (Hostline), CLIs (AHPX, ahpc),
  for every agent type in a pool.
- A second protocol for the same session machinery shows what of it is ACP-shaped by
  accident (agentpool is where protocols get tried).
- If ACP's multi-client RFD (upstream PR #533) stays without a champion, AHP may become the
  way several clients share a session.

Against: the spec is large (about 460 KB of docs), shaped by VS Code and moving; a host has
to hold the state trees and run the reducers, and there is no Python implementation.

## Steps, cheapest first

1. **Bridge test, no code.** Put an existing AHP host for ACP agents
   ([ahp-acp-gateway](https://github.com/formulahendry/ahp-acp-gateway), or
   [hydra-ahp](https://github.com/smagnuso/hydra-ahp)) in front of `agentpool serve-acp` and
   open it in VS Code. Answers: is the client side good enough to care, and what gets lost on
   the way (tool call display, permissions, modes, subagents).
2. **Decide** after that. If the bridge is good enough, a page in the docs is all it takes.
3. **Native `ahp_server`** next to `acp_server`, on the same sessions (`served_turns`,
   attach / detach). Minimal host per AHP's doctrine: root, session and chat channels,
   session creation, turns. Types generated from the published JSON Schemas
   (`schema/*.schema.json`, as `scripts/generate_open_responses_models.py` does for Open
   Responses). The reducers have to be ported; the repo's fixtures (`types/test-cases/`,
   about 500 reducer and round-trip cases, used by every official client) are the test suite
   for that.

When something is built: a row in the Specs table of `AGENTS.md` and a `[[watch]]` in
`.repodeck.toml`.

## Open

- Which agentpool concepts have no place in AHP's state (modes, quota, subagent trees), and
  whether `_meta` is enough for them.
- AHP has several chats per session; agentpool has one conversation per session.
- agentpool-rs is an ACP v2 client. Speaking AHP there as a client (official Rust crates
  `ahp`, `ahp-types`, `ahp-ws`) is a separate idea: it would reach VS Code's agent host and
  other AHP hosts.
