# Agent Host Protocol (AHP) server

Status: first slice built on 2026-12-30 (`agentpool serve-ahp`, spec 1.1.0). How it works:
`src/agentpool_server/ahp_server/README.md`; what is left: `BACKLOG.md`. Below is why, and what
the plan got wrong.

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

## What was built

The plan was to try a bridge first (an existing AHP host in front of `serve-acp`), then to
decide. We went straight to a server: the known bridges speak ACP v1 with one process and one
chat per session, so they would have shown nothing of several clients or steering.

The server has the root, session and chat channels: list agents, create a session, stream a
turn, approve tools, answer questions, queue and steer, reconnect. Models are generated from the
spec's JSON Schemas, the reducers are ported and pass the spec's cases for these channels.

It is not built on `served_turns`, as this note first said: that is for clients that continue
a conversation with a new request. Its design is closer to the OpenCode server's, with
numbered events that a client can catch up on.

## Open questions, answered

- **Modes** are settings of the session (`SessionState.config`), reasoning effort an option of
  the model. Quota has no place in the state.
- **Subagents** fit chats of their own whose `origin` is the tool call that started them. Not
  built yet; it is also the use for several chats per session.
- **VS Code** needs more than AHP's minimal host: see the server's README. It hasn't been tried.

## Still an idea

agentpool-rs is an ACP v2 client. Speaking AHP there as a client (official Rust crates `ahp`,
`ahp-types`, `ahp-ws`) would reach VS Code's agent host and other AHP hosts.
