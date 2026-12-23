# Several clients on one session

Status: built 2026-12-23. An editor starts a session, a phone joins it, both see the same
turn, either answers the permission request. Builds on `DETACHED_SESSIONS.md` (sessions
belong to the server, connections attach to them), which allowed one connection at a time.

## What ACP says

- v2 leaves it to the agent whether a session can be active on several connections
  (session-setup, "Session lifecycle"; upstream #2689). v1 doesn't cover it.
- The v2 update stream carries what an onlooker needs: every inserted prompt comes as a
  `user_message`, every turn change as a `state_update`. Only the client that prompted gets
  the `session/prompt` response.
- A permission request or elicitation is a JSON-RPC request, so it belongs to one
  connection. ACP has no rule for sharing one. `$/cancel_request` withdraws it: the client
  should dismiss its prompt.
- The RFD "Multi-Client Session Attach" (upstream PR #533, open, no champion) proposes
  `session/attach` / `session/detach`, equal clients without roles, and first answer wins.
  We follow its semantics but not its methods: `session/resume` and `session/close` do the
  same in v2, so every v2 client can join without knowing about it.

## Behaviour

1. **Joining.** `session/resume` attaches the connection, with `replayFrom` after a replay
   of the conversation so far (the running turn's part included). The connections already
   attached stay and notice nothing. A `session/prompt` from a connection that isn't
   attached joins it too, without replay. If the request that joins fails or is cancelled,
   the connection is not attached.
2. **Equal clients.** Each one gets every update, and each may prompt, steer, cancel, change
   options, rename or delete. There is no read-only role: a client that only wants to watch
   doesn't act.
3. **Requests for the user go to every client**, also to one that joins while they wait.
   The first answer counts, whatever it is: a user who dismisses the prompt (`cancelled`)
   has answered. The others get `$/cancel_request`.
4. **Failing to answer is not an answer.** A client that returns an error (it doesn't
   implement the method) drops out. The asker gets the error only if every attached client
   failed. If one that was being asked goes away instead (a laptop that sleeps), the request
   waits for the next client that can answer, also while others that can't are attached. A
   client that wants to stay out of permission requests should
   return an error or leave them open, not answer `cancelled`.
5. **Elicitations take the form each client supports.** Clients with the capability get
   `elicitation/create`, the others the same question as a permission request (yes / no, the
   enum's values, accept / decline). A URL elicitation has no such form: clients without
   `elicitation.url` aren't asked, and if there is no other it is declined at once.
   `elicitation/complete` goes to the client that accepted; if its connection is gone, to
   all attached ones.
6. **Leaving.** `session/close` ends the session on that connection only, while others are
   attached: its requests are withdrawn, its prompts not inserted yet are answered with
   `-32800`, and if a turn runs it gets a cancelled `idle` (a v1 client's `session/prompt`
   waits for one). The turn goes on for the others. The last client's `session/close` stops the work, as before.
   A dropped connection leaves too, but its queued prompts stay (as before).
7. **Deleting** (`session/delete`) ends the session for everyone. ACP has no notification
   for that: the others learn it from the `-32002` of their next request.
8. **Client MCP servers** (`"type": "acp"`) are reached over the connection that offered them
   last, so a client that reconnects gets them back while its old connection still looks
   open. When it goes, the next older connection offering the same name takes over; with none
   left their calls fail with a clear tool error.
9. **A slow client** holds up nobody: each connection has its own outbox, and one that takes
   nothing for 60 s is detached.

The idle timeout runs only while no connection is attached; the timeout of an unanswered
request only while no attached client is being asked.

A client that reconnects before its old connection is noticed to be gone now has two
connections attached for a while. That is harmless: the old one is detached when its writes
fail or stall.

## Decisions

- **First answer wins, `cancelled` included.** Alternative: a dismissal only hides the
  prompt on that client. Then the user who dismissed it waits for a turn that waits for
  somebody else, without seeing why.
- **URL elicitations go to all capable clients.** The spec ties completion to the connection
  the elicitation was issued on when there is no authenticated user. Here the MCP server
  completes it by its own `elicitationId`, and all clients of a server share its login, so
  they are one user.
- **Nobody is told who answered.** The others see their request withdrawn, then `running` and
  the tool call going on (or rejected). The RFD's `permission_resolved` would name the
  client and the choice: worth adding once it is in the protocol.
- **Two clients opening a stored session together:** the first restores it, the other one
  waits (`ACPSessionManager.opening`) and then joins. It waits for the restoring only, not
  until the first one has read its replay. If restoring fails, the session is closed again
  and the next one restores it.

## Code

`client_link.py`: `Viewer` (an attached connection: outbox, MCP servers it offers),
`ClientRequests` (asks every connection, first answer wins). `session.py`: `ACPSession`
`attach` / `detach` / `connections`, `_route_acp_mcp_servers`, `create_elicitation`.
`acp_agent.py`: `resume_session`, `close_session`, `_refuse_elsewhere`. `input_provider.py`:
`_elicitation_fallback`. Tests: `tests/servers/acp_server/test_multi_client.py`.

## Known limits

- **v1 clients** see the prompts of others (aclientp 0.21), but not their own again: a v1
  client shows those itself. While one of its own prompts waits, another client's message
  may reach it a moment later than a v2 client, before the agent's next output.
- `configOptions` in a `session/resume` of an active session are ignored (as before).
- One process: clients must connect to the same server (WebSocket or HTTP; stdio has one
  client by nature).
