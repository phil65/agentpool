# Agent Host Protocol server

`agentpool serve-ahp`. For users: `docs/servers/ahp-server.md`. Spec:
https://microsoft.github.io/agent-host-protocol/, pinned in `_spec.py`.

AHP synchronizes state. Every session and chat is a channel with a state. A client gets a
snapshot of it, then numbered actions, and computes the state with the same reducers as the
server. So what the server shows is always an action, never a message of its own kind.

| File | What it does |
|---|---|
| `models.py`, `_spec.py` | Generated (`scripts/generate_ahp_models.py`) |
| `reducers/` | The spec's reducers, tested with its own cases (`tests/fixtures/ahp/`) |
| `wire.py` | JSON, errors, versions, URIs |
| `channels.py` | States, `serverSeq`, the log for reconnecting clients, subscribers |
| `connection.py` | One client: JSON-RPC, handshake, its outbox |
| `host.py` | Sessions (create, load, list, delete), requests, active clients |
| `session.py` | One session: which actions it takes, its turns, its summary |
| `turn.py` | Agent events to actions; `history.py` does the same with stored messages |
| `interactions.py` | Tool confirmations and questions |
| `catalog.py` | Agents, models and settings as providers and config schemas |
| `content.py`, `prompt.py` | Files for clients, attachments of clients |

## Decisions

- **An action is applied first, then it has its effect.** A stopped turn is over in the chat at
  once; the agent ends when it can, and the next turn waits for that. What the old run still
  says is dropped.
- **Refused actions go back to their sender only**, with `rejectionReason`. The first answer to a
  tool call or question counts, later ones are refused.
- **A session is stored with its first turn.** VS Code creates sessions ahead and may never use
  them.
- **Steering splits a turn.** AHP has no user message within a turn, so the turn completes and
  another starts with the message. Completing a turn cancels its running tools, so the split
  waits until none runs.
- **`serverSeq` starts at the clock's milliseconds.** A client of an earlier run then never gets a
  replay of numbers that mean something else now; it gets snapshots.
- **No action changes a chat's title**, so the chat's state is changed silently and the session's
  `session/chatUpdated` tells the clients.

## VS Code

Learned from the notes of [hydra-ahp](https://github.com/smagnuso/hydra-ahp), not tried yet:

- It takes a session's provider from the URI's scheme, so provider IDs are URI schemes.
- It derives the default chat's URI from the session's (`default_chat_uri`).
- It may only offer version 0.9.0, and `reconnect` names no version: the host remembers it, and
  actions a version doesn't have aren't sent.
- It can't send headers, so the token comes in the URL.
- It sends settings of its own along with ours; those are ignored.
- It opens a terminal for each session and shows an error if that fails.
