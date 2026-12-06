# Proposal: `Turn` as the unit of results and storage

Status: draft (2026-12-07), not started

## Goal

A `ChatMessage` is one entry of a conversation (a prompt, an answer). Everything about a run
(the model exchange with its tool calls, usage, cost, outcome, timing, child turns) belongs
to the `Turn` that already exists in `agentpool/turns.py`, and `Turn` is what agents return
and storage keeps.

Codex models it this way (thread → turn → items: the user message, reasoning, tool calls and
the answer are items of one turn), and GitHub Copilot similarly.

## Where agentpool is today

`ChatMessage` does two jobs:

- **A conversation entry**: `content`, `role`, `message_id`, `parent_id`, `session_id`,
  `timestamp`, `name`.
- **The carrier of a whole run**, on the final answer: `messages` holds the run's entire
  pydantic-ai exchange, *starting with the request that carried the prompt*; `usage` is a
  `RunUsage`; `response_time`, `cost_info`, `finish_reason` describe the run.

Consequences:

- **Storage keeps a turn as its final message.** A restored conversation gets its prompts
  back from the answers' `messages`. A final message without them loses the prompt: the
  interrupted-turn bug fixed in 5c66bd21e (a cancelled native turn was stored without its
  exchange).
- **`split_exchange`** (`agents/base_agent.py`) exists so the prompt isn't in the history
  twice: the user entry gets the request, the answer the rest.
- **The turn's data is smuggled into the answer**: `Turn` is built at the end of a run
  (`agents/runtime.py`) and stored as `metadata["turn"]` of the answer
  (`TURN_METADATA_KEY`), not as a record of its own.
- **Two result types for one thing**: `AgentResponse` (agent name, message, timing, an error
  string; 16 uses in 4 files) and `TeamResponse` (a list of them; 11 uses in 5 files)
  duplicate what `Turn` has with a typed `outcome`, usage, cost and the turn tree.
- **`messages` and `associated_messages`** have the same docstring and different types
  (pydantic-ai `ModelMessage`s vs `ChatMessage`s); `associated_messages` has one use
  (`delegation/teamrun.py`), which the turn tree (`children`) covers.
- The class docstring ("Common message format for all UI types") is from an earlier era.

`ChatMessage` keeps its name: it is a message of a conversation (440 uses in 71 files,
public API). `AgentRun` would be wrong for prompts, collides with pydantic-ai's `AgentRun`,
and the concept exists already as `Turn`.

## Target

```
Session ── Turn ── prompt: ChatMessage (role="user")
              ├── exchange: list[ModelMessage]   # the model requests and responses, once
              ├── result: ChatMessage | None     # the answer (role="assistant")
              ├── outcome, usage, cost, started_at, duration
              └── parent / children: the turn tree (subagents, routing)
```

- `ChatMessage`: content, role, ids, session, timestamp, name, model and provider details of
  the answer. No `messages` (or renamed `model_messages` while it moves), no run usage.
- `Turn`: owns the exchange, usage and cost, and is what `run()` / `run_stream()`'s final
  event return, what teams return (a turn with child turns), and what storage keeps.
- The history (`MessageHistory`) is built from turns: prompt, exchange, answer, without
  `split_exchange`.

## Steps

Each one is a release of its own, with the tests of the step and nothing else changing:

1. **Cleanups without behavior change**: precise docstrings for `ChatMessage` and its
   fields; remove `associated_messages` (its one use moves to the turn tree).
2. **`Turn` as the result type**: `AgentResponse` and `TeamResponse` replaced by `Turn`
   (a team's turn has the members' turns as children). Deprecation aliases for one release.
3. **Storage keeps turns**: a turn record (SQL table, file provider records) with outcome,
   usage, cost, timing and parent; messages reference their turn. Migration: existing
   answers' `metadata["turn"]` becomes turn records. Providers that read another tool's
   history (Claude Code, Codex, Zed, T3, ACP) build turns from their entries.
4. **The exchange moves to `Turn`**: `ChatMessage.messages` goes (after a release where it
   is a deprecated alias), `split_exchange` with it; servers and converters that read
   `messages` read the turn.

## Open questions

- Streaming: `StreamCompleteEvent` carries the final message and the turn today; whether
  it carries only the turn afterwards (the message is `turn.result`).
- Protocol servers (ACP, OpenCode, Open Responses) map messages to their wire formats:
  which of them read `messages` today (139 uses of `.messages` in 56 files, many of them
  pydantic-ai's own) and need the turn instead.
- External agents (Claude Code, Codex) report usage per turn already; native agents per
  request: whether `Turn.usage` stays the turn's own usage only (as now) with children
  summed on demand.
