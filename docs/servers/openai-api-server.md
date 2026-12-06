---
title: OpenAI API Server
description: OpenAI-compatible API server for an AgentPool agent
icon: material/api
---

# OpenAI API Server

`serve-api` serves one agent of the pool over the OpenAI APIs, so OpenAI SDKs and chat
clients (Open WebUI, LibreChat, LangChain, ...) can talk to it:

```
GET  /v1/models              -> The agent and its model choices
POST /v1/responses           -> Open Responses: conversations kept on the server
WS   /v1/responses           -> Open Responses over a WebSocket (response.create messages)
POST /v1/responses/compact   -> A conversation, compacted into a window to continue from
POST /v1/chat/completions    -> Chat Completions (compatibility: stateless)
```

`/v1/responses` implements [Open Responses](https://www.openresponses.org/specification)
(spec release 2026-04-24) over HTTP and SSE and over a WebSocket, a superset of OpenAI's
Responses API. Errors
are error objects (`{"error": {"message", "type", "param", "code"}}`) on every endpoint.

The agent is fixed when the server starts: the pool's main agent (`--agent` picks another).
It runs with all its tools, on the server.

## Quick Start

```bash
# Run with default settings
agentpool serve-api config.yml

# Serve a specific agent, with an API key
agentpool serve-api config.yml --agent coder --api-key "$KEY"

# Reachable from other machines: an API key is required
agentpool serve-api config.yml --host 0.0.0.0 --api-key "$KEY"

# Allow a browser app on another origin to call the API
agentpool serve-api config.yml --api-key "$KEY" --cors-origin https://app.example.com
```

See [`serve-api`](../cli/serve-api.md) for all CLI options, and [Docker](docker.md) for the
container image.

## Models

`GET /v1/models` lists the agent itself first, then the models it can run with: what
`get_available_models()` of the agent returns (the models of a Claude Code or Codex
agent; for a native agent the models of its configured `providers`), as provider-qualified
ids such as `openai:gpt-5-mini`. The agent's configured model is always listed.

A request's `model` picks the model of that turn:

| `model` | The turn runs with |
|---|---|
| omitted, or the agent's name | the agent's configured model |
| a listed id | that model |
| anything else | nothing: HTTP 400 |

A native agent without `providers` offers every model of models.dev; set `providers` to
the ones you have keys for, so the list stays short and clients only see models that work.

## Responses API

```
POST /v1/responses
```

Each conversation is a session on the server, stored in the history like the sessions of the
other servers. A response's `id` names a point in it, and `previous_response_id` continues
from there:

| `previous_response_id` | The turn runs in |
|---|---|
| omitted | a new conversation |
| the latest response of a conversation | that conversation |
| an older response | a new branch from that point (the original stays as it was) |
| the latest response while a turn of it is still running | a new branch, so two clients never mix one history |

Response ids keep working after a restart (the history comes from storage). Agents with one
native session (AG-UI, Antigravity, OpenCode) continue only from the latest response (HTTP
409 otherwise), as does Claude Code for branches (it forks whole sessions only).

```json
{
  "model": "assistant",
  "input": "Tell me a story about a robot.",
  "previous_response_id": "resp_..."
}
```

- `input` is a string, or a list of messages ending with a user message. Messages before it
  start a new conversation as its history (a native agent's history; other agents get them
  as a transcript with the prompt).
- `instructions` (and system or developer messages in `input`) apply to that turn only. Agents
  that take session instructions (native, Claude Code, Codex) get them as such; others get
  them with the prompt. A client sending the same instructions with every turn keeps the
  provider's prompt cache.
- `store: false` runs the turn without adding it to the conversation; its response id can't be
  continued.
- `stream: true` streams Responses events; the response id is known from the first event.
- `stream: true` ends with `response.completed`, or with an `error` event and
  `response.failed` when the turn fails.
- Reasoning (the model's thinking) appears as `reasoning` items.
- Not supported (HTTP 400, rather than silently ignored): `background`, `text.format`
  other than text (the agent decides its output type), `tool_choice` other than `auto` (the
  agent decides which tools it calls), and `item_reference` input items.
- Sampling settings (`temperature`, `top_p`, `max_output_tokens`, `max_tool_calls`, ...)
  are accepted and ignored: clients send them by default, and the agent's own model
  settings apply. The response echoes them as sent.

### Client function tools

A request's function `tools` are tools the model can call and the client runs (native
agents). The turn waits for the client, as it waits for a tool confirmation: the response
ends with the calls as `function_call` items, and the client sends their results as
`function_call_output` items in its next request (with `previous_response_id`, or by
`call_id` alone). That request's response is the rest of the same turn:

```json
{
  "previous_response_id": "resp_...",
  "input": [{"type": "function_call_output", "call_id": "call_1", "output": "sunny"}]
}
```

All calls a response asked for are answered at once. A turn without the results within
`--client-tool-timeout` seconds (default 600) is cancelled, as nobody reads the rest of
it: the conversation goes on after the interrupted turn (late results are rejected, a new
message continues it). Stopping the server cancels the turns still waiting. Function calls and results of earlier turns in `input` (a
client replaying its conversation) are context, as text.

### Tool calls

The agent's own tools run on the server. Their calls are items of the response, by
default Open Responses extension items:

```json
{
  "type": "agentpool:tool_call",
  "id": "call_...",
  "status": "completed",
  "name": "read",
  "arguments": "{\"path\": \"README.md\"}",
  "output": "...",
  "error": null
}
```

Streamed, each call is a `response.output_item.added` (`in_progress`) and a
`response.output_item.done` (`completed` or `failed`). Clients built for OpenAI's API
know `mcp_call` items instead: the OpenAI SDKs get those (recognized by their
`X-Stainless-*` headers), and the `X-AgentPool-Tool-Items` header (`agentpool` or `openai`)
picks either explicitly. Compaction of the agent's context streams as an
`agentpool:compaction` event, which clients may ignore.

### Compaction

`POST /v1/responses/compact` (`model` required) takes a conversation (`input`, and or
`previous_response_id`) and returns it compacted: one `compaction` item, whose
`encrypted_content` holds the conversation with all but the last messages summarized by
`model`. Send the item back as `input` (before the next user message) to continue from it.
Native agents only (other agents keep the conversation in their backend).

### WebSocket

The same API over a WebSocket at `/v1/responses` (`ws://localhost:8000/v1/responses`). Each
message `{"type": "response.create", ...}` takes the body of a `POST /v1/responses`
(without `stream`, `stream_options` and `background`) and is answered with the events of a
streamed response, one JSON message each. A connection runs one response at a time, in the
order its messages arrive; open several connections to run responses in parallel.

```json
{"type": "response.create", "model": "assistant", "input": "Hello!"}
```

- `previous_response_id` continues a conversation as over HTTP, and the results of client
  tool calls go on with the waiting turn.
- The connection's most recent response, if it was `store: false`, can be continued on
  that connection, and only there: the connection keeps its conversation (as text, with
  client tool calls and results), nothing is stored. A continuation of it that fails, a
  later response, or another connection gets `previous_response_not_found`. A `store:
  false` turn waiting for client tool results belongs to its connection too, and closing
  the connection cancels it.
- Closing the connection cancels the response running on it.
- Errors before a response starts are error envelopes, after which the connection stays
  open: `{"type": "error", "status": 400, "error": {"code", "message", "param"}}`.
- A connection lasts 60 minutes, then ends with `websocket_connection_limit_reached`
  (after the response running then); open a new one.

## Chat Completions

```
POST /v1/chat/completions
```

Kept for clients that only speak Chat Completions. It is stateless: the client sends the
whole conversation every time, and nothing is stored. System messages are the turn's
instructions, earlier messages its context (as for `input` above), the last message, which
must be a user message, its prompt. The agent's tool calls stream as text. Use
`/v1/responses` for anything beyond that: server-side conversations, tool call items.

System and developer messages are instructions. The last message may carry images
(`image_url`, also as `data:` URLs) and files (`file` with `file_data`); earlier messages
count with their text. Fields the agent doesn't use (`temperature`, `top_p`, `user`,
`seed`, ...) are ignored; `n` other than 1, a `response_format` other than text and client
`tools` (use `/v1/responses`) are rejected. Streamed, a failing turn ends with an error
object, and `stream_options.include_usage` adds a final usage chunk.

```json
{
  "model": "assistant",
  "messages": [
    {"role": "system", "content": "Answer briefly."},
    {"role": "user", "content": "Hello!"}
  ],
  "stream": false
}
```

## Authentication and security

With an API key, every endpoint (including `GET /v1/models`) requires it in the
`Authorization` header (compared in constant time):

```bash
curl -X POST http://localhost:8000/v1/responses \
  -H "Authorization: Bearer your-secret-key" \
  -H "Content-Type: application/json" \
  -d '{"input": "Hi"}'
```

The server runs the agent with all its tools, so it is locked down by default:

- **Host**: binds `localhost` by default. Without an `api_key` (CLI: `--api-key` or
  `AGENTPOOL_API_KEY`) the server refuses to start on a non-loopback host.
- **No key**: on a loopback host the API needs no authentication.
- **CORS**: off by default, so web pages on other origins cannot call the API (a
  local key-less server would otherwise let any website drive the agent). Allow specific
  origins with `cors_origins` / `--cors-origin`; `"*"` requires an API key. Credentials
  mode is never enabled (the key is a header, not a cookie).
- **WebSockets**: browsers don't apply CORS to them, so the server checks the `Origin`
  header itself: a page may connect only from an origin allowed for CORS. Clients that
  aren't browsers send no origin. The API key goes in the `Authorization` header of the
  handshake; a connection without it gets an error envelope and is closed.

## Programmatic Usage

```python
import anyio

from agentpool import Agent, AgentPool
from agentpool_server.openai_api_server import OpenAIAPIServer


async def main():
    async with AgentPool() as pool:
        await pool.add_agent(Agent("assistant", model="openai:gpt-5-mini"))
        server = OpenAIAPIServer(
            pool,
            host="0.0.0.0",  # non-loopback hosts require an api_key
            port=8000,
            api_key="your-secret-key",
            cors_origins=["https://app.example.com"],  # default: no CORS
        )
        async with server, server.run_context():
            await anyio.sleep_forever()


anyio.run(main)
```

## Client Integration

### OpenAI Python Client

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="your-secret-key")

first = client.responses.create(input="Name three robots.")
print(first.output_text)
follow_up = client.responses.create(
    input="Which one is the oldest?", previous_response_id=first.id
)
print(follow_up.output_text)
```

Chat Completions, streamed:

```python
stream = client.chat.completions.create(
    model="assistant",
    messages=[{"role": "user", "content": "Tell me a story"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

### LangChain

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(base_url="http://localhost:8000/v1", api_key="your-secret-key", model="assistant")
response = llm.invoke("What is the meaning of life?")
```

## API Documentation

The server provides interactive API documentation:

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`
