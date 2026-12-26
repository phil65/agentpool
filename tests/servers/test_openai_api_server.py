"""Tests for the OpenAI-compatible API server (issue #46 and the dead-endpoint bug N1)."""

import asyncio
import json
from typing import TYPE_CHECKING, Any

import anyenv
from httpx2 import ASGITransport, AsyncClient
from pydantic_ai.models.function import FunctionModel
import pytest

from agentpool import AgentPool
from agentpool.models.manifest import AgentsManifest
from agentpool_server.openai_api_server.server import OpenAIAPIServer


if TYPE_CHECKING:
    from collections.abc import MutableMapping

MANIFEST: dict[str, Any] = {
    "agents": {"helper": {"type": "native", "model": "test"}},
    "storage": {"providers": [{"type": "memory"}]},
}
KEY = "s3cret"
AUTH = {"Authorization": f"Bearer {KEY}"}
CHAT = {"model": "helper", "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture
async def pool():
    async with AgentPool(AgentsManifest.model_validate(MANIFEST)) as p:
        yield p


def client_for(server: OpenAIAPIServer) -> AsyncClient:
    transport = ASGITransport(app=server.app, raise_app_exceptions=False)
    return AsyncClient(transport=transport, base_url="http://localhost:8000")


def sse_data(text: str) -> list[str]:
    return [line[6:] for line in text.splitlines() if line.startswith("data: ")]


async def test_chat_completion_with_key(pool):
    server = OpenAIAPIServer(pool, api_key=KEY)
    async with client_for(server) as c:
        r = await c.post("/v1/chat/completions", headers=AUTH, json=CHAT)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["choices"][0]["message"]["content"]


async def test_chat_completion_streaming(pool):
    server = OpenAIAPIServer(pool, api_key=KEY)
    async with client_for(server) as c:
        r = await c.post("/v1/chat/completions", headers=AUTH, json={**CHAT, "stream": True})
    assert r.status_code == 200, r.text
    data = sse_data(r.text)
    assert data[-1] == "[DONE]"
    chunks = [anyenv.load_json(d, return_type=dict) for d in data[:-1]]
    text = "".join(ch["choices"][0]["delta"].get("content") or "" for ch in chunks)
    assert text
    assert not text.startswith("Error")
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong"}, {"Authorization": KEY}, {"Authorization": "Basic x"}],
)
async def test_auth_failures(pool, headers: dict[str, str]):
    server = OpenAIAPIServer(pool, api_key=KEY)
    async with client_for(server) as c:
        r = await c.post("/v1/chat/completions", headers=headers, json=CHAT)
        models = await c.get("/v1/models", headers=headers)
        # The key must not be accepted from the query string either
        query = await c.post(f"/v1/chat/completions?authorization=Bearer%20{KEY}", json=CHAT)
    assert r.status_code == 401
    assert models.status_code == 401
    assert query.status_code == 401


async def test_models_listing_requires_key(pool):
    server = OpenAIAPIServer(pool, api_key=KEY)
    async with client_for(server) as c:
        r = await c.get("/v1/models", headers=AUTH)
    assert r.status_code == 200
    assert r.json()["object"] == "list"
    assert r.json()["data"]


async def test_no_key_configured_needs_no_auth(pool):
    server = OpenAIAPIServer(pool)
    async with client_for(server) as c:
        r = await c.post("/v1/chat/completions", json=CHAT)
    assert r.status_code == 200, r.text


def test_non_loopback_host_requires_key(pool):
    with pytest.raises(ValueError, match="api_key"):
        OpenAIAPIServer(pool, host="0.0.0.0")
    with pytest.raises(ValueError, match="api_key"):
        OpenAIAPIServer(pool, cors_origins=["*"])
    OpenAIAPIServer(pool, host="0.0.0.0", api_key=KEY)
    OpenAIAPIServer(pool, host="127.0.0.1")


async def test_cors_off_by_default(pool):
    server = OpenAIAPIServer(pool)
    async with client_for(server) as c:
        r = await c.post(
            "/v1/chat/completions", headers={"Origin": "https://evil.example"}, json=CHAT
        )
    assert "access-control-allow-origin" not in r.headers


async def test_cors_allows_only_configured_origins_without_credentials(pool):
    server = OpenAIAPIServer(pool, cors_origins=["https://app.example"], api_key=KEY)
    preflight = {
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization,content-type",
    }
    async with client_for(server) as c:
        evil = await c.options(
            "/v1/chat/completions", headers={"Origin": "https://evil.example", **preflight}
        )
        good = await c.options(
            "/v1/chat/completions", headers={"Origin": "https://app.example", **preflight}
        )
    assert evil.headers.get("access-control-allow-origin") != "https://evil.example"
    assert good.status_code == 200
    assert good.headers["access-control-allow-origin"] == "https://app.example"
    assert "access-control-allow-credentials" not in good.headers


async def test_empty_messages_is_a_validation_error(pool):
    server = OpenAIAPIServer(pool)
    async with client_for(server) as c:
        r = await c.post("/v1/chat/completions", json={"model": "helper", "messages": []})
    assert r.status_code == 400
    error = r.json()["error"]  # The error object of Open Responses and OpenAI's API
    assert error["type"] == "invalid_request"
    assert error["param"] == "messages"


@pytest.mark.parametrize("stream", [False, True])
async def test_responses_bad_input_is_400(pool, stream: bool):
    server = OpenAIAPIServer(pool)
    async with client_for(server) as c:
        r = await c.post("/v1/responses", json={"model": "helper", "input": [], "stream": stream})
    assert r.status_code == 400, r.text


async def test_responses_continue_and_stream(pool):
    server = OpenAIAPIServer(pool)
    async with client_for(server) as c:
        r = await c.post("/v1/responses", json={"model": "helper", "input": "hi"})
        assert r.status_code == 200, r.text
        first_id = r.json()["id"]
        r = await c.post(
            "/v1/responses",
            json={"model": "helper", "input": "more", "previous_response_id": first_id},
        )
        assert r.status_code == 200, r.text
        streamed = await c.post(
            "/v1/responses", json={"model": "helper", "input": "hi", "stream": True}
        )
    assert streamed.status_code == 200
    assert "response.completed" in streamed.text


def test_openapi_schema_reads_auth_from_header_and_body_from_json(pool):
    schema = OpenAIAPIServer(pool, api_key=KEY).app.openapi()
    op = schema["paths"]["/v1/chat/completions"]["post"]
    params = {p["name"]: p["in"] for p in op.get("parameters", [])}
    assert params == {"authorization": "header"}
    assert "application/json" in op["requestBody"]["content"]


@pytest.mark.parametrize(
    ("path", "body"),
    [("/v1/chat/completions", CHAT), ("/v1/responses", {"model": "helper", "input": "hi"})],
)
async def test_a_plain_request_stops_its_turn_when_the_client_leaves(pool, path, body):
    """Its client may try again: the turns would run beside each other."""
    started = asyncio.Event()
    ended: list[str] = []

    async def answer(messages, info):
        started.set()
        try:
            await asyncio.sleep(60)
            yield "done"
        except asyncio.CancelledError:
            ended.append("cancelled")
            raise

    pool.get_agent("helper")._model = FunctionModel(stream_function=answer)
    server = OpenAIAPIServer(pool)
    messages: list[dict[str, Any]] = [
        {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}
    ]

    async def receive() -> dict[str, Any]:
        if messages:
            return messages.pop()
        await started.wait()
        return {"type": "http.disconnect"}

    async def send(message: MutableMapping[str, Any]) -> None: ...

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json"), (b"host", b"localhost")],
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 8000),
    }
    async with asyncio.timeout(20):
        await server.app(scope, receive, send)
        while not ended:  # A turn of /v1/responses ends in its own task
            await asyncio.sleep(0.01)
    assert ended == ["cancelled"]
