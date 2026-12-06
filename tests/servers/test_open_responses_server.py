"""`/v1/responses` as Open Responses: items, tool calls, errors, compaction."""

import base64
import json
from typing import TYPE_CHECKING, Any

from httpx2 import ASGITransport, AsyncClient
from pydantic_ai import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
import pytest
from tokonomics.model_discovery.model_info import ModelInfo

from agentpool import Agent, AgentPool
from agentpool.models.manifest import AgentsManifest
from agentpool_server.openai_api_server.open_responses.models import ResponseResource
from agentpool_server.openai_api_server.responses.inputs import (
    decode_compaction,
    encode_compaction,
)
from agentpool_server.openai_api_server.server import OpenAIAPIServer


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def lookup(city: str) -> str:
    """Look up the weather of a city."""
    return f"sunny in {city}"


async def _server(agent: Agent[Any, Any]) -> tuple[AgentPool, OpenAIAPIServer]:
    pool = AgentPool(AgentsManifest.model_validate({}))
    await pool.__aenter__()
    await pool.add_agent(agent)
    return pool, OpenAIAPIServer(pool)


@pytest.fixture
async def tools_server() -> AsyncIterator[OpenAIAPIServer]:
    """An agent with a tool, whose test model calls it, then answers "done"."""
    pool, server = await _server(Agent(name="tools", model="test:done", tools=[lookup]))
    try:
        yield server
    finally:
        await pool.__aexit__(None, None, None)


def client_for(server: OpenAIAPIServer, headers: dict[str, str] | None = None) -> AsyncClient:
    transport = ASGITransport(app=server.app, raise_app_exceptions=False)
    return AsyncClient(transport=transport, base_url="http://localhost:8000", headers=headers)


def sse_events(text: str) -> list[dict[str, Any]]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


async def test_a_response_is_a_valid_response_resource(tools_server: OpenAIAPIServer) -> None:
    async with client_for(tools_server) as client:
        response = await client.post("/v1/responses", json={"input": "weather?"})
    assert response.status_code == 200, response.text
    body = response.json()
    standard = {**body, "output": [i for i in body["output"] if ":" not in i["type"]]}
    ResponseResource.model_validate(standard)
    assert body["status"] == "completed"
    assert body["completed_at"] is not None
    assert body["error"] is None  # Required fields that may be null are there, as null
    assert "phase" not in body["output"][-1]  # Optional ones are left out


async def test_the_agents_tool_calls_are_agentpool_items(tools_server: OpenAIAPIServer) -> None:
    async with client_for(tools_server) as client:
        response = await client.post("/v1/responses", json={"input": "weather?"})
    output = response.json()["output"]
    calls = [item for item in output if item["type"] == "agentpool:tool_call"]
    assert len(calls) == 1
    call = calls[0]
    assert call["name"] == "lookup"
    assert call["status"] == "completed"
    assert "sunny" in call["output"]
    assert json.loads(call["arguments"]).keys() == {"city"}
    assert output[-1]["type"] == "message"
    assert output[-1]["content"][0]["text"] == "done"


@pytest.mark.parametrize(
    "headers",
    [{"X-AgentPool-Tool-Items": "openai"}, {"X-Stainless-Lang": "python"}],
    ids=["header", "openai-sdk"],
)
async def test_openai_clients_get_mcp_call_items(
    tools_server: OpenAIAPIServer, headers: dict[str, str]
) -> None:
    async with client_for(tools_server, headers) as client:
        response = await client.post("/v1/responses", json={"input": "weather?"})
    types = [item["type"] for item in response.json()["output"]]
    assert "mcp_call" in types
    assert "agentpool:tool_call" not in types


async def test_streamed_tool_calls_are_added_then_done(tools_server: OpenAIAPIServer) -> None:
    async with client_for(tools_server) as client:
        response = await client.post("/v1/responses", json={"input": "weather?", "stream": True})
    events = sse_events(response.text)
    sequence = [e["sequence_number"] for e in events]
    assert sequence == sorted(sequence)
    assert len(set(sequence)) == len(sequence)
    tool_events = [
        (e["type"], e["item"]["status"])
        for e in events
        if e.get("item", {}).get("type") == "agentpool:tool_call"
    ]
    assert tool_events == [
        ("response.output_item.added", "in_progress"),
        ("response.output_item.done", "completed"),
    ]
    completed = events[-1]
    assert completed["type"] == "response.completed"
    plain_output = [i["type"] for i in completed["response"]["output"]]
    assert plain_output == ["agentpool:tool_call", "message"]


async def test_a_failing_stream_ends_with_an_error_and_a_failed_response() -> None:
    def broken(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise RuntimeError("model exploded")

    async def broken_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise RuntimeError("model exploded")
        yield ""  # An async generator

    agent = Agent(name="broken", model=FunctionModel(broken, stream_function=broken_stream))
    pool, server = await _server(agent)
    try:
        async with client_for(server) as client:
            response = await client.post("/v1/responses", json={"input": "hi", "stream": True})
            plain = await client.post("/v1/responses", json={"input": "hi"})
    finally:
        await pool.__aexit__(None, None, None)
    events = sse_events(response.text)
    assert [e["type"] for e in events[-2:]] == ["error", "response.failed"]
    assert "model exploded" in events[-2]["error"]["message"]
    assert events[-1]["response"]["status"] == "failed"
    assert plain.status_code == 500
    assert plain.json()["error"]["type"] == "model_error"


async def test_errors_are_error_objects(tools_server: OpenAIAPIServer) -> None:
    async with client_for(tools_server) as client:
        unknown = await client.post(
            "/v1/responses", json={"input": "hi", "previous_response_id": "resp_nope"}
        )
        invalid = await client.post("/v1/responses", json={"input": 42})
        model = await client.post("/v1/responses", json={"input": "hi", "model": "gpt-9"})
    assert unknown.status_code == 404
    assert unknown.json()["error"]["type"] == "not_found"
    assert unknown.json()["error"]["param"] == "previous_response_id"
    assert invalid.status_code == 400
    assert invalid.json()["error"]["type"] == "invalid_request"
    assert model.json()["error"]["code"] == "model_not_found"


@pytest.mark.parametrize(
    ("extra", "param"),
    [
        ({"background": True}, "background"),
        ({"text": {"format": {"type": "json_object"}}}, "text.format"),
        ({"input": [{"type": "item_reference", "id": "msg_1"}]}, "input[0]"),
        ({"tool_choice": "required"}, "tool_choice"),
        ({"tool_choice": "none"}, "tool_choice"),
        ({"tool_choice": {"type": "function", "name": "lookup"}}, "tool_choice"),
    ],
)
async def test_unsupported_options_are_rejected(
    tools_server: OpenAIAPIServer, extra: dict[str, Any], param: str
) -> None:
    async with client_for(tools_server) as client:
        response = await client.post("/v1/responses", json={"input": "hi", **extra})
    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"].startswith(param)


# --- compaction --------------------------------------------------------------------------


def _text(part: UserPromptPart) -> str:
    if isinstance(part.content, str):
        return part.content
    return " ".join(item for item in part.content if isinstance(item, str))


def _prompts(messages: list[ModelMessage]) -> list[str]:
    return [
        _text(part)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]


def echo(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart(" | ".join(_prompts(messages)))])


async def echo_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield " | ".join(_prompts(messages))


def test_compaction_content_round_trips() -> None:
    from agentpool_server.openai_api_server.conversations import ContextMessage

    context = [ContextMessage("user", "a"), ContextMessage("assistant", "b")]
    assert decode_compaction(encode_compaction(context)) == context


async def test_a_compacted_window_continues_the_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = Agent(name="echo", model=FunctionModel(echo, stream_function=echo_stream))

    async def available() -> list[ModelInfo]:  # The summarizer the client names
        return [ModelInfo(id="summary", name="Summary", provider="test")]

    monkeypatch.setattr(agent, "get_available_models", available)
    pool, server = await _server(agent)
    turns = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}"} for i in range(8)
    ]
    try:
        async with client_for(server) as client:
            compacted = await client.post(
                "/v1/responses/compact", json={"model": "test:summary", "input": turns}
            )
            assert compacted.status_code == 200, compacted.text
            window = compacted.json()["output"]
            assert [item["type"] for item in window] == ["compaction"]
            follow_up = await client.post(
                "/v1/responses",
                json={"input": [*window, {"role": "user", "content": "next"}]},
            )
    finally:
        await pool.__aexit__(None, None, None)
    assert follow_up.status_code == 200, follow_up.text
    seen = follow_up.json()["output"][-1]["content"][0]["text"]
    assert "[Conversation Summary]" in seen  # The older turns, summarized
    assert "turn 4" in seen  # The recent ones, as they were
    assert "turn 0" not in seen
    assert seen.endswith("next")


async def test_compaction_needs_a_model(tools_server: OpenAIAPIServer) -> None:
    async with client_for(tools_server) as client:
        response = await client.post("/v1/responses/compact", json={"input": "x"})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "model"


# --- images and files ---------------------------------------------------------------------


async def test_inline_images_and_files_reach_the_model_as_binary_content() -> None:
    """``data:`` URLs and base64 file data are content, not URLs a provider must fetch."""
    seen: list[object] = []

    def record(messages: list[ModelMessage]) -> None:
        last = messages[-1]
        assert isinstance(last, ModelRequest)
        for part in last.parts:
            if isinstance(part, UserPromptPart) and not isinstance(part.content, str):
                seen.extend(part.content)

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        record(messages)
        return ModelResponse(parts=[TextPart("ok")])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        record(messages)
        yield "ok"

    png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 16).decode()
    pdf = base64.b64encode(b"%PDF-1.4 test").decode()
    content = [
        {"type": "input_text", "text": "what is this?"},
        {"type": "input_image", "image_url": f"data:image/png;base64,{png}"},
        {"type": "input_file", "file_data": f"data:application/pdf;base64,{pdf}"},
        {"type": "input_file", "file_data": pdf},
        {"type": "input_file", "file_data": base64.b64encode(b"notes").decode()},
    ]
    pool, server = await _server(
        Agent(name="files", model=FunctionModel(reply, stream_function=stream))
    )
    try:
        async with client_for(server) as client:
            ok = await client.post(
                "/v1/responses", json={"input": [{"role": "user", "content": content}]}
            )
            bad = await client.post(
                "/v1/responses",
                json={
                    "input": [
                        {
                            "role": "user",
                            "content": [{"type": "input_image", "image_url": "data:image/png,x"}],
                        }
                    ]
                },
            )
    finally:
        await pool.__aexit__(None, None, None)
    assert ok.status_code == 200, ok.text
    binaries = [c for c in seen if isinstance(c, BinaryContent)]
    assert [b.media_type for b in binaries] == [
        "image/png",
        "application/pdf",
        "application/pdf",
        "text/plain",
    ]
    assert bad.status_code == 400, bad.text
    assert bad.json()["error"]["param"] == "input"
