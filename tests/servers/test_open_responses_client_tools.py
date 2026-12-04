"""Client function tools: the turn waits for the client's results, across responses."""

import asyncio
import json
from typing import TYPE_CHECKING, Any

from httpx2 import ASGITransport, AsyncClient
from pydantic_ai import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
import pytest

from agentpool import Agent, AgentPool
from agentpool.models.manifest import AgentsManifest
from agentpool_server.openai_api_server.server import OpenAIAPIServer


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


WEATHER_TOOL = {
    "type": "function",
    "name": "get_weather",
    "description": "Get the current weather for a location",
    "parameters": {
        "type": "object",
        "properties": {"location": {"type": "string"}},
        "required": ["location"],
    },
}


def _returns(messages: list[ModelMessage]) -> list[str]:
    return [
        str(part.content)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


def weather_model() -> FunctionModel:
    """Calls get_weather once, then answers with what the call returned."""

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if returns := _returns(messages):
            return ModelResponse(parts=[TextPart(f"It is {returns[-1]}")])
        call = ToolCallPart("get_weather", {"location": "Paris"}, tool_call_id="call_1")
        return ModelResponse(parts=[call])

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if returns := _returns(messages):
            yield f"It is {returns[-1]}"
            return
        args = json.dumps({"location": "Paris"})
        yield {0: DeltaToolCall("get_weather", args, tool_call_id="call_1")}

    return FunctionModel(reply, stream_function=stream)


async def _server(timeout: float = 30.0) -> tuple[AgentPool, OpenAIAPIServer]:
    pool = AgentPool(AgentsManifest.model_validate({}))
    await pool.__aenter__()
    await pool.add_agent(Agent(name="weather", model=weather_model()))
    return pool, OpenAIAPIServer(pool, client_tool_timeout=timeout)


@pytest.fixture
async def server() -> AsyncIterator[OpenAIAPIServer]:
    pool, server = await _server()
    try:
        yield server
    finally:
        await pool.__aexit__(None, None, None)


def client_for(server: OpenAIAPIServer) -> AsyncClient:
    transport = ASGITransport(app=server.app, raise_app_exceptions=False)
    return AsyncClient(transport=transport, base_url="http://localhost:8000")


def sse_events(text: str) -> list[dict[str, Any]]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


def text_of(body: dict[str, Any]) -> str:
    messages = [item for item in body["output"] if item["type"] == "message"]
    return messages[-1]["content"][0]["text"]


async def _ask(client: AsyncClient, **extra: Any) -> dict[str, Any]:
    body = {"input": "Weather in Paris?", "tools": [WEATHER_TOOL], **extra}
    response = await client.post("/v1/responses", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _result(call_id: str, output: str) -> dict[str, Any]:
    return {"type": "function_call_output", "call_id": call_id, "output": output}


async def test_a_client_tool_call_ends_the_response_with_a_function_call(
    server: OpenAIAPIServer,
) -> None:
    async with client_for(server) as client:
        first = await _ask(client)
    assert first["status"] == "completed"
    calls = [item for item in first["output"] if item["type"] == "function_call"]
    assert len(calls) == 1
    call = calls[0]
    assert call["name"] == "get_weather"
    assert call["call_id"] == "call_1"
    assert json.loads(call["arguments"]) == {"location": "Paris"}
    assert not any(item["type"] == "message" for item in first["output"])


async def test_the_clients_result_continues_the_same_turn(server: OpenAIAPIServer) -> None:
    async with client_for(server) as client:
        first = await _ask(client)
        second = await client.post(
            "/v1/responses",
            json={"previous_response_id": first["id"], "input": [_result("call_1", "sunny")]},
        )
    assert second.status_code == 200, second.text
    body = second.json()
    assert text_of(body) == "It is sunny"  # The model got the client's result
    assert body["id"] != first["id"]
    assert body["previous_response_id"] == first["id"]


async def test_results_find_their_turn_without_previous_response_id(
    server: OpenAIAPIServer,
) -> None:
    async with client_for(server) as client:
        first = await _ask(client)
        echoed = [item for item in first["output"] if item["type"] == "function_call"]
        replay = [
            {"role": "user", "content": "Weather in Paris?"},
            *echoed,
            _result("call_1", "rainy"),
        ]
        second = await client.post("/v1/responses", json={"input": replay})
    assert second.status_code == 200, second.text
    assert text_of(second.json()) == "It is rainy"


async def test_the_conversation_continues_after_the_turn(server: OpenAIAPIServer) -> None:
    async with client_for(server) as client:
        first = await _ask(client)
        second = await client.post(
            "/v1/responses",
            json={"previous_response_id": first["id"], "input": [_result("call_1", "sunny")]},
        )
        third = await client.post(
            "/v1/responses",
            json={"previous_response_id": second.json()["id"], "input": "Thanks!"},
        )
    assert third.status_code == 200, third.text


async def test_streamed_responses_split_at_the_wait(server: OpenAIAPIServer) -> None:
    async with client_for(server) as client:
        first = await client.post(
            "/v1/responses",
            json={"input": "Weather?", "tools": [WEATHER_TOOL], "stream": True},
        )
        first_events = sse_events(first.text)
        response_id = first_events[-1]["response"]["id"]
        second = await client.post(
            "/v1/responses",
            json={
                "previous_response_id": response_id,
                "input": [_result("call_1", "foggy")],
                "stream": True,
            },
        )
    first_types = [e["type"] for e in first_events]
    assert first_types[0] == "response.created"
    assert first_types[-1] == "response.completed"
    call_items = [e["item"] for e in first_events if e["type"] == "response.output_item.done"]
    assert [item["type"] for item in call_items] == ["function_call"]
    second_events = sse_events(second.text)
    assert second_events[-1]["type"] == "response.completed"
    assert text_of(second_events[-1]["response"]) == "It is foggy"


async def test_a_new_message_to_a_waiting_response_is_409(server: OpenAIAPIServer) -> None:
    async with client_for(server) as client:
        first = await _ask(client)
        response = await client.post(
            "/v1/responses", json={"previous_response_id": first["id"], "input": "Hello?"}
        )
        await client.post(  # Let the turn finish
            "/v1/responses",
            json={"previous_response_id": first["id"], "input": [_result("call_1", "x")]},
        )
    assert response.status_code == 409, response.text


async def test_results_for_other_calls_are_rejected(server: OpenAIAPIServer) -> None:
    async with client_for(server) as client:
        first = await _ask(client)
        wrong = await client.post(
            "/v1/responses",
            json={"previous_response_id": first["id"], "input": [_result("call_9", "x")]},
        )
        await client.post(
            "/v1/responses",
            json={"previous_response_id": first["id"], "input": [_result("call_1", "x")]},
        )
    assert wrong.status_code == 400, wrong.text


async def test_a_call_without_a_result_times_out_into_an_error_for_the_model() -> None:
    pool, server = await _server(timeout=0.05)
    try:
        async with client_for(server) as client:
            first = await _ask(client)
            await asyncio.sleep(0.3)  # The call times out; the turn ends on its own
            late = await client.post(
                "/v1/responses",
                json={"previous_response_id": first["id"], "input": [_result("call_1", "x")]},
            )
    finally:
        await pool.__aexit__(None, None, None)
    assert late.status_code == 400, late.text
    assert "No turn waits" in late.json()["error"]["message"]
