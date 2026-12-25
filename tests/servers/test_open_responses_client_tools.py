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


async def test_a_turn_without_results_is_cancelled_after_the_timeout() -> None:
    """Nobody reads the rest of the turn: it doesn't go on (and spend tokens) on its own."""
    pool, server = await _server(timeout=0.05)
    try:
        async with client_for(server) as client:
            first = await _ask(client)
            live = server.live_turns.for_response(first["id"])
            assert live is not None
            await asyncio.sleep(0.3)
            late = await client.post(
                "/v1/responses",
                json={"previous_response_id": first["id"], "input": [_result("call_1", "x")]},
            )
            assert live.turn.session is not None
            history = live.turn.session.history.get_history()
            assert not any("It is" in str(message.content) for message in history)
            # The conversation goes on after the interrupted turn
            again = await client.post(
                "/v1/responses", json={"previous_response_id": first["id"], "input": "Hi again"}
            )
    finally:
        await pool.__aexit__(None, None, None)
    assert late.status_code == 400, late.text
    assert "No turn waits" in late.json()["error"]["message"]
    assert again.status_code == 200, again.text


async def test_stopping_the_server_cancels_the_turns_waiting_for_their_clients(
    server: OpenAIAPIServer,
) -> None:
    async with client_for(server) as client:
        first = await _ask(client)
    live = server.live_turns.for_response(first["id"])
    assert live is not None
    name = f"turn-{live.turn.session_id}"
    (task,) = [t for t in asyncio.all_tasks() if t.get_name() == name]
    await server.shutdown()
    assert task.done()
    assert server.live_turns.for_response(first["id"]) is None


# --- regressions (issue #68) --------------------------------------------------------------


def scripted(*steps: list[ToolCallPart] | str) -> FunctionModel:
    """Plays ``steps``, one per model request: tool calls, or a text answer."""

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = steps[sum(isinstance(m, ModelResponse) for m in messages)]
        if isinstance(step, str):
            return ModelResponse(parts=[TextPart(step)])
        return ModelResponse(parts=list(step))

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        step = steps[sum(isinstance(m, ModelResponse) for m in messages)]
        if isinstance(step, str):
            yield step
            return
        yield {
            i: DeltaToolCall(part.tool_name, json.dumps(part.args), tool_call_id=part.tool_call_id)
            for i, part in enumerate(step)
        }

    return FunctionModel(reply, stream_function=stream)


async def _scripted_server(
    model: FunctionModel, tools: list[Any] | None = None
) -> tuple[AgentPool, OpenAIAPIServer]:
    pool = AgentPool(AgentsManifest.model_validate({}))
    await pool.__aenter__()
    await pool.add_agent(Agent(name="scripted", model=model, tools=tools or []))
    return pool, OpenAIAPIServer(pool)


def _weather(call_id: str, city: str) -> ToolCallPart:
    return ToolCallPart("get_weather", {"location": city}, tool_call_id=call_id)


async def test_a_second_client_call_without_resent_tools_is_a_function_call() -> None:
    model = scripted([_weather("call_1", "Paris")], [_weather("call_2", "London")], "both")
    pool, server = await _scripted_server(model)
    try:
        async with client_for(server) as client:
            first = await _ask(client)
            second = await client.post(  # No `tools`: the turn's are still its tools
                "/v1/responses",
                json={"previous_response_id": first["id"], "input": [_result("call_1", "a")]},
            )
            third = await client.post(
                "/v1/responses",
                json={
                    "previous_response_id": second.json()["id"],
                    "input": [_result("call_2", "b")],
                },
            )
    finally:
        await pool.__aexit__(None, None, None)
    calls = [item for item in second.json()["output"] if item["type"] == "function_call"]
    assert [call["call_id"] for call in calls] == ["call_2"]
    assert text_of(third.json()) == "both"


async def test_a_server_tool_of_the_same_step_finishes_before_the_response_ends() -> None:
    async def server_lookup(city: str) -> str:
        """Look up something on the server."""
        await asyncio.sleep(0.1)
        return f"server says {city}"

    server_call = ToolCallPart("server_lookup", {"city": "Berlin"}, tool_call_id="call_server")
    model = scripted([_weather("call_client", "Paris"), server_call], "done")
    pool, server = await _scripted_server(model, tools=[server_lookup])
    try:
        async with client_for(server) as client:
            first = await _ask(client)
            second = await client.post(
                "/v1/responses",
                json={
                    "previous_response_id": first["id"],
                    "input": [_result("call_client", "x")],
                },
            )
    finally:
        await pool.__aexit__(None, None, None)
    first_items = {(item["type"], item.get("status")) for item in first["output"]}
    assert first_items == {("function_call", "completed"), ("agentpool:tool_call", "completed")}
    assert [item["type"] for item in second.json()["output"]] == ["message"]


async def test_a_replayed_conversation_continues_over_several_rounds() -> None:
    model = scripted([_weather("call_1", "Paris")], [_weather("call_2", "Rome")], "both")
    pool, server = await _scripted_server(model)
    try:
        async with client_for(server) as client:
            first = await _ask(client)
            history: list[Any] = [{"role": "user", "content": "Weather in Paris?"}]
            history += [i for i in first["output"] if i["type"] == "function_call"]
            history.append(_result("call_1", "sunny"))
            second = await client.post("/v1/responses", json={"input": history})
            history += [i for i in second.json()["output"] if i["type"] == "function_call"]
            history.append(_result("call_2", "rainy"))
            third = await client.post("/v1/responses", json={"input": history})
    finally:
        await pool.__aexit__(None, None, None)
    assert third.status_code == 200, third.text
    assert text_of(third.json()) == "both"


@pytest.mark.parametrize("metadata", [{"user_id": "42"}, {}])
async def test_metadata_is_returned_as_sent(metadata: dict[str, str]) -> None:
    from openai.types.responses import Response

    pool, server = await _scripted_server(scripted("hi"))
    try:
        async with client_for(server) as client:
            response = await client.post(
                "/v1/responses", json={"input": "hi", "metadata": metadata}
            )
    finally:
        await pool.__aexit__(None, None, None)
    body = response.json()
    assert body["metadata"] == metadata
    Response.model_validate(body)  # What the OpenAI SDK parses


async def test_client_tools_take_any_parameter_names() -> None:
    args = {"from": "a", "user-id": "b", "ctx": "c"}
    model = scripted([ToolCallPart("odd", args, tool_call_id="call_odd")], "ok")
    pool, server = await _scripted_server(model)
    tool = {
        "type": "function",
        "name": "odd",
        "parameters": {"type": "object", "properties": {k: {"type": "string"} for k in args}},
    }
    try:
        async with client_for(server) as client:
            first = await client.post("/v1/responses", json={"input": "go", "tools": [tool]})
            second = await client.post(
                "/v1/responses",
                json={
                    "previous_response_id": first.json()["id"],
                    "input": [_result("call_odd", "y")],
                },
            )
    finally:
        await pool.__aexit__(None, None, None)
    assert first.status_code == 200, first.text
    assert first.json()["tools"][0]["parameters"] == tool["parameters"]
    call = next(i for i in first.json()["output"] if i["type"] == "function_call")
    assert json.loads(call["arguments"]) == args
    assert text_of(second.json()) == "ok"


@pytest.mark.parametrize(
    "parameters",
    [
        {"type": "object", "properties": {"_agentpool_agent_ctx": {"type": "string"}}},
        {"type": "string"},
    ],
    ids=["reserved", "not-an-object"],
)
async def test_unusable_client_tool_schemas_are_400(
    server: OpenAIAPIServer, parameters: dict[str, Any]
) -> None:
    tool = {"type": "function", "name": "bad", "parameters": parameters}
    async with client_for(server) as client:
        response = await client.post("/v1/responses", json={"input": "go", "tools": [tool]})
    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == "tools"


async def test_another_agents_session_is_not_found() -> None:
    from agentpool_server.served_turns.conversations import ResponseRef

    pool = AgentPool(AgentsManifest.model_validate({}))
    await pool.__aenter__()
    try:
        await pool.add_agent(Agent(name="main", model="test:main"))  # The served one
        other = Agent(name="secret", model="test:secret")
        await pool.add_agent(other)
        session = pool.sessions.create("secret", agent_type=other.AGENT_TYPE)
        message = await other.run("private", session=session)
        ref = ResponseRef(session.session_id, message.message_id).encode()
        server = OpenAIAPIServer(pool)
        async with client_for(server) as client:
            continued = await client.post(
                "/v1/responses", json={"input": "hi", "previous_response_id": ref}
            )
            compacted = await client.post(
                "/v1/responses/compact", json={"model": "main", "previous_response_id": ref}
            )
        assert continued.status_code == 404, continued.text
        assert compacted.status_code == 404, compacted.text
        assert session.agent_name == "secret"
        assert len(session.history.get_history()) == 2
    finally:
        await pool.__aexit__(None, None, None)


def _cut_off(call_id: str) -> DeltaToolCall:
    """A call whose arguments end too early (small models do this): the model is asked again."""
    return DeltaToolCall("get_weather", '{"location": "Par', tool_call_id=call_id)


def _good(call_id: str) -> DeltaToolCall:
    return DeltaToolCall("get_weather", '{"location": "Paris"}', tool_call_id=call_id)


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        ([{0: _cut_off("c0")}, "Which city?"], []),
        ([{0: _cut_off("c0")}, {0: _good("c1")}, "sunny"], ["c1"]),
        ([{0: _cut_off("c0")}, {0: _good("c0")}, "sunny"], ["c0"]),  # Not every ID is unique
        ([{0: _cut_off("c0"), 1: _good("c1")}, "sunny"], ["c1"]),
        ([{0: _good("c1"), 1: _cut_off("c0")}, "sunny"], ["c1"]),
        ([{0: _good("c1"), 1: _good("c2")}, "sunny"], ["c1", "c2"]),
    ],
    ids=["then-text", "then-valid", "same-id", "before-valid", "after-valid", "valid"],
)
async def test_only_calls_the_turn_waits_for_reach_the_client(
    steps: list[str | DeltaToolCalls], expected: list[str]
) -> None:
    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        yield steps[sum(isinstance(m, ModelResponse) for m in messages)]

    pool, server = await _scripted_server(FunctionModel(stream_function=stream))
    try:
        async with client_for(server) as client, asyncio.timeout(20):
            body = {"input": "Weather?", "tools": [WEATHER_TOOL], "stream": True}
            events = sse_events((await client.post("/v1/responses", json=body)).text)
            first = events[-1]["response"]
            calls = [item for item in first["output"] if item["type"] == "function_call"]
            assert [(call["call_id"], call["status"]) for call in calls] == [
                (call_id, "completed") for call_id in expected
            ]
            for name in ("added", "done"):  # The stream says the same, at the same places
                items = [e for e in events if e["type"] == f"response.output_item.{name}"]
                assert [item["output_index"] for item in items] == [*range(len(first["output"]))]
                assert [
                    item["item"]["call_id"]
                    for item in items
                    if item["item"]["type"] == "function_call"
                ] == expected
            if not expected:
                assert text_of(first) == "Which city?"
                return
            results = [_result(call["call_id"], "sunny") for call in calls]
            body = {"previous_response_id": first["id"], "input": results}
            second = await client.post("/v1/responses", json=body)
            assert second.status_code == 200, second.text
            assert text_of(second.json()) == "sunny"
    finally:
        await pool.__aexit__(None, None, None)
