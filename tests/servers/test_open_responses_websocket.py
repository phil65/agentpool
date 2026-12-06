"""`/v1/responses` over a WebSocket: `response.create` messages on a running server."""

import asyncio
from dataclasses import dataclass
import json
import socket
from typing import TYPE_CHECKING, Any

from pydantic_ai import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
import pytest
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from agentpool import Agent, AgentPool
from agentpool.models.manifest import AgentsManifest
from agentpool_server.openai_api_server.open_responses.models import ResponseResource
from agentpool_server.openai_api_server.server import OpenAIAPIServer
from tests.servers.test_open_responses_client_tools import WEATHER_TOOL, weather_model


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable


KEY = "s3cret"
AUTH = {"Authorization": f"Bearer {KEY}"}


def _prompt(part: UserPromptPart) -> str:
    if isinstance(part.content, str):
        return part.content
    return " ".join(item for item in part.content if isinstance(item, str))


def _prompts(messages: list[ModelMessage]) -> list[str]:
    return [
        _prompt(part)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]


def echo_model() -> FunctionModel:
    """Answers with every user prompt of the conversation (shows what it remembers)."""

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(" | ".join(_prompts(messages)))])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield " | ".join(_prompts(messages))

    return FunctionModel(reply, stream_function=stream)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


@dataclass(frozen=True)
class Served:
    """A running server: its WebSocket URL and the server."""

    url: str
    server: OpenAIAPIServer


type Serve = Callable[..., Awaitable[Served]]


@pytest.fixture
async def serve() -> AsyncIterator[Serve]:
    """Starts a server for an agent (its WebSocket URL and the server)."""
    stack: list[tuple[AgentPool, OpenAIAPIServer]] = []

    async def start(model: FunctionModel, **options: Any) -> Served:
        pool = AgentPool(AgentsManifest.model_validate({}))
        await pool.__aenter__()
        await pool.add_agent(Agent(name="assistant", model=model))
        port = _free_port()
        server = OpenAIAPIServer(pool, host="127.0.0.1", port=port, **options)
        server.start_background()
        stack.append((pool, server))
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                    break
            except OSError:
                await asyncio.sleep(0.05)
        return Served(f"ws://127.0.0.1:{port}/v1/responses", server)

    try:
        yield start
    finally:
        for pool, server in stack:
            server.stop()
            await server.wait_until_stopped()
            await pool.__aexit__(None, None, None)


async def _turn(ws: ClientConnection, **body: Any) -> list[dict[str, Any]]:
    """Send a ``response.create``; its messages, up to its terminal event or error."""
    await ws.send(json.dumps({"type": "response.create", **body}))
    messages: list[dict[str, Any]] = []
    while True:
        message = json.loads(await asyncio.wait_for(ws.recv(), 10))
        messages.append(message)
        if message["type"] in {"response.completed", "response.failed"} or (
            message["type"] == "error" and "status" in message
        ):
            return messages


def _text(response: dict[str, Any]) -> str:
    messages = [item for item in response["output"] if item["type"] == "message"]
    return messages[-1]["content"][0]["text"]


async def test_a_response_streams_its_events(serve: Serve) -> None:
    url = (await serve(echo_model())).url
    async with connect(url) as ws:
        events = await _turn(ws, input="Count from 1 to 3.")
    assert events[0]["type"] == "response.created"
    assert events[-1]["type"] == "response.completed"
    numbers = [event["sequence_number"] for event in events]
    assert numbers == sorted(numbers)
    response = ResponseResource.model_validate(events[-1]["response"])
    assert response.status == "completed"
    assert _text(events[-1]["response"]) == "Count from 1 to 3."


async def test_responses_run_one_after_another(serve: Serve) -> None:
    url = (await serve(echo_model())).url
    async with connect(url) as ws:
        first = await _turn(ws, input="first", store=False)
        second = await _turn(ws, input="second", store=False)
    assert _text(first[-1]["response"]) == "first"
    assert _text(second[-1]["response"]) == "second"
    assert first[-1]["response"]["id"] != second[-1]["response"]["id"]


async def test_an_unstored_response_continues_on_its_connection_only(serve: Serve) -> None:
    url = (await serve(echo_model())).url
    async with connect(url) as ws:
        first = await _turn(ws, input="The code word is cobalt.", store=False)
        first_id = first[-1]["response"]["id"]
        second = await _turn(ws, input="What is it?", store=False, previous_response_id=first_id)
    remembered = _text(second[-1]["response"])
    assert "cobalt" in remembered
    assert remembered.endswith("What is it?")
    async with connect(url) as ws:
        elsewhere = await _turn(ws, input="And now?", store=False, previous_response_id=first_id)
    error = elsewhere[-1]
    assert error["type"] == "error"
    assert error["status"] == 404
    assert error["error"]["code"] == "previous_response_not_found"


async def test_a_stored_response_continues_on_another_connection(serve: Serve) -> None:
    url = (await serve(echo_model())).url
    async with connect(url) as ws:
        first = await _turn(ws, input="The code word is ember.")
    async with connect(url) as ws:
        second = await _turn(
            ws, input="What is it?", previous_response_id=first[-1]["response"]["id"]
        )
    assert "ember" in _text(second[-1]["response"])


async def test_a_failed_continuation_forgets_the_unstored_response(serve: Serve) -> None:
    url = (await serve(echo_model())).url
    result = {"type": "function_call_output", "call_id": "call_missing", "output": "x"}
    async with connect(url) as ws:
        first = await _turn(ws, input="Remember: ember.", store=False)
        first_id = first[-1]["response"]["id"]
        failed = await _turn(ws, store=False, previous_response_id=first_id, input=[result])
        retry = await _turn(ws, input="Still there?", store=False, previous_response_id=first_id)
    assert failed[-1]["type"] == "error"
    assert failed[-1]["status"] == 400
    assert retry[-1]["error"]["code"] == "previous_response_not_found"


async def test_client_tool_results_continue_the_turn(serve: Serve) -> None:
    url = (await serve(weather_model())).url
    async with connect(url) as ws:
        first = await _turn(ws, input="Weather in Paris?", tools=[WEATHER_TOOL], store=False)
        response = first[-1]["response"]
        calls = [item for item in response["output"] if item["type"] == "function_call"]
        result = {"type": "function_call_output", "call_id": calls[0]["call_id"], "output": "sunny"}
        rest = await _turn(ws, previous_response_id=response["id"], input=[result], store=False)
    assert rest[-1]["type"] == "response.completed"
    assert _text(rest[-1]["response"]) == "It is sunny"


@pytest.mark.parametrize(
    ("message", "param"),
    [
        ("not json", None),
        (json.dumps({"type": "session.update"}), "type"),
        (json.dumps({"type": "response.create", "input": "hi", "stream": True}), "stream"),
        (json.dumps({"type": "response.create", "input": "hi", "tool_choice": "none"}), None),
    ],
)
async def test_invalid_messages_get_error_envelopes(
    serve: Serve, message: str, param: str | None
) -> None:
    url = (await serve(echo_model())).url
    async with connect(url) as ws:
        await ws.send(message)
        error = json.loads(await asyncio.wait_for(ws.recv(), 10))
        after = await _turn(ws, input="still open?")
    assert error["type"] == "error"
    assert error["status"] == 400
    assert error["error"]["code"]
    if param is not None:
        assert error["error"]["param"] == param
    assert after[-1]["type"] == "response.completed"


async def test_a_connection_needs_the_api_key(serve: Serve) -> None:
    url = (await serve(echo_model(), api_key=KEY)).url
    async with connect(url) as ws:
        refused = json.loads(await asyncio.wait_for(ws.recv(), 10))
        with pytest.raises(ConnectionClosed):
            await asyncio.wait_for(ws.recv(), 10)
    async with connect(url, additional_headers=AUTH) as ws:
        accepted = await _turn(ws, input="hi")
    assert refused["status"] == 401
    assert refused["error"]["code"] == "invalid_api_key"
    assert accepted[-1]["type"] == "response.completed"


async def test_pages_of_other_origins_cannot_connect(serve: Serve) -> None:
    """Browsers don't apply CORS to WebSockets: the server checks the origin itself."""
    url = (await serve(echo_model(), cors_origins=["https://app.example"])).url
    with pytest.raises(InvalidStatus):
        async with connect(url, origin="https://evil.example"):  # ty: ignore[invalid-argument-type]
            pass
    async with connect(url, origin="https://app.example") as ws:  # ty: ignore[invalid-argument-type]
        allowed = await _turn(ws, input="hi")
    assert allowed[-1]["type"] == "response.completed"


async def test_a_connection_ends_at_its_limit(serve: Serve) -> None:
    url = (await serve(echo_model(), websocket_limit=0.3)).url
    async with connect(url) as ws:
        error = json.loads(await asyncio.wait_for(ws.recv(), 10))
        with pytest.raises(ConnectionClosed):
            await asyncio.wait_for(ws.recv(), 10)
    assert error["error"]["code"] == "websocket_connection_limit_reached"


# --- review regressions -------------------------------------------------------------------


async def test_unstored_continuations_of_a_stored_response_keep_its_history(
    serve: Serve,
) -> None:
    url = (await serve(echo_model())).url
    async with connect(url) as ws:
        first = await _turn(ws, input="The first word is cobalt.")
        second = await _turn(
            ws,
            input="The second word is silver.",
            store=False,
            previous_response_id=first[-1]["response"]["id"],
        )
        third = await _turn(
            ws,
            input="Both words?",
            store=False,
            previous_response_id=second[-1]["response"]["id"],
        )
    remembered = _text(third[-1]["response"])
    assert "cobalt" in remembered
    assert "silver" in remembered


async def test_closing_the_connection_cancels_a_busy_response(serve: Serve) -> None:
    """The connection is read while a response runs: a client gone stops it at once."""
    started = asyncio.Event()
    stopped = asyncio.Event()

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart("never")])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        started.set()
        try:
            await asyncio.sleep(60)  # A long model call: no events meanwhile
            yield "too late"
        finally:
            stopped.set()

    url = (await serve(FunctionModel(reply, stream_function=stream))).url
    async with connect(url) as ws:
        await ws.send(json.dumps({"type": "response.create", "input": "think long"}))
        await asyncio.wait_for(started.wait(), 10)
    await asyncio.wait_for(stopped.wait(), 5)


async def test_an_unstored_waiting_turn_belongs_to_its_connection(serve: Serve) -> None:
    served = await serve(weather_model())
    async with connect(served.url) as ws:
        first = await _turn(ws, input="Weather?", tools=[WEATHER_TOOL], store=False)
        response_id = first[-1]["response"]["id"]
        result = {"type": "function_call_output", "call_id": "call_1", "output": "sunny"}
        async with connect(served.url) as other:
            stolen = await _turn(other, previous_response_id=response_id, input=[result])
        assert served.server.live_turns.for_response(response_id) is not None
    assert stolen[-1]["error"]["code"] == "previous_response_not_found"
    async with asyncio.timeout(5):  # The server notices the closed connection
        while served.server.live_turns.for_response(response_id) is not None:
            await asyncio.sleep(0.02)


async def test_binary_messages_are_read_as_json(serve: Serve) -> None:
    url = (await serve(echo_model())).url
    async with connect(url) as ws:
        await ws.send(json.dumps({"type": "response.create", "input": "bytes"}).encode())
        while (event := json.loads(await asyncio.wait_for(ws.recv(), 10)))["type"] not in {
            "response.completed",
            "error",
        }:
            pass
    assert event["type"] == "response.completed"
    assert _text(event["response"]) == "bytes"


async def test_an_invalid_continuation_forgets_the_unstored_response(serve: Serve) -> None:
    url = (await serve(echo_model())).url
    async with connect(url) as ws:
        first = await _turn(ws, input="Remember: ember.", store=False)
        first_id = first[-1]["response"]["id"]
        invalid = await _turn(ws, input="hi", stream=True, previous_response_id=first_id)
        retry = await _turn(ws, input="Still there?", store=False, previous_response_id=first_id)
    assert invalid[-1]["status"] == 400
    assert retry[-1]["error"]["code"] == "previous_response_not_found"


async def test_unstored_conversations_keep_client_tool_calls(serve: Serve) -> None:
    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise NotImplementedError

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        prompts = _prompts(messages)
        if prompts[-1] == "Weather?" and not any(
            isinstance(part, ToolReturnPart)
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
        ):
            yield {0: DeltaToolCall("get_weather", '{"location": "Paris"}', tool_call_id="call_1")}
            return
        yield " | ".join(prompts) or "done"

    url = (await serve(FunctionModel(reply, stream_function=stream))).url
    result = {"type": "function_call_output", "call_id": "call_1", "output": "sunny"}
    async with connect(url) as ws:
        first = await _turn(ws, input="Weather?", tools=[WEATHER_TOOL], store=False)
        rest = await _turn(
            ws, input=[result], store=False, previous_response_id=first[-1]["response"]["id"]
        )
        recall = await _turn(
            ws,
            input="What did the tool say?",
            store=False,
            previous_response_id=rest[-1]["response"]["id"],
        )
    remembered = _text(recall[-1]["response"])
    assert "[result of call_1]" in remembered
    assert "sunny" in remembered


async def test_a_stored_response_replaces_the_unstored_one(serve: Serve) -> None:
    """The connection keeps its most recent response only."""
    url = (await serve(echo_model())).url
    async with connect(url) as ws:
        first = await _turn(ws, input="A", store=False)
        await _turn(ws, input="B")
        stale = await _turn(
            ws, input="C", store=False, previous_response_id=first[-1]["response"]["id"]
        )
    assert stale[-1]["error"]["code"] == "previous_response_not_found"
