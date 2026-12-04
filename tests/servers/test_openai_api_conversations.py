"""`serve-api` conversations: a session per conversation, forks, model choices, instructions."""

import asyncio
from typing import TYPE_CHECKING, Any

import anyenv
from httpx2 import ASGITransport, AsyncClient
from pydantic_ai import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
import pytest
from tokonomics.model_discovery.model_info import ModelInfo

from agentpool import Agent, AgentPool
from agentpool.models.manifest import AgentsManifest
from agentpool_server.openai_api_server.conversations import ResponseRef
from agentpool_server.openai_api_server.server import OpenAIAPIServer


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    type Reply = Callable[[list[ModelMessage], AgentInfo], ModelResponse | Awaitable[ModelResponse]]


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
    """Replies with every user prompt the model sees, so the reply shows the history."""
    return ModelResponse(parts=[TextPart(" | ".join(_prompts(messages)))])


def instructions_of(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Replies with the instructions of the request."""
    request = messages[-1]
    assert isinstance(request, ModelRequest)
    return ModelResponse(parts=[TextPart(request.instructions or "<none>")])


def model_of(reply: Reply) -> FunctionModel:
    """A model replying with ``reply``'s text (streamed in one piece, as agents stream)."""

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        result = reply(messages, info)
        return result if isinstance(result, ModelResponse) else await result

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        response = await respond(messages, info)
        yield "".join(p.content for p in response.parts if isinstance(p, TextPart))

    return FunctionModel(respond, stream_function=stream)


async def _pool(agent: Agent[Any, Any], manifest: dict[str, Any] | None = None) -> AgentPool:
    pool = AgentPool(AgentsManifest.model_validate(manifest or {}))
    await pool.__aenter__()
    await pool.add_agent(agent)
    return pool


@pytest.fixture
async def server() -> AsyncIterator[OpenAIAPIServer]:
    pool = await _pool(Agent(name="echo", model=model_of(echo)))
    try:
        yield OpenAIAPIServer(pool)
    finally:
        await pool.__aexit__(None, None, None)


def client_for(server: OpenAIAPIServer) -> AsyncClient:
    transport = ASGITransport(app=server.app, raise_app_exceptions=False)
    return AsyncClient(transport=transport, base_url="http://localhost:8000")


async def respond(client: AsyncClient, text: str, previous: str | None = None, **extra: Any) -> Any:
    body: dict[str, Any] = {"input": text, **extra}
    if previous is not None:
        body["previous_response_id"] = previous
    response = await client.post("/v1/responses", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def output_text(body: dict[str, Any]) -> str:
    messages = [item for item in body["output"] if item["type"] == "message"]
    return messages[-1]["content"][0]["text"]


async def test_conversations_are_separate_sessions(server: OpenAIAPIServer) -> None:
    async with client_for(server) as client:
        first = await respond(client, "a")
        second = await respond(client, "b")
        assert output_text(second) == "b"
        continued = await respond(client, "a2", first["id"])
    assert output_text(continued) == "a | a2"
    first_ref = ResponseRef.decode(first["id"])
    second_ref = ResponseRef.decode(second["id"])
    assert first_ref is not None
    assert second_ref is not None
    assert first_ref.session_id != second_ref.session_id
    continued_ref = ResponseRef.decode(continued["id"])
    assert continued_ref is not None
    assert continued_ref.session_id == first_ref.session_id


async def test_an_older_response_continues_in_a_fork(server: OpenAIAPIServer) -> None:
    async with client_for(server) as client:
        one = await respond(client, "one")
        two = await respond(client, "two", one["id"])
        branch = await respond(client, "branch", one["id"])
        three = await respond(client, "three", two["id"])
    assert output_text(branch) == "one | branch"
    assert output_text(three) == "one | two | three"  # The original is untouched
    refs = [ResponseRef.decode(r["id"]) for r in (one, branch, three)]
    assert all(ref is not None for ref in refs)
    one_ref, branch_ref, three_ref = refs
    assert one_ref is not None
    assert branch_ref is not None
    assert three_ref is not None
    assert branch_ref.session_id != one_ref.session_id
    assert three_ref.session_id == one_ref.session_id


async def test_the_latest_response_forks_while_its_session_runs_a_turn() -> None:
    release = asyncio.Event()
    started = asyncio.Event()

    async def slow_echo(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if _prompts(messages)[-1] == "slow":
            started.set()
            await release.wait()
        return echo(messages, info)

    pool = await _pool(Agent(name="slow", model=model_of(slow_echo)))
    try:
        server = OpenAIAPIServer(pool)
        async with client_for(server) as client:
            one = await respond(client, "one")
            running = asyncio.create_task(respond(client, "slow", one["id"]))
            await started.wait()
            other = await respond(client, "other", one["id"])  # Must not wait for "slow"
            release.set()
            slow = await running
    finally:
        await pool.__aexit__(None, None, None)
    assert output_text(other) == "one | other"
    assert output_text(slow) == "one | slow"


@pytest.mark.parametrize(
    "response_id",
    ["resp_garbage", "not-a-response", ResponseRef("ses_unknown", "msg_unknown").encode()],
)
async def test_an_unknown_previous_response_is_404(
    server: OpenAIAPIServer, response_id: str
) -> None:
    async with client_for(server) as client:
        body = {"input": "hi", "previous_response_id": response_id}
        response = await client.post("/v1/responses", json=body)
    assert response.status_code == 404, response.text


async def test_a_message_of_another_session_is_404(server: OpenAIAPIServer) -> None:
    async with client_for(server) as client:
        first = await respond(client, "a")
        second = await respond(client, "b")
        first_ref = ResponseRef.decode(first["id"])
        second_ref = ResponseRef.decode(second["id"])
        assert first_ref is not None
        assert second_ref is not None
        mixed = ResponseRef(first_ref.session_id, second_ref.message_id).encode()
        response = await client.post(
            "/v1/responses", json={"input": "x", "previous_response_id": mixed}
        )
    assert response.status_code == 404, response.text


async def test_an_unstored_response_cannot_be_continued(server: OpenAIAPIServer) -> None:
    sessions_before = {s.session_id for s in server.pool.sessions.list_sessions()}
    async with client_for(server) as client:
        unstored = await respond(client, "secret", store=False)
        assert output_text(unstored) == "secret"
        response = await client.post(
            "/v1/responses", json={"input": "x", "previous_response_id": unstored["id"]}
        )
    assert response.status_code == 404, response.text
    assert {s.session_id for s in server.pool.sessions.list_sessions()} == sessions_before


async def test_an_unstored_turn_leaves_its_conversation_unchanged(
    server: OpenAIAPIServer,
) -> None:
    async with client_for(server) as client:
        one = await respond(client, "one")
        aside = await respond(client, "aside", one["id"], store=False)
        two = await respond(client, "two", one["id"])
    assert output_text(aside) == "one | aside"
    assert output_text(two) == "one | two"


async def test_streamed_ids_continue_the_conversation(server: OpenAIAPIServer) -> None:
    async with client_for(server) as client:
        one = await respond(client, "one")
        body = {"input": "two", "previous_response_id": one["id"], "stream": True}
        response = await client.post("/v1/responses", json=body)
        assert response.status_code == 200, response.text
        events = [
            anyenv.load_json(line[6:], return_type=dict)
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        created, completed = events[0], events[-1]
        assert created["type"] == "response.created"
        assert completed["type"] == "response.completed"
        assert created["response"]["id"] == completed["response"]["id"]
        three = await respond(client, "three", completed["response"]["id"])
    assert output_text(three) == "one | two | three"


async def test_conversations_continue_after_a_restart(tmp_path: Path) -> None:
    manifest = {"storage": {"providers": [{"type": "sql", "url": f"sqlite:///{tmp_path}/h.db"}]}}
    pool = await _pool(Agent(name="echo", model=model_of(echo)), manifest)
    try:
        async with client_for(OpenAIAPIServer(pool)) as client:
            one = await respond(client, "one")
    finally:
        await pool.__aexit__(None, None, None)
    pool = await _pool(Agent(name="echo", model=model_of(echo)), manifest)
    try:
        async with client_for(OpenAIAPIServer(pool)) as client:
            two = await respond(client, "two", one["id"])
    finally:
        await pool.__aexit__(None, None, None)
    assert output_text(two) == "one | two"


async def test_input_messages_start_a_new_conversation(server: OpenAIAPIServer) -> None:
    conversation = [
        {"role": "user", "content": "earlier"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "now"},
    ]
    async with client_for(server) as client:
        first = await respond(client, "", input=conversation)
        later = await respond(client, "later", first["id"])
    assert output_text(first) == "earlier | now"
    assert output_text(later) == "earlier | now | later"


async def test_input_must_end_with_a_user_message(server: OpenAIAPIServer) -> None:
    conversation = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    async with client_for(server) as client:
        response = await client.post("/v1/responses", json={"input": conversation})
    assert response.status_code == 400, response.text


# --- models ------------------------------------------------------------------------------


@pytest.fixture
async def chooser(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[OpenAIAPIServer]:
    agent = Agent(name="chooser", model="test:main")

    async def available() -> list[ModelInfo]:
        return [ModelInfo(id="other", name="Other", provider="test")]

    monkeypatch.setattr(agent, "get_available_models", available)
    pool = await _pool(agent)
    try:
        yield OpenAIAPIServer(pool)
    finally:
        await pool.__aexit__(None, None, None)


async def test_models_are_the_agent_then_its_choices(chooser: OpenAIAPIServer) -> None:
    async with client_for(chooser) as client:
        response = await client.get("/v1/models")
    ids = [model["id"] for model in response.json()["data"]]
    assert ids[0] == "chooser"
    assert "test:other" in ids
    configured = chooser.models.configured_model
    assert configured in ids  # The configured model, though discovery doesn't list it


async def test_model_picks_the_turns_model(chooser: OpenAIAPIServer) -> None:
    async with client_for(chooser) as client:
        other = await respond(client, "hi", model="test:other")
        own = await respond(client, "hi", model="chooser")
        default = await respond(client, "hi")
        back = await respond(client, "again", other["id"], model="chooser")
    assert output_text(other) == "other"
    assert output_text(own) == "main"
    assert output_text(default) == "main"
    assert output_text(back) == "main"  # A continued session takes the request's model


async def test_an_unknown_model_is_400(chooser: OpenAIAPIServer) -> None:
    async with client_for(chooser) as client:
        response = await client.post("/v1/responses", json={"input": "hi", "model": "gpt-9"})
        chat = await client.post(
            "/v1/chat/completions",
            json={"model": "gpt-9", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert response.status_code == 400, response.text
    assert "gpt-9" in response.text
    assert chat.status_code == 400, chat.text


# --- instructions ----------------------------------------------------------------------


async def test_instructions_apply_to_their_turn_only() -> None:
    pool = await _pool(Agent(name="ins", model=model_of(instructions_of)))
    try:
        async with client_for(OpenAIAPIServer(pool)) as client:
            first = await respond(client, "hi", instructions="Be terse.")
            second = await respond(client, "again", first["id"])
            system = await respond(
                client,
                "",
                input=[
                    {"role": "system", "content": "From the system message."},
                    {"role": "user", "content": "hi"},
                ],
            )
    finally:
        await pool.__aexit__(None, None, None)
    assert "Be terse." in output_text(first)
    assert "Be terse." not in output_text(second)
    assert "From the system message." in output_text(system)


# --- chat completions --------------------------------------------------------------------


async def test_chat_completions_use_the_conversation_the_client_sends(
    server: OpenAIAPIServer,
) -> None:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "second"},
    ]
    sessions_before = {s.session_id for s in server.pool.sessions.list_sessions()}
    async with client_for(server) as client:
        response = await client.post(
            "/v1/chat/completions", json={"model": "echo", "messages": messages}
        )
        again = await client.post(
            "/v1/chat/completions",
            json={"model": "echo", "messages": [{"role": "user", "content": "alone"}]},
        )
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "first | second"
    assert again.json()["choices"][0]["message"]["content"] == "alone"  # Nothing carried over
    assert {s.session_id for s in server.pool.sessions.list_sessions()} == sessions_before


async def test_chat_completions_must_end_with_a_user_message(server: OpenAIAPIServer) -> None:
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    async with client_for(server) as client:
        response = await client.post(
            "/v1/chat/completions", json={"model": "echo", "messages": messages}
        )
    assert response.status_code == 400, response.text
