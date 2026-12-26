"""Unit tests for A2AServer."""

import asyncio
import sys
from typing import TYPE_CHECKING, Any

from pydantic_ai import (
    AudioUrl,
    DocumentUrl,
    ImageUrl,
    ModelRequest,
    UserPromptPart,
    VideoUrl,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
import pytest

from agentpool import Agent, AgentPool
from agentpool_server.a2a_server import A2AServer


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fasta2a.client import A2AClient
    from pydantic_ai import FileUrl, ModelMessage


# Test constants
TEST_PORT_BASE = 8001
AGENT_COUNT = 2
EXPECTED_ROUTES = 5  # 2 agents * (POST endpoint + mount) + 1 root endpoint


@pytest.fixture
def simple_agent_pool():
    """Create a simple agent pool for testing."""

    def callback1(message: str) -> str:
        return f"Agent1: {message}"

    def callback2(message: str) -> str:
        return f"Agent2: {message}"

    agent1 = Agent.from_callback(name="agent1", callback=callback1)
    agent2 = Agent.from_callback(name="agent2", callback=callback2)

    pool = AgentPool()
    pool.register("agent1", agent1)
    pool.register("agent2", agent2)
    return pool


async def test_a2a_server_creation(simple_agent_pool: AgentPool):
    """Test A2AServer can be created with agent pool."""
    server = A2AServer(simple_agent_pool, host="localhost", port=TEST_PORT_BASE)
    assert server.pool is simple_agent_pool
    assert server.host == "localhost"
    assert server.port == TEST_PORT_BASE
    assert len(server.pool.get_agents()) == AGENT_COUNT


async def test_a2a_server_initialization(simple_agent_pool: AgentPool):
    """Test A2AServer initialization with pool context."""
    server = A2AServer(simple_agent_pool, host="localhost", port=TEST_PORT_BASE + 1)

    async with server:
        # Pool should be initialized
        assert server.pool is not None
        assert len(server.pool.get_agents()) == AGENT_COUNT


async def test_a2a_server_base_url(simple_agent_pool: AgentPool):
    """Test A2AServer URL generation."""
    port = TEST_PORT_BASE + 2
    server = A2AServer(simple_agent_pool, host="localhost", port=port)
    assert server.base_url == f"http://localhost:{port}"


async def test_a2a_server_agent_url(simple_agent_pool: AgentPool):
    """Test A2AServer agent URL generation."""
    port = TEST_PORT_BASE + 3
    server = A2AServer(simple_agent_pool, host="localhost", port=port)
    url = server.get_agent_url("agent1")
    assert url == f"http://localhost:{port}/agent1"


async def test_a2a_server_agent_card_url(simple_agent_pool: AgentPool):
    """Test A2AServer agent card URL generation."""
    port = TEST_PORT_BASE + 4
    server = A2AServer(simple_agent_pool, host="localhost", port=port)
    url = server.get_agent_card_url("agent1")
    assert url == f"http://localhost:{port}/agent1/.well-known/agent-card.json"


async def test_a2a_server_list_routes(simple_agent_pool: AgentPool):
    """Test A2AServer route listing."""
    port = TEST_PORT_BASE + 5
    server = A2AServer(simple_agent_pool, host="localhost", port=port)
    routes = server.list_agent_routes()

    assert isinstance(routes, dict)
    assert len(routes) == AGENT_COUNT
    assert "agent1" in routes
    assert "agent2" in routes
    assert routes["agent1"]["endpoint"] == f"http://localhost:{port}/agent1"
    assert (
        routes["agent1"]["agent_card"]
        == f"http://localhost:{port}/agent1/.well-known/agent-card.json"
    )
    assert routes["agent1"]["docs"] == f"http://localhost:{port}/agent1/docs"


async def test_a2a_server_app_creation(simple_agent_pool: AgentPool):
    """Test A2AServer Starlette app creation."""
    pytest.importorskip("starlette")

    server = A2AServer(simple_agent_pool, host="localhost", port=TEST_PORT_BASE + 6)

    async with server:
        routes = await server.get_routes()
        assert routes is not None
        # Per agent: the POST endpoint and the mounted FastA2A app; plus the root listing
        assert len(routes) == EXPECTED_ROUTES


async def test_a2a_server_from_config(tmp_path):
    """Test A2AServer creation from config file."""
    pytest.importorskip("starlette")

    config_content = """
    agents:
      test_agent:
        type: native
        model: test
        system_prompt: You are a test agent
    """

    config_path = tmp_path / "test_config.yml"
    config_path.write_text(config_content)

    port = TEST_PORT_BASE + 7
    server = A2AServer.from_config(
        config_path,
        host="localhost",
        port=port,
    )

    assert server.host == "localhost"
    assert server.port == port
    assert len(server.pool.get_agents()) >= 1


async def test_a2a_server_name_generation(simple_agent_pool: AgentPool):
    """Test A2AServer auto-generates name when not provided."""
    server = A2AServer(simple_agent_pool)
    assert server.name is not None
    assert "A2AServer" in server.name


async def test_a2a_server_custom_name(simple_agent_pool: AgentPool):
    """Test A2AServer uses custom name when provided."""
    server = A2AServer(simple_agent_pool, name="custom-a2a-server")
    assert server.name == "custom-a2a-server"


def _echo_model() -> FunctionModel:
    """Answers with the user prompts it has seen so far (shows the session history)."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        prompts = [
            part.content if isinstance(part.content, str) else "".join(map(str, part.content))
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, UserPromptPart)
        ]
        yield " | ".join(prompts)

    return FunctionModel(stream_function=stream)


async def _wait_done(client: A2AClient, task_id: str) -> dict[str, Any]:
    for _ in range(200):
        response = await client.get_task(task_id)
        task = response["result"]
        if task["status"]["state"] in {"completed", "failed", "canceled"}:
            return task
        await asyncio.sleep(0.02)
    raise AssertionError("task did not finish")


async def test_a2a_end_to_end_over_asgi():
    """Agent card, message/send, task polling and a second turn in the same context (#54)."""
    from fasta2a.client import A2AClient
    import httpx

    async with AgentPool() as pool:
        await pool.add_agent(Agent(name="bot", model=_echo_model()))
        server = A2AServer(pool, port=TEST_PORT_BASE + 9)
        app = await server.create_app()
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
                card = (await http.get("/bot/.well-known/agent-card.json")).json()
                assert card["name"] == "bot"
                assert (await http.get("/bot/docs")).status_code == 200
                assert (await http.get("/")).json()["count"] == 1

                client = A2AClient("http://test/bot", http_client=http)
                message = {"role": "user", "parts": [{"text": "hello"}], "message_id": "m1"}
                sent = await client.send_message(message)  # type: ignore[arg-type]
                task = await _wait_done(client, sent["result"]["task"]["id"])
                assert task["status"]["state"] == "completed"
                assert task["artifacts"][0]["parts"][0]["text"] == "hello"
                context_id = task["context_id"]

                follow_up = {
                    "role": "user",
                    "parts": [{"text": "again"}],
                    "message_id": "m2",
                    "context_id": context_id,
                }
                sent = await client.send_message(follow_up)  # type: ignore[arg-type]
                task = await _wait_done(client, sent["result"]["task"]["id"])
                assert task["status"]["state"] == "completed"
                # The second turn sees the first one: same session, history kept
                assert task["artifacts"][0]["parts"][0]["text"] == "hello | again"
                assert pool.sessions.get(context_id) is not None


async def test_a2a_cancel_stops_the_running_task():
    """#69.7: tasks/cancel interrupts the agent run and marks the task canceled."""
    from fasta2a.client import A2AClient
    import httpx

    started = asyncio.Event()
    stopped = asyncio.Event()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        started.set()
        try:
            await asyncio.sleep(30)
            yield "never"
        finally:
            stopped.set()

    async with AgentPool() as pool:
        await pool.add_agent(Agent(name="slow", model=FunctionModel(stream_function=stream)))
        server = A2AServer(pool, port=TEST_PORT_BASE + 10)
        app = await server.create_app()
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
                client = A2AClient("http://test/slow", http_client=http)
                message = {"role": "user", "parts": [{"text": "hello"}], "message_id": "m1"}
                sent = await client.send_message(message)  # type: ignore[arg-type]
                task_id = sent["result"]["task"]["id"]
                await asyncio.wait_for(started.wait(), 5)
                payload = {
                    "jsonrpc": "2.0",
                    "id": "c1",
                    "method": "tasks/cancel",
                    "params": {"id": task_id},
                }
                response = await http.post("/", json=payload)  # The client set the base URL
                assert "error" not in response.json()
                task = await _wait_done(client, task_id)
                assert task["status"]["state"] == "canceled"
                await asyncio.wait_for(stopped.wait(), 5)  # The agent run was interrupted


@pytest.mark.parametrize("moment", ["publish_status", "publish_artifact"])
async def test_a2a_cancel_while_publishing(monkeypatch: pytest.MonkeyPatch, moment: str):
    """A cancel before the run starts or after it ended counts, and is stored at once."""
    from fasta2a.client import A2AClient
    import httpx

    from agentpool_server.a2a_server.agent_worker import AgentWorker

    calls: list[str] = []

    def answer(message: str) -> str:
        calls.append(message)
        return "done"

    async def cancel_meanwhile(self: Any, task_id: str, *args: Any, **kwargs: Any) -> None:
        await publish(self, task_id, *args, **kwargs)
        if args[1] == "working" or kwargs.get("last_chunk"):  # Not while the run streams
            await self.cancel_task({"id": task_id})
            states.append((await self.storage.load_task(task_id))["status"]["state"])

    states: list[str] = []
    publish = getattr(AgentWorker, moment)
    monkeypatch.setattr(AgentWorker, moment, cancel_meanwhile)
    async with AgentPool() as pool:
        await pool.add_agent(Agent.from_callback(name="cb", callback=answer))
        server = A2AServer(pool, port=TEST_PORT_BASE + 17)
        app = await server.create_app()
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
                client = A2AClient("http://test/cb", http_client=http)
                message = {"role": "user", "parts": [{"text": "hi"}], "message_id": "m1"}
                events = [e["result"] async for e in client.stream_message(message)]  # type: ignore[arg-type]
                task = (await client.get_task(events[0]["task"]["id"]))["result"]
                assert task["status"]["state"] == "canceled"
                assert states == ["canceled"]
                assert len(calls) == (moment == "publish_artifact")
                assert not server.workers["cb"]._canceled


async def test_a2a_server_module_does_not_need_the_extra():
    """`agentpool_server` imports the module for every server, `fasta2a` is optional."""
    code = "import sys; sys.modules['fasta2a'] = None; from agentpool_server import AGUIServer"
    process = await asyncio.create_subprocess_exec(sys.executable, "-c", code)
    assert await process.wait() == 0


async def test_a2a_streaming_chunks_over_asgi():
    """message/stream emits working status, incremental artifact chunks, and completed status."""
    from fasta2a.client import A2AClient
    import httpx

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield "hel"
        yield "lo "
        yield "world"

    async with AgentPool() as pool:
        await pool.add_agent(Agent(name="bot", model=FunctionModel(stream_function=stream)))
        server = A2AServer(pool, port=TEST_PORT_BASE + 11)
        app = await server.create_app()
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
                client = A2AClient("http://test/bot", http_client=http)
                message = {"role": "user", "parts": [{"text": "hi"}], "message_id": "m1"}
                events = [e["result"] async for e in client.stream_message(message)]  # type: ignore[arg-type]

                assert "task" in events[0]
                task_id = events[0]["task"]["id"]
                assert events[0]["task"]["status"]["state"] == "submitted"

                statuses = [
                    e["status_update"]["status"]["state"] for e in events if "status_update" in e
                ]
                assert statuses == ["working", "completed"]

                artifact_events = [e["artifact_update"] for e in events if "artifact_update" in e]
                assert len(artifact_events) >= 2
                artifact_ids = {ev["artifact"]["artifact_id"] for ev in artifact_events}
                assert len(artifact_ids) == 1
                assert artifact_events[0].get("append") is False
                assert artifact_events[-1].get("last_chunk") is True
                joined = "".join(
                    p.get("text", "") for ev in artifact_events for p in ev["artifact"]["parts"]
                )
                assert joined == "hello world"

                # Stored task has the same artifact_id and complete text
                stored = (await client.get_task(task_id))["result"]
                assert stored["status"]["state"] == "completed"
                assert stored["artifacts"][0]["artifact_id"] == next(iter(artifact_ids))
                assert stored["artifacts"][0]["parts"][0]["text"] == "hello world"
                # Context lock was evicted once idle
                assert not server.workers["bot"]._context_locks
                assert not server.workers["bot"]._context_waiters


async def test_a2a_stream_ends_with_the_stored_artifact():
    """Text before a tool call is streamed too: the result replaces it at the end."""
    from fasta2a.client import A2AClient
    import httpx
    from pydantic_ai import ToolReturnPart
    from pydantic_ai.models.function import DeltaToolCall

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        if any(isinstance(p, ToolReturnPart) for m in messages for p in m.parts):
            yield "it is "
            yield "noon"
        else:
            yield "let me check"
            yield {0: DeltaToolCall(name="clock", json_args="{}", tool_call_id="c1")}

    def clock() -> str:
        """Tell the time."""
        return "12:00"

    async with AgentPool() as pool:
        model = FunctionModel(stream_function=stream)
        await pool.add_agent(Agent(name="bot", model=model, tools=[clock]))
        server = A2AServer(pool, port=TEST_PORT_BASE + 16)
        app = await server.create_app()
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
                client = A2AClient("http://test/bot", http_client=http)
                message = {"role": "user", "parts": [{"text": "time?"}], "message_id": "m1"}
                events = [e["result"] async for e in client.stream_message(message)]  # type: ignore[arg-type]
                artifacts: dict[str, str] = {}
                for update in (e["artifact_update"] for e in events if "artifact_update" in e):
                    artifact = update["artifact"]
                    text = "".join(p.get("text", "") for p in artifact["parts"])
                    before = artifacts.get(artifact["artifact_id"], "")
                    artifacts[artifact["artifact_id"]] = (
                        before + text if update.get("append") else text
                    )
                task = (await client.get_task(events[0]["task"]["id"]))["result"]
                stored = {a["artifact_id"]: a["parts"][0]["text"] for a in task["artifacts"]}
                assert artifacts == stored
                assert "noon" in next(iter(stored.values()))


async def test_a2a_streaming_callback_agent():
    """Callback agents emit their artifact and close the stream on message/stream."""
    from fasta2a.client import A2AClient
    import httpx

    async with AgentPool() as pool:
        await pool.add_agent(Agent.from_callback(name="cb", callback=lambda m: f"echo:{m}"))
        server = A2AServer(pool, port=TEST_PORT_BASE + 12)
        app = await server.create_app()
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
                client = A2AClient("http://test/cb", http_client=http)
                message = {"role": "user", "parts": [{"text": "ping"}], "message_id": "m1"}
                events = [e["result"] async for e in client.stream_message(message)]  # type: ignore[arg-type]

                artifact_events = [e["artifact_update"] for e in events if "artifact_update" in e]
                assert artifact_events
                assert artifact_events[-1]["last_chunk"] is True
                joined = "".join(
                    p.get("text", "") for ev in artifact_events for p in ev["artifact"]["parts"]
                )
                assert joined == "echo:ping"


async def test_a2a_streaming_structured_output():
    """Structured-output agents emit their Data artifact on message/stream."""
    from fasta2a.client import A2AClient
    import httpx
    from pydantic import BaseModel
    from pydantic_ai.models.test import TestModel

    class Answer(BaseModel):
        value: int

    async with AgentPool() as pool:
        await pool.add_agent(Agent(name="struct", model=TestModel(), output_type=Answer))
        server = A2AServer(pool, port=TEST_PORT_BASE + 15)
        app = await server.create_app()
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
                client = A2AClient("http://test/struct", http_client=http)
                message = {"role": "user", "parts": [{"text": "go"}], "message_id": "m1"}
                events = [e["result"] async for e in client.stream_message(message)]  # type: ignore[arg-type]

                artifact_events = [e["artifact_update"] for e in events if "artifact_update" in e]
                assert len(artifact_events) == 1
                assert artifact_events[0]["last_chunk"] is True
                part = artifact_events[0]["artifact"]["parts"][0]
                assert part["data"] == {"result": {"value": 0}}
                assert "json_schema" in part["metadata"]


async def test_a2a_data_part_input():
    """Structured DataPart inputs are serialized to JSON for the agent."""
    from fasta2a.client import A2AClient
    import httpx

    async with AgentPool() as pool:
        await pool.add_agent(Agent(name="bot", model=_echo_model()))
        server = A2AServer(pool, port=TEST_PORT_BASE + 13)
        app = await server.create_app()
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
                client = A2AClient("http://test/bot", http_client=http)
                message = {"role": "user", "parts": [{"data": {"x": 42}}], "message_id": "m1"}
                sent = await client.send_message(message)  # type: ignore[arg-type]
                task = await _wait_done(client, sent["result"]["task"]["id"])
                assert task["status"]["state"] == "completed"
                assert task["artifacts"][0]["parts"][0]["text"] == '{"x": 42}'


@pytest.mark.parametrize(
    ("part", "expected"),
    [
        ({"url": "https://x/cat.png"}, ImageUrl("https://x/cat.png", media_type="image/png")),
        ({"url": "https://x/a.mp3"}, AudioUrl("https://x/a.mp3", media_type="audio/mpeg")),
        ({"url": "https://x/a.mp4?x=1"}, VideoUrl("https://x/a.mp4?x=1", media_type="video/mp4")),
        ({"url": "https://youtu.be/abc"}, VideoUrl("https://youtu.be/abc")),
        ({"url": "https://x/a.pdf"}, DocumentUrl("https://x/a.pdf", media_type="application/pdf")),
        (
            {"url": "https://x/f?id=1", "media_type": "image/webp"},
            ImageUrl("https://x/f?id=1", media_type="image/webp"),
        ),
        (
            {"url": "https://x/1", "filename": "a.png", "media_type": "application/octet-stream"},
            ImageUrl("https://x/1", media_type="image/png"),
        ),
    ],
)
def test_a2a_files_given_as_url(part: dict[str, str], expected: FileUrl):
    """Providers refuse e.g. an image that is declared as a document."""
    from agentpool_server.a2a_server.agent_worker import _request_parts_from_a2a

    [prompt] = _request_parts_from_a2a([part])  # type: ignore[list-item]  # ty:ignore[invalid-argument-type]
    assert isinstance(prompt, UserPromptPart)
    assert prompt.content == [expected]


def test_a2a_file_of_unknown_type():
    from agentpool_server.a2a_server.agent_worker import _request_parts_from_a2a

    with pytest.raises(ValueError, match="media type"):
        _request_parts_from_a2a([{"url": "https://x/file?id=1"}])


async def test_a2a_public_url_skills_and_security_schemes():
    """public_url, skills, and bearer securitySchemes are reflected in the Agent Card."""
    import httpx

    async with AgentPool() as pool:
        await pool.add_agent(
            Agent(name="bot", description="Answers questions", model=_echo_model())
        )
        server = A2AServer(
            pool,
            host="0.0.0.0",
            port=TEST_PORT_BASE + 14,
            public_url="https://agents.example.com/",
            token="secret",
        )
        assert server.get_agent_url("bot") == "https://agents.example.com/bot"
        assert (
            server.get_agent_card_url("bot")
            == "https://agents.example.com/bot/.well-known/agent-card.json"
        )
        app = await server.create_app()
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
                headers = {"Authorization": "Bearer secret"}
                card = (await http.get("/bot/.well-known/agent-card.json", headers=headers)).json()
                assert card["supportedInterfaces"][0]["url"] == "https://agents.example.com/bot"
                assert card["skills"][0]["id"] == "bot"
                assert card["skills"][0]["description"] == "Answers questions"
                scheme = card["securitySchemes"]["bearer"]["httpAuthSecurityScheme"]["scheme"]
                assert scheme == "bearer"
                assert card["securityRequirements"] == [{"schemes": {"bearer": []}}]


if __name__ == "__main__":
    pytest.main(["-v", __file__])
