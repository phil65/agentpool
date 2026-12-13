"""Regressions of phil65/agentpool#82: model display, listed sessions, idle streaming, SSE."""

import asyncio
import itertools
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

from aclientp import RequestError
from aclientp.schema import v2
import httpx2
import pytest

from agentpool import AgentPool
from agentpool.agents.events import RunStartedEvent, StreamCompleteEvent
from agentpool.agents.opencode_v2_agent import OpenCodeV2Agent
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent
from opencode_v2_sdk.client import OpenCodeV2Client, OpenCodeV2Error
from tests.agents.opencode_v2_agent.test_opencode_v2_agent import _FakeV2Server


if TYPE_CHECKING:
    from agentpool.agents.base_agent import BaseAgent


def _client(server: _FakeV2Server) -> tuple[httpx2.AsyncClient, OpenCodeV2Client]:
    transport = httpx2.MockTransport(server.handle)
    http = httpx2.AsyncClient(base_url="http://v2.test", transport=transport)
    return http, OpenCodeV2Client("http://v2.test", http_client=http)


async def _acp(agent: OpenCodeV2Agent) -> tuple[AgentPoolACPAgent, AsyncMock]:
    conn = AsyncMock()
    acp = AgentPoolACPAgent(conn=conn, default_agent=agent)
    info = v2.Implementation(name="t", version="1")
    await acp.initialize(v2.InitializeRequest(protocol_version=2, info=info))
    return acp, conn


def _push_external_turn(server: _FakeV2Server) -> None:
    """A turn another OpenCode client drives on ``ses_1``."""
    text = {"sessionID": "ses_1", "assistantMessageID": "msg_x", "ordinal": 0}
    for i, (kind, data) in enumerate([
        ("session.execution.started", {"sessionID": "ses_1"}),
        ("session.text.delta", {**text, "delta": "external"}),
        ("session.execution.succeeded", {"sessionID": "ses_1"}),
    ]):
        # Deltas aren't durable (no sequence number)
        durable = kind != "session.text.delta"
        server.push_event({
            "id": f"evt_{i}",
            "created": 1000 + i,
            "type": kind,
            "data": data,
            **(
                {"durable": {"aggregateID": "ses_1", "seq": 10 + i}}
                if durable
                else {"location": {"directory": "/work"}}
            ),
        })


async def test_model_switch_before_first_prompt_shows_the_chosen_model() -> None:
    """#4: the picker shows the model chosen before a server session exists."""
    server = _FakeV2Server()
    http, client = _client(server)
    agent = OpenCodeV2Agent(
        name="oc", client=client, model="anthropic/claude-sonnet-4-5", enable_logging=False
    )
    async with http, agent:
        await agent.set_model("openai/gpt-5")
        assert agent.model_name == "openai/gpt-5"
        option = next(o for o in agent.config_options if o.id == "model")
        assert option.current(agent) == "openai/gpt-5"
        await agent._ensure_session(client)
        [body] = [b for m, p, b in server.calls if (m, p) == ("POST", "/api/session")]
        assert body["model"] == {"id": "gpt-5", "providerID": "openai"}


async def test_new_session_shows_the_configured_model() -> None:
    """#4: after ``/clear`` the display follows the model the next session is created with."""
    server = _FakeV2Server()
    http, client = _client(server)
    agent = OpenCodeV2Agent(name="oc", client=client, model="openai/gpt-5", enable_logging=False)
    async with http, agent:
        assert await agent.load_session("ses_1") is not None  # Runs anthropic/claude-sonnet-4-5
        assert agent.model_name == "anthropic/claude-sonnet-4-5"
        await agent.start_new_session()
        assert agent.model_name == "openai/gpt-5"
        await agent.set_model("anthropic/claude-sonnet-4-5")
        assert agent.model_name == "anthropic/claude-sonnet-4-5"


async def test_listed_server_session_can_be_resumed() -> None:
    """#5: every ID ``session/list`` advertises can be resumed, and gets a storage record."""
    server = _FakeV2Server()
    http, client = _client(server)
    pool = AgentPool()
    agent = OpenCodeV2Agent(name="oc", client=client, agent_pool=pool)
    pool.register("oc", agent)
    async with http, pool, agent:
        acp, _ = await _acp(agent)
        listed = await acp.list_sessions(v2.ListSessionsRequest())
        assert [s.session_id for s in listed.sessions] == ["ses_1"]
        await acp.resume_session(v2.ResumeSessionRequest(session_id="ses_1", cwd="/work"))
        session = pool.sessions.get("ses_1")
        assert session is not None
        assert session.sdk_session_id == "ses_1"
        assert [m.content for m in session.history.chat_messages] == [
            "Earlier question",
            "Earlier answer",
        ]
        stored = await pool.storage.load_session("ses_1")
        assert stored is not None
        assert stored.sdk_session_id == "ses_1"


async def test_unknown_session_still_not_found() -> None:
    """#5: an ID neither storage nor the server knows stays ``resource_not_found``."""
    server = _FakeV2Server()
    http, client = _client(server)
    pool = AgentPool()
    agent = OpenCodeV2Agent(name="oc", client=client, agent_pool=pool)
    pool.register("oc", agent)
    async with http, pool, agent:
        assert not await agent.has_backend_session("ses_404")
        acp, _ = await _acp(agent)
        with pytest.raises(RequestError) as exc_info:
            await acp.resume_session(v2.ResumeSessionRequest(session_id="ses_404", cwd="/work"))
        assert exc_info.value.code == -32002  # resource_not_found
        assert await pool.storage.load_session("ses_404") is None


async def test_external_turn_streams_to_resumed_idle_session() -> None:
    """#11: a turn driven from another client reaches the resumed ACP session, unprompted."""
    server = _FakeV2Server()
    http, client = _client(server)
    pool = AgentPool()
    agent = OpenCodeV2Agent(name="oc", client=client, agent_pool=pool)
    pool.register("oc", agent)
    bg: list[BaseAgent.BackgroundEvent] = []
    agent.background_event.connect(bg.append)
    async with http, pool, agent:
        await pool.storage.log_session(session_id="pool_1", node_name="oc")
        await pool.storage.update_sdk_session_id("pool_1", "ses_1")
        acp, conn = await _acp(agent)
        await acp.resume_session(v2.ResumeSessionRequest(session_id="pool_1", cwd="/work"))
        assert agent.session_id is None  # Resumed in its own session, not the agent's
        _push_external_turn(server)
        async with asyncio.timeout(5):
            while not any(isinstance(b.event, StreamCompleteEvent) for b in bg):
                await asyncio.sleep(0.01)
        assert any(isinstance(b.event, RunStartedEvent) for b in bg)
        assert {b.session_id for b in bg} == {"pool_1"}
        async with asyncio.timeout(5):  # The ACP session forwards them to its client
            while "external" not in str(conn.mock_calls):
                await asyncio.sleep(0.01)


async def test_sse_loop_reconnects_after_clean_end_of_stream() -> None:
    """#11: the server ending the event stream doesn't end idle forwarding for good."""
    server = _FakeV2Server()
    http, client = _client(server)
    agent = OpenCodeV2Agent(name="oc", client=client, enable_logging=False)
    bg: list[BaseAgent.BackgroundEvent] = []
    agent.background_event.connect(bg.append)
    async with http, agent:
        assert await agent.load_session("ses_1") is not None
        task = agent._sse_task
        assert task is not None
        server.event_queue.put_nowait(None)  # Server closes the stream cleanly
        async with asyncio.timeout(5):
            while len([p for _, p, _ in server.calls if p == "/api/event"]) < 2:
                await asyncio.sleep(0.01)
        assert not task.done()
        _push_external_turn(server)  # Arrives over the new connection
        async with asyncio.timeout(5):
            while not any(isinstance(b.event, StreamCompleteEvent) for b in bg):
                await asyncio.sleep(0.01)


async def test_sse_loop_backs_off_on_401() -> None:
    """A rejected event stream (stale password) is retried with backoff, logged once."""
    server = _FakeV2Server()
    event_requests: list[float] = []
    loop = asyncio.get_running_loop()

    def handle(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/event":
            event_requests.append(loop.time())
            return httpx2.Response(401, text="Unauthorized")
        return server.handle(request)

    http = httpx2.AsyncClient(base_url="http://v2.test", transport=httpx2.MockTransport(handle))
    client = OpenCodeV2Client("http://v2.test", http_client=http)
    agent = OpenCodeV2Agent(name="oc", client=client, enable_logging=False)
    logged: list[Exception] = []
    log_failure = agent._log_sse_failure

    def spy(exc: Exception) -> None:
        logged.append(exc)
        log_failure(exc)

    agent._log_sse_failure = spy  # type: ignore[method-assign]
    async with http, agent:
        await asyncio.sleep(1.2)
    # Without backoff: a request every 0.25 s (5 or more); with it: 0, 0.25, 0.75
    assert 2 <= len(event_requests) <= 3, event_requests
    gaps = [b - a for a, b in itertools.pairwise(event_requests)]
    assert gaps == sorted(gaps)
    [error] = logged  # Once for the run of failures, not per attempt
    assert isinstance(error, OpenCodeV2Error)
    assert error.status_code == 401
