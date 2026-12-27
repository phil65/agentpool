"""Regressions of phil65/agentpool#150: replays, listing and deletion of server sessions."""

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

from aclientp.exceptions import RequestError
from aclientp.schema import v2
import anyio
import httpx2
import pytest

from agentpool import AgentPool
from agentpool.agents.events import StreamCompleteEvent
from agentpool.agents.opencode_v2_agent import OpenCodeV2Agent
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent
from agentpool_server.opencode_v2_server.event_store import EventStore
from agentpool_server.opencode_v2_server.server import create_app
from agentpool_server.served_turns.conversations import Conversations
from opencode_v2_sdk.client import OpenCodeV2Client
from tests.agents.opencode_v2_agent.test_opencode_v2_agent import _FakeV2Server


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from agentpool.agents.base_agent import BaseAgent
    from agentpool.sessions import SessionData


MODEL = {"id": "claude-sonnet-4-5", "providerID": "anthropic"}


class _SharedServer(_FakeV2Server):
    """A server that keeps its sessions; ``ses_user`` is one another client made."""

    def __init__(self) -> None:
        super().__init__()
        self.sessions: dict[str, dict[str, Any]] = {}
        self.messages: list[dict[str, Any]] = []
        self.add("ses_user", {})

    def add(self, session_id: str, body: dict[str, Any]) -> dict[str, Any]:
        tokens = {"input": 0, "output": 0, "reasoning": 0, "cache": {"read": 0, "write": 0}}
        self.sessions[session_id] = {
            "id": session_id,
            "projectID": "proj_1",
            "cost": 0,
            "tokens": tokens,
            "time": {"created": 1000, "updated": 1000},
            "location": {"directory": "/work"},
            "metadata": body.get("metadata"),
        }
        return self.sessions[session_id]

    def add_turn(self, number: int, question: str, answer: str) -> None:
        self.messages += [
            {
                "id": f"msg_u{number}",
                "type": "user",
                "time": {"created": 1000},
                "text": question,
            },
            {
                "id": f"msg_a{number}",
                "type": "assistant",
                "time": {"created": 1000},
                "agent": "build",
                "model": MODEL,
                "content": [{"type": "text", "text": answer}],
                "finish": "stop",
            },
        ]

    def _handle_session(self, method: str, path: str, body: Any) -> httpx2.Response | None:
        json: Any
        match method, path.split("/")[3:]:
            case "GET", []:
                json = {"data": list(self.sessions.values()), "cursor": {}}
            case "POST", []:
                number = sum(made.startswith("ses_made") for made in self.sessions)
                json = {"data": self.add(f"ses_made{number or ''}", body)}
            case "POST", [session_id, "fork"]:
                json = {"data": self.add("ses_fork", self.sessions[session_id])}
            case "GET", [_, "message"]:
                json = {"data": self.messages, "cursor": {}}
            case "GET", [session_id] if session_id in self.sessions:
                json = {"data": self.sessions[session_id]}
            case "PATCH", [session_id] if "metadata" in body:
                self.sessions[session_id]["metadata"] = body["metadata"]
                return httpx2.Response(204)
            case "DELETE", [session_id]:
                del self.sessions[session_id]
                return httpx2.Response(204)
            case _:
                return self._handle_session_action(method, path, body)
        return httpx2.Response(200, json=json)


@asynccontextmanager
async def _serving(server: _SharedServer) -> AsyncIterator[OpenCodeV2Agent]:
    transport = httpx2.MockTransport(server.handle)
    async with httpx2.AsyncClient(base_url="http://v2.test", transport=transport) as http:
        client = OpenCodeV2Client("http://v2.test", http_client=http)
        pool = AgentPool()
        agent = OpenCodeV2Agent(name="oc", client=client, agent_pool=pool)
        pool.register("oc", agent)
        async with pool, agent:
            yield agent


async def _acp(agent: OpenCodeV2Agent) -> tuple[AgentPoolACPAgent, AsyncMock]:
    conn = AsyncMock()
    acp = AgentPoolACPAgent(conn=conn, default_agent=agent)
    info = v2.Implementation(name="t", version="1")
    await acp.initialize(v2.InitializeRequest(protocol_version=2, info=info))
    return acp, conn


async def _server_session(agent: OpenCodeV2Agent, session_id: str) -> str:
    """Give the agentpool session its session on the server, as its first turn does."""
    assert agent.agent_pool is not None
    client = agent._require_client()
    session = await agent.agent_pool.sessions.open(session_id, "oc")
    with agent.use_session(session):
        return await agent._ensure_session(client)


async def _external_turn(server: _SharedServer, agent: OpenCodeV2Agent, session_id: str) -> None:
    """Another client runs a turn on the server's session; waits until we saw it."""
    done = asyncio.Event()

    async def watch(background: BaseAgent.BackgroundEvent) -> None:
        if isinstance(background.event, StreamCompleteEvent):
            done.set()

    agent.background_event.connect(watch)
    server.add_turn(2, "asked elsewhere", "answered elsewhere")
    for number, kind in enumerate(("started", "succeeded")):
        server.push_event({
            "id": f"evt_{number}",
            "created": 1000,
            "type": f"session.execution.{kind}",
            "data": {"sessionID": session_id},
            "durable": {"aggregateID": session_id, "seq": 10 + number},
        })
    async with asyncio.timeout(5):
        await done.wait()


async def test_replay_has_the_turns_other_clients_ran() -> None:
    """Reopening an open session replays what was run on its server session meanwhile."""
    server = _SharedServer()
    server.add_turn(1, "asked first", "answered first")
    async with _serving(server) as agent:
        acp, conn = await _acp(agent)
        resume = v2.ResumeSessionRequest(
            session_id="ses_user", cwd="/work", replay_from=v2.ReplayFromStart()
        )
        await acp.resume_session(resume)
        assert "answered first" in str(conn.mock_calls)
        assert "answered elsewhere" not in str(conn.mock_calls)
        await _external_turn(server, agent, "ses_user")

        conn.reset_mock()
        await acp.resume_session(resume)
        replayed = str(conn.mock_calls)
        texts = ("asked first", "answered first", "asked elsewhere", "answered elsewhere")
        assert [text for text in texts if text in replayed] == list(texts)


async def test_history_stays_when_our_turn_starts_meanwhile() -> None:
    server = _SharedServer()
    server.add_turn(1, "asked first", "answered first")
    async with _serving(server) as agent:
        assert await agent.load_session("ses_user") is not None
        await _external_turn(server, agent, "ses_user")
        known = agent.conversation.get_history()
        await agent.refresh_history(is_idle=lambda: False)
        assert agent.conversation.get_history() == known
        await agent.refresh_history(is_idle=lambda: True)  # Still to do
        assert len(agent.conversation.get_history()) == len(known) + 2


async def test_turns_missed_while_disconnected_are_loaded() -> None:
    """The history is reloaded each time: no event tells of what ran meanwhile."""
    server = _SharedServer()
    server.add_turn(1, "asked first", "answered first")
    async with _serving(server) as agent:
        assert await agent.load_session("ses_user") is not None
        server.add_turn(2, "asked elsewhere", "answered elsewhere")
        await agent.refresh_history(is_idle=lambda: True)
        assert agent.conversation.get_history()[-1].content == "answered elsewhere"


async def test_a_slow_reload_does_not_undo_a_later_one(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _SharedServer()
    server.add_turn(1, "asked first", "answered first")
    async with _serving(server) as agent:
        assert await agent.load_session("ses_user") is not None
        client = agent._require_client()
        load, may_answer = client.list_all_messages, asyncio.Event()

        async def slow(session_id: str) -> list[Any]:
            messages = await load(session_id)
            await may_answer.wait()
            return messages

        with monkeypatch.context() as patched:
            patched.setattr(client, "list_all_messages", slow)
            first = asyncio.create_task(agent.refresh_history(is_idle=lambda: True))
            await asyncio.sleep(0.05)
        server.add_turn(2, "asked elsewhere", "answered elsewhere")
        second = asyncio.create_task(agent.refresh_history(is_idle=lambda: True))
        await asyncio.sleep(0.05)
        may_answer.set()
        await asyncio.gather(first, second)
        assert agent.conversation.get_history()[-1].content == "answered elsewhere"


async def test_made_session_is_listed_as_ours() -> None:
    """One conversation is one entry, under the ID it can be continued with."""
    async with _serving(_SharedServer()) as agent:
        acp, _ = await _acp(agent)
        created = await acp.new_session(v2.NewSessionRequest(cwd="/work"))
        assert await _server_session(agent, created.session_id) == "ses_made"
        listed = await acp.list_sessions(v2.ListSessionsRequest())
        assert {s.session_id for s in listed.sessions} == {"ses_user", created.session_id}


async def test_deleting_an_acp_session_deletes_the_made_one() -> None:
    server = _SharedServer()
    async with _serving(server) as agent:
        acp, _ = await _acp(agent)
        created = await acp.new_session(v2.NewSessionRequest(cwd="/work"))
        await _server_session(agent, created.session_id)
        await acp.close_session(v2.CloseSessionRequest(session_id=created.session_id))
        assert "ses_made" in server.sessions
        await acp.delete_session(v2.DeleteSessionRequest(session_id=created.session_id))
        assert list(server.sessions) == ["ses_user"]


async def test_deleting_an_acp_session_keeps_its_fork() -> None:
    """A fork is a session of its own, the subagents' sessions go with their parent."""
    server = _SharedServer()
    async with _serving(server) as agent:
        assert agent.agent_pool is not None
        sessions = agent.agent_pool.sessions
        acp, _ = await _acp(agent)
        created = await acp.new_session(v2.NewSessionRequest(cwd="/work"))
        assert await _server_session(agent, created.session_id) == "ses_made"
        parent = sessions.get(created.session_id)
        assert parent is not None
        task = sessions.register(parent.child("oc"))
        assert await _server_session(agent, task.session_id) == "ses_made1"
        nested = sessions.register(task.child("oc", fork_history=True))
        assert await _server_session(agent, nested.session_id) == "ses_made2"
        fork = await agent.fork_session(session=parent)  # Not open on the ACP server yet
        await acp.delete_session(v2.DeleteSessionRequest(session_id=created.session_id))
        assert list(server.sessions) == ["ses_user", "ses_fork"]
        assert sessions.list_sessions() == [fork]
        stored = await agent.agent_pool.storage.list_session_ids()
        assert not {parent.session_id, task.session_id, nested.session_id} & set(stored)


async def test_closing_an_acp_session_keeps_its_fork_open() -> None:
    server = _SharedServer()
    async with _serving(server) as agent:
        assert agent.agent_pool is not None
        acp, _ = await _acp(agent)
        created = await acp.new_session(v2.NewSessionRequest(cwd="/work"))
        await _server_session(agent, created.session_id)
        fork = v2.ForkSessionRequest(session_id=created.session_id, cwd="/work")
        forked = await acp.fork_session(fork)
        await acp.close_session(v2.CloseSessionRequest(session_id=created.session_id))
        assert forked.session_id in agent.agent_pool.sessions
        assert agent._live_state("ses_fork") is not None
        await acp.delete_session(v2.DeleteSessionRequest(session_id=forked.session_id))
        assert list(server.sessions) == ["ses_user", "ses_made"]


async def test_a_session_being_deleted_is_not_opened(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _serving(_SharedServer()) as agent:
        assert agent.agent_pool is not None
        storage = agent.agent_pool.storage
        acp, _ = await _acp(agent)
        created = await acp.new_session(v2.NewSessionRequest(cwd="/work"))
        await _server_session(agent, created.session_id)
        deleting, may_delete = asyncio.Event(), asyncio.Event()
        delete = storage.delete_session

        async def slow(session_id: str) -> bool:
            deleting.set()
            await may_delete.wait()
            return await delete(session_id)

        monkeypatch.setattr(storage, "delete_session", slow)
        request = v2.DeleteSessionRequest(session_id=created.session_id)
        deleted = asyncio.create_task(acp.delete_session(request))
        await deleting.wait()
        resume = v2.ResumeSessionRequest(session_id=created.session_id, cwd="/work")
        resumed = asyncio.create_task(acp.resume_session(resume))
        await asyncio.wait([resumed], timeout=0.2)
        may_delete.set()
        await deleted
        with pytest.raises(RequestError):
            await resumed
        assert acp.session_manager.get_session(created.session_id) is None


async def test_a_deleted_session_cannot_be_reopened_while_the_server_deletes_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _SharedServer()
    async with _serving(server) as agent:
        assert agent.agent_pool is not None
        storage = agent.agent_pool.storage
        acp, _ = await _acp(agent)
        created = await acp.new_session(v2.NewSessionRequest(cwd="/work"))
        await _server_session(agent, created.session_id)
        delete = OpenCodeV2Agent.delete_backend_session
        stored: list[SessionData | None] = []

        async def deleting(self: OpenCodeV2Agent, session: SessionData) -> None:
            stored.append(await storage.load_session(session.session_id))
            await delete(self, session)

        monkeypatch.setattr(OpenCodeV2Agent, "delete_backend_session", deleting)
        # Only the live session knows the server's
        unsaved = await storage.load_session(created.session_id)
        assert unsaved is not None
        await storage.save_session(unsaved.model_copy(update={"sdk_session_id": None}))
        await acp.delete_session(v2.DeleteSessionRequest(session_id=created.session_id))
        assert stored == [None]
        assert list(server.sessions) == ["ses_user"]


async def test_a_dropped_turns_session_is_deleted_when_its_client_left() -> None:
    """Of a turn that stores nothing (`store: false`), whose request is cancelled."""
    server = _SharedServer()
    async with _serving(server) as agent:
        pool = agent.agent_pool
        assert pool is not None
        await _server_session(agent, "turn")
        session = pool.sessions.get("turn")
        assert session is not None
        with anyio.CancelScope() as request:
            request.cancel()
            await Conversations(pool, agent, None)._drop(session)
        assert "turn" not in pool.sessions
        assert list(server.sessions) == ["ses_user"]


async def test_deleting_our_session_keeps_the_users_own() -> None:
    """A session of another client that ours continued stays, also a fork of a made one."""
    server = _SharedServer()
    async with _serving(server) as agent:
        acp, _ = await _acp(agent)
        created = await acp.new_session(v2.NewSessionRequest(cwd="/work"))
        await _server_session(agent, created.session_id)
        server.add("ses_their_fork", server.sessions["ses_made"])
        for session_id in ("ses_user", "ses_their_fork"):
            await acp.resume_session(v2.ResumeSessionRequest(session_id=session_id, cwd="/work"))
            await acp.delete_session(v2.DeleteSessionRequest(session_id=session_id))
        assert list(server.sessions) == ["ses_user", "ses_made", "ses_their_fork"]


async def test_fork_belongs_to_the_session_it_was_made_for() -> None:
    server = _SharedServer()
    async with _serving(server) as agent:
        assert agent.agent_pool is not None
        await _server_session(agent, "source")
        source = agent.agent_pool.sessions.get("source")
        forked = await agent.fork_session(session=source)
        assert forked.sdk_session_id == "ses_fork"
        await agent.agent_pool.delete_backend_session(forked.data)
        assert list(server.sessions) == ["ses_user", "ses_made"]


async def test_serve_opencode_deletes_the_made_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENCODE_PASSWORD", raising=False)
    monkeypatch.delenv("OPENCODE_SERVER_PASSWORD", raising=False)
    server = _SharedServer()
    async with _serving(server) as agent:
        assert agent.agent_pool is not None
        store = EventStore(tmp_path / "events")
        app = create_app(agent.agent_pool, working_dir=str(tmp_path), store=store)
        transport = httpx2.ASGITransport(app=app)
        async with (
            app.router.lifespan_context(app),
            httpx2.AsyncClient(transport=transport, base_url="http://test") as client,
        ):
            response = await client.post("/api/session", json={})
            session_id = response.json()["data"]["id"]
            await _server_session(agent, session_id)
            assert "ses_made" in server.sessions
            assert (await client.delete(f"/api/session/{session_id}")).is_success
        assert list(server.sessions) == ["ses_user"]
