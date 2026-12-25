"""Sessions that agents list from their backend: all pages, the newest first."""

from datetime import UTC, datetime, timedelta
import json
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

from aclientp.exceptions import RequestError
from aclientp.schema import v2
from httpx2 import ASGITransport, AsyncClient
import pytest

from agentpool import AgentPool, AgentsManifest
from agentpool.agents.acp_agent import ACPAgent
from agentpool.agents.opencode_v2_agent import OpenCodeV2Agent
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent
from agentpool_server.opencode_v2_server.event_store import EventStore
from agentpool_server.opencode_v2_server.server import create_app
from opencode_v2_sdk.client import OpenCodeV2Client


if TYPE_CHECKING:
    from pathlib import Path


class _PagedConnection:
    """An ACP agent with ``count`` sessions, sent ``size`` at a time."""

    def __init__(self, count: int, *, size: int = 50, circles: bool = False) -> None:
        self.count, self.size, self.circles = count, size, circles
        self.asked: list[tuple[str | None, str | None]] = []
        self.fails_at: int | None = None
        self.other_folders = range(0)

    async def list_sessions(self, request: v2.ListSessionsRequest) -> v2.ListSessionsResponse:
        cursor = request.cursor if v2.is_set(request.cursor) else None
        self.asked.append((cursor, request.cwd if v2.is_set(request.cwd) else None))
        start = int(cursor or 0) % self.count if self.circles else int(cursor or 0)
        if start == self.fails_at:
            raise RequestError.internal_error()
        end = min(start + self.size, self.count)
        sessions = [v2.SessionInfo(session_id=f"s{i}", cwd="/w") for i in range(start, end)]
        sessions = [s for s in sessions if int(s.session_id[1:]) not in self.other_folders]
        if end < self.count or self.circles:
            return v2.ListSessionsResponse(sessions=sessions, next_cursor=str(end))
        return v2.ListSessionsResponse(sessions=sessions)


def _acp_agent(connection: _PagedConnection) -> ACPAgent[None]:
    agent = ACPAgent[None](command="unused", name="acp")
    agent._connection = connection  # type: ignore[assignment]  # ty: ignore[invalid-assignment]
    agent._lists_sessions = True
    return agent


async def test_acp_agent_lists_all_pages() -> None:
    connection = _PagedConnection(120)
    sessions = await _acp_agent(connection).list_sessions(cwd="/w")
    assert [s.session_id for s in sessions] == [f"s{i}" for i in range(120)]
    assert connection.asked == [(None, "/w"), ("50", "/w"), ("100", "/w")]


async def test_acp_agent_asks_for_no_more_pages_than_the_limit_needs() -> None:
    connection = _PagedConnection(120)
    sessions = await _acp_agent(connection).list_sessions(limit=60)
    assert len(sessions) == 60
    assert len(connection.asked) == 2


async def test_acp_agent_stops_when_the_pages_repeat() -> None:
    connection = _PagedConnection(70, circles=True)
    assert len(await _acp_agent(connection).list_sessions()) == 70


async def test_acp_agent_goes_on_after_an_empty_page() -> None:
    """An agent can cut the pages first and then leave out other folders' sessions."""
    connection = _PagedConnection(120)
    connection.other_folders = range(50)
    assert len(await _acp_agent(connection).list_sessions()) == 70


async def test_acp_agent_keeps_the_pages_before_a_failing_one() -> None:
    connection = _PagedConnection(120)
    connection.fails_at = 50
    assert len(await _acp_agent(connection).list_sessions()) == 50


async def test_opencode_agent_lists_all_pages(tmp_path: Path) -> None:
    """The server sends 50 sessions at a time, and a cursor with the last page as well."""
    manifest = AgentsManifest.model_validate({
        "agents": {"main": {"type": "native", "model": "test"}},
        "storage": {"providers": [{"type": "memory"}]},
    })
    async with AgentPool(manifest) as pool:
        app = create_app(pool, working_dir=str(tmp_path), store=EventStore(tmp_path / "events"))
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http,
        ):
            for _ in range(105):
                (await http.post("/api/session", json={"agent": "main"})).raise_for_status()
            client = OpenCodeV2Client("http://test", http_client=http)
            agent = OpenCodeV2Agent[None](name="oc", client=client)
            agent._client = client  # As once it is entered (which also follows the events)
            sessions = await agent.list_sessions()
            assert len({s.session_id for s in sessions}) == len(sessions) == 105
            newest = await agent.list_sessions(limit=60)
            assert [s.session_id for s in newest] == [s.session_id for s in sessions[:60]]


@pytest.fixture
def claude_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Claude Code's folder with eight sessions, the newest not in the first project."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / ".claude"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    now = datetime.now(UTC)
    for i in range(8):
        folder = tmp_path / f".claude/projects/-work-p{i * 5 % 3}"
        folder.mkdir(parents=True, exist_ok=True)
        entry = {
            "type": "user",
            "uuid": f"u{i}",
            "parentUuid": None,
            "sessionId": f"session-{i}",
            "timestamp": (now - timedelta(days=i)).isoformat().replace("+00:00", "Z"),
            "cwd": f"/work/p{i * 5 % 3}",
            "version": "3.0.0",
            "userType": "external",
            "isSidechain": False,
            "message": {"role": "user", "content": f"{i} days old"},
        }
        text = json.dumps(entry) + "\n"
        (folder / f"session-{i}.jsonl").write_text(text, encoding="utf-8")
    return tmp_path


def _claude_pool(*storage: dict[str, Any]) -> AgentPool[None]:
    agents = {
        "cc": {"type": "claude_code"},
        "main": {"type": "native", "model": "test"},
    }
    config = {"agents": agents, "storage": {"providers": list(storage)}}
    return AgentPool(AgentsManifest.model_validate(config))


async def test_claude_code_agent_lists_its_sessions(claude_home: Path) -> None:
    agent = _claude_pool({"type": "memory"}).get_agent("cc")
    sessions = await agent.list_sessions()
    assert [s.title for s in sessions] == [f"{i} days old" for i in range(8)]
    assert [s.title for s in await agent.list_sessions(limit=3)] == [s.title for s in sessions[:3]]
    assert [s.title for s in await agent.list_sessions(cwd="/work/p2", limit=2)] == [
        "1 days old",
        "4 days old",
    ]


async def test_acp_client_sees_the_sessions_of_a_claude_code_agent(claude_home: Path) -> None:
    agent = _claude_pool({"type": "memory"}).get_agent("cc")
    acp = AgentPoolACPAgent(conn=AsyncMock(), default_agent=agent)
    client = v2.Implementation(name="test", version="1")
    await acp.initialize(v2.InitializeRequest(protocol_version=2, info=client))
    listed = await acp.list_sessions(v2.ListSessionsRequest())
    assert [s.session_id for s in listed.sessions] == [f"session-{i}" for i in range(8)]


async def test_the_listed_sessions_are_those_of_the_saving_storage(claude_home: Path) -> None:
    """Whatever other storage comes first; without a saving one, the first that can list."""
    claude = {"type": "claude", "path": str(claude_home / ".claude")}
    async with _claude_pool(claude, {"type": "memory"}) as pool:
        saved = pool.sessions.create("main")
        await pool.storage.save_session(saved.data)
        assert await pool.storage.list_session_ids() == [saved.session_id]
        assert [s.session_id for s in await pool.get_agent("main").list_sessions()] == [
            saved.session_id
        ]
    async with _claude_pool(claude) as pool:
        titles = [s.title for s in await pool.get_agent("main").list_sessions(limit=2)]
        assert titles == ["0 days old", "1 days old"]
    async with _claude_pool({"type": "codex"}) as pool:
        assert await pool.storage.list_session_ids() == []
        assert await pool.storage.list_sessions() == []
