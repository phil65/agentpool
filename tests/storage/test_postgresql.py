"""SQL storage on PostgreSQL: the server ``AGENTPOOL_TEST_POSTGRES_URL`` names, else skipped.

Each test gets a database of its own, dropped afterwards. The user needs the right to create
one, e.g. ``postgresql://postgres:password@localhost:5432/postgres``.
"""

import asyncio
from datetime import UTC, datetime, timedelta, timezone
import os
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from sqlalchemy.engine import make_url

from agentpool.messaging import ChatMessage
from agentpool.sessions.models import ProjectData, SessionData
from agentpool_config.session import SessionQuery
from agentpool_config.storage import SQLStorageConfig
from agentpool_storage.models import QueryFilters, StatsFilters
from agentpool_storage.sql_provider import SQLModelProvider
from agentpool_storage.sql_provider.models import UTCDateTime


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

URL_VARIABLE = "AGENTPOOL_TEST_POSTGRES_URL"

WHEN = datetime(2026, 1, 2, 3, 4, tzinfo=timezone(timedelta(hours=2)))


@pytest.fixture
async def database() -> AsyncIterator[str]:
    """The URL of a new PostgreSQL database."""
    if not (server := os.environ.get(URL_VARIABLE)):
        pytest.skip(f"{URL_VARIABLE} is not set")
    asyncpg = pytest.importorskip("asyncpg")
    name = f"agentpool_test_{uuid4().hex}"
    connection = await asyncpg.connect(server)
    try:
        await connection.execute(f"CREATE DATABASE {name}")
        yield make_url(server).set(database=name).render_as_string(hide_password=False)
        await connection.execute(f"DROP DATABASE {name} WITH (FORCE)")
    finally:
        await connection.close()


@pytest.mark.parametrize(
    "value", [WHEN, WHEN.astimezone(UTC), WHEN.astimezone(UTC).replace(tzinfo=None)]
)
def test_times_are_bound_without_a_zone(value: datetime):
    """PostgreSQL's driver refuses a time with a zone for the columns, which have none."""
    bound = UTCDateTime().process_bind_param(value, None)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
    assert bound == datetime(2026, 1, 2, 1, 4)


async def test_several_open_a_new_database_at_once(database: str):
    providers = [SQLModelProvider(SQLStorageConfig(url=database)) for _ in range(3)]
    async with asyncio.timeout(60):
        await asyncio.gather(*(provider._init_database() for provider in providers))
    async with providers[0] as provider:
        assert await provider.list_sessions() == []


async def test_everything_is_stored(database: str):
    async with SQLModelProvider(SQLStorageConfig(url=database)) as provider:
        await provider.log_session(session_id="s1", node_name="a", start_time=WHEN)
        nul = ChatMessage[str](content="1\x002", role="assistant", session_id="s1", name="a")
        nul.timestamp = WHEN
        await provider.log_message(message=nul)
        answer = ChatMessage[str](content="Hello", role="assistant", session_id="s1", name="a")
        await provider.log_message(message=answer)
        await provider.save_session(SessionData(session_id="s1", agent_name="a", cwd="/x"))
        await provider.log_command(agent_name="a", session_id="s1", command="/help")
        await provider.save_project(ProjectData(project_id="p", worktree="/x"))

        messages = await provider.get_session_messages("s1")
        assert [m.content for m in messages] == ["1\N{REPLACEMENT CHARACTER}2", "Hello"]
        assert messages[0].timestamp == WHEN
        recent = await provider.filter_messages(SessionQuery(name="s1", since="1h"))
        assert [m.message_id for m in recent] == [answer.message_id]
        found = await provider.get_sessions(QueryFilters(query="hello"))
        assert [session["id"] for session in found] == ["s1"]
        cutoff = datetime.now(UTC) - timedelta(days=1)
        stats = await provider.get_session_stats(StatsFilters(cutoff=cutoff, group_by="agent"))
        assert stats["a"]["messages"] == 1
        assert [s.session_id for s in await provider.list_sessions()] == ["s1"]
        assert await provider.get_commands("a", "s1") == ["/help"]
        assert [p.project_id for p in await provider.list_projects()] == ["p"]
        assert await provider.delete_session("s1")
        assert await provider.reset(hard=True) == (0, 0)
