"""Conversation queries return the newest matching conversations first."""

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from agentpool.messaging import ChatMessage
from agentpool_config.storage import MemoryStorageConfig, SQLStorageConfig
from agentpool_storage.memory_provider import MemoryStorageProvider
from agentpool_storage.models import QueryFilters
from agentpool_storage.sql_provider import SQLModelProvider


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from agentpool_storage.base import StorageProvider


START = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture(params=["sql", "memory"])
async def provider(
    request: pytest.FixtureRequest, tmp_path: Path
) -> AsyncIterator[StorageProvider]:
    storage: StorageProvider
    if request.param == "sql":
        storage = SQLModelProvider(
            SQLStorageConfig(url=f"sqlite+aiosqlite:///{tmp_path / 'history.db'}")
        )
    else:
        storage = MemoryStorageProvider(MemoryStorageConfig())
    async with storage:
        for day, (session_id, model) in enumerate([("s1", "a"), ("s2", "b"), ("s3", "a")]):
            await storage.log_session(
                session_id=session_id, node_name="agent", start_time=START + timedelta(days=day)
            )
            message = ChatMessage(
                content=f"text of {session_id}",
                role="assistant",
                session_id=session_id,
                model_name=model,
            )
            await storage.log_message(message=message)
        yield storage


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        (QueryFilters(), ["s3", "s2", "s1"]),
        (QueryFilters(limit=2), ["s3", "s2"]),
        (QueryFilters(limit=1, query="s2"), ["s2"]),
        (QueryFilters(limit=1, model="b"), ["s2"]),
        (QueryFilters(limit=1, since=START + timedelta(hours=1)), ["s3"]),
        (QueryFilters(limit=1, query="nothing"), []),
    ],
    ids=["all", "limit", "limit-query", "limit-model", "limit-since", "no-match"],
)
async def test_newest_matching_sessions_first(
    provider: StorageProvider, filters: QueryFilters, expected: list[str]
) -> None:
    sessions = await provider.get_sessions(filters)
    assert [session["id"] for session in sessions] == expected
    if expected:
        assert [m.content for m in sessions[0]["messages"]] == [f"text of {expected[0]}"]
