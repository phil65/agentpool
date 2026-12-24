"""A limited message query (e.g. to continue a session) returns the newest messages."""

from datetime import timedelta
from typing import TYPE_CHECKING

import pytest

from agentpool.messaging import ChatMessage
from agentpool.utils.time_utils import get_now
from agentpool_config.session import SessionQuery
from agentpool_config.storage import FileStorageConfig, MemoryStorageConfig, SQLStorageConfig
from agentpool_storage.file_provider import FileProvider
from agentpool_storage.memory_provider import MemoryStorageProvider
from agentpool_storage.sql_provider import SQLModelProvider


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from agentpool_storage.base import StorageProvider


@pytest.fixture(params=["sql", "file", "memory"])
async def provider(
    request: pytest.FixtureRequest, tmp_path: Path
) -> AsyncIterator[StorageProvider]:
    storage: StorageProvider
    match request.param:
        case "sql":
            url = f"sqlite+aiosqlite:///{tmp_path / 'history.db'}"
            storage = SQLModelProvider(SQLStorageConfig(url=url))
        case "file":
            storage = FileProvider(FileStorageConfig(path=str(tmp_path / "store.json")))
        case _:
            storage = MemoryStorageProvider(MemoryStorageConfig())
    start = get_now() - timedelta(minutes=10)
    async with storage:
        for i in range(1, 7):
            message = ChatMessage(
                content=f"m{i}",
                role="user" if i % 2 else "assistant",
                session_id="other" if i == 6 else "chat",
                timestamp=start + timedelta(minutes=i),
            )
            await storage.log_message(message=message)
        yield storage


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (SessionQuery(name="chat"), ["m1", "m2", "m3", "m4", "m5"]),
        (SessionQuery(name="chat", limit=2), ["m4", "m5"]),
        (SessionQuery(name="chat", limit=2, roles={"user"}), ["m3", "m5"]),
        (SessionQuery(limit=3), ["m4", "m5", "m6"]),
        (SessionQuery(name="chat", limit=10), ["m1", "m2", "m3", "m4", "m5"]),
        (SessionQuery(name="nothing", limit=2), []),
    ],
    ids=["all", "limit", "limit-roles", "limit-only", "limit-above-count", "no-match"],
)
async def test_limit_keeps_the_newest_messages(
    provider: StorageProvider, query: SessionQuery, expected: list[str]
) -> None:
    messages = await provider.filter_messages(query)
    assert [m.content for m in messages] == expected
