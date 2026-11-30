"""SQL providers sharing one engine (one per database URL)."""

from agentpool_config.storage import SQLStorageConfig
from agentpool_storage.sql_provider import SQLModelProvider


async def test_closing_one_provider_keeps_the_shared_engine_for_the_others() -> None:
    url = "sqlite+aiosqlite:///:memory:"
    async with SQLModelProvider(SQLStorageConfig(url=url)) as outer:
        async with SQLModelProvider(SQLStorageConfig(url=url)) as inner:
            assert inner.engine is outer.engine
        # Disposing the shared engine here would drop the in-memory database.
        assert await outer.get_session_counts() == (0, 0)


async def test_a_new_provider_works_after_the_last_one_closed() -> None:
    url = "sqlite+aiosqlite:///:memory:"
    async with SQLModelProvider(SQLStorageConfig(url=url)) as first:
        assert await first.get_session_counts() == (0, 0)
    async with SQLModelProvider(SQLStorageConfig(url=url)) as second:
        assert await second.get_session_counts() == (0, 0)
