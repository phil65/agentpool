"""Idempotency keys of concurrent prompts of one session all persist (#69)."""

import asyncio
from typing import TYPE_CHECKING

from agentpool import AgentPool, AgentsManifest
from agentpool_config.storage import SQLStorageConfig, StorageConfig
from agentpool_server.acp_server.idempotency import (
    METADATA_KEY,
    SessionStorageIdempotencyBackend,
)


if TYPE_CHECKING:
    from pathlib import Path


async def test_concurrent_keys_of_one_session_are_all_stored(tmp_path: Path) -> None:
    from aclientp.v2.idempotency import IdempotencyStore

    url = f"sqlite+aiosqlite:///{tmp_path / 'h.db'}"
    storage = StorageConfig(providers=[SQLStorageConfig(url=url)])
    async with AgentPool(AgentsManifest(storage=storage)) as pool:
        await pool.storage.log_session(session_id="s1", node_name="a")
        store = IdempotencyStore(SessionStorageIdempotencyBackend(pool.storage))

        async def prompt(index: int) -> None:
            async with store.claim("s1", f"k{index}") as claim:
                await claim.record(f"m{index}")

        await asyncio.gather(*(prompt(i) for i in range(10)))
        data = await pool.storage.load_session("s1")
        assert data is not None
        assert data.metadata[METADATA_KEY]["s1"] == {f"k{i}": f"m{i}" for i in range(10)}
        # After a restart (a new backend: nothing in memory), every key is still known
        fresh = SessionStorageIdempotencyBackend(pool.storage)
        assert [await fresh.get("s1", f"k{i}") for i in range(10)] == [f"m{i}" for i in range(10)]
