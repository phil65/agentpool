"""Setting up a SQL database: by several at once, after ``auto_migration: false``, too new."""

import asyncio
import sqlite3
from typing import TYPE_CHECKING

import pytest

from agentpool_config.storage import SQLStorageConfig
from agentpool_storage.sql_provider import SQLModelProvider


if TYPE_CHECKING:
    from pathlib import Path


def _provider(path: Path, *, auto_migration: bool = True) -> SQLModelProvider:
    url = f"sqlite:///{path.as_posix()}"
    return SQLModelProvider(SQLStorageConfig(url=url, auto_migration=auto_migration))


async def _open(provider: SQLModelProvider) -> None:
    async with provider:
        await provider.log_session(session_id="s1", node_name="a", agent_type="native")
        [session] = await provider.list_sessions()
        assert session.agent_type == "native"


async def test_several_open_a_new_database_at_once(tmp_path: Path) -> None:
    """One sets it up, the others wait for that instead of creating the same tables."""
    path = tmp_path / "new.db"
    providers = [_provider(path) for _ in range(4)]
    await asyncio.gather(*(provider._init_database() for provider in providers))
    await _open(providers[0])


async def test_a_database_made_without_migrations_can_be_migrated(tmp_path: Path) -> None:
    """Removing ``auto_migration: false`` from the config doesn't stop the start."""
    path = tmp_path / "tables.db"
    await _open(_provider(path, auto_migration=False))
    await _open(_provider(path))


async def test_a_database_of_a_newer_version_is_named(tmp_path: Path) -> None:
    path = tmp_path / "newer.db"
    await _open(_provider(path))
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE alembic_version SET version_num = 'ffff00001111'")
    conn.close()
    with pytest.raises(RuntimeError, match=r"newer\.db was changed by a newer version"):
        await _open(_provider(path))
