"""Sessions from before `last_active` was kept load: the migration fills it in."""

from datetime import UTC, datetime
import sqlite3
from typing import TYPE_CHECKING

from agentpool.messaging import ChatMessage
from agentpool_config.storage import SQLStorageConfig
from agentpool_storage.sql_provider import SQLModelProvider, utils


if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _config(path: Path) -> SQLStorageConfig:
    return SQLStorageConfig(url=f"sqlite+aiosqlite:///{path}")


async def test_sessions_without_last_active_load_after_the_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "old.db"
    answered = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
    async with SQLModelProvider(_config(path)) as provider:
        await provider.log_session(session_id="talked", node_name="a")
        await provider.log_session(session_id="silent", node_name="a")
        message = ChatMessage[str](
            content="hi", role="assistant", session_id="talked", timestamp=answered
        )
        await provider.log_message(message=message)
    # As the session table merge left them: no last_active (and the revision before)
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE conversation SET last_active = NULL")
        conn.execute("UPDATE alembic_version SET version_num = 'c3d4e5f6a7b8'")
        [(silent_start,)] = conn.execute(
            "SELECT start_time FROM conversation WHERE id = 'silent'"
        ).fetchall()
    monkeypatch.setattr(utils, "_migrated_databases", set())  # As a new process would
    async with SQLModelProvider(_config(path)) as provider:
        talked = await provider.load_session("talked")
        silent = await provider.load_session("silent")
        listed = await provider.list_sessions()
    assert talked is not None
    assert talked.last_active == answered  # Its latest message
    assert silent is not None
    assert silent.last_active.isoformat().startswith(str(silent_start)[:19].replace(" ", "T"))
    assert {s.session_id for s in listed} == {"talked", "silent"}
