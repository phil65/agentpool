"""A model selected through the OpenCode V2 API is stored with the pool session.

The runner sets it on the pool session (``SessionOverrides.model``) before each turn. A
change after the session's first turn stayed in memory only, so a restart lost it for
everything that reads the pool session (another protocol resuming it, the session list).
"""

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from httpx2 import ASGITransport, AsyncClient

from agentpool import AgentPool
from agentpool.models.manifest import AgentsManifest
from agentpool_server.opencode_v2_server.event_store import EventStore
from agentpool_server.opencode_v2_server.server import create_app
from tests.servers.opencode_v2_server.conftest import create_session, prompt_and_wait


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    import pytest

    from agentpool_server.opencode_v2_server.catalog import ModelRef
    from agentpool_server.opencode_v2_server.state import ServerState


def _manifest(db: Path) -> AgentsManifest:
    return AgentsManifest.model_validate({
        "agents": {"helper": {"type": "native", "model": "test"}},
        "storage": {"providers": [{"type": "sql", "url": f"sqlite+aiosqlite:///{db}"}]},
    })


@asynccontextmanager
async def _running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[tuple[AgentPool[Any], AsyncClient]]:
    """A pool on a SQLite file and the V2 app on an event store, both in ``tmp_path``."""
    monkeypatch.delenv("OPENCODE_PASSWORD", raising=False)
    monkeypatch.delenv("OPENCODE_SERVER_PASSWORD", raising=False)
    async with AgentPool(_manifest(tmp_path / "history.db")) as pool:
        app = create_app(pool, working_dir=str(tmp_path), store=EventStore(tmp_path / "events"))
        state: ServerState = app.state.v2_state

        async def resolve(node: Any, ref: ModelRef) -> str | None:  # Two test models
            return f"test:{ref.id}" if ref.provider_id == "test" else None

        monkeypatch.setattr(state.catalog, "resolve_model", resolve)
        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                yield pool, client


async def _select(client: AsyncClient, session_id: str, model_id: str) -> None:
    body = {"model": {"id": model_id, "providerID": "test"}}
    response = await client.post(f"/api/session/{session_id}/model", json=body)
    assert response.status_code == 204, response.text


async def test_model_changed_after_the_first_turn_survives_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _running(tmp_path, monkeypatch) as (pool, client):
        session_id = await create_session(client)
        await _select(client, session_id, "first")
        await prompt_and_wait(client, session_id, "hi")
        await _select(client, session_id, "second")
        await prompt_and_wait(client, session_id, "again")
        live = pool.sessions.get(session_id)
        assert live is not None
        assert live.overrides.model == "test:second"

    async with _running(tmp_path, monkeypatch) as (pool, _client):  # A restart
        restored = await pool.sessions.open(session_id, "helper")
        assert restored.overrides.model == "test:second"
