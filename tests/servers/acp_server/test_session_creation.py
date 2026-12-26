"""Sessions of the ACP server are created beside each other."""

import asyncio
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest

from agentpool import Agent, AgentPool
from agentpool_server.acp_server.session import ACPSession
from agentpool_server.acp_server.session_manager import ACPSessionManager


if TYPE_CHECKING:
    from pathlib import Path


async def test_a_slow_mcp_server_holds_up_its_own_session_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, connecting = asyncio.Event(), asyncio.Event()

    async def connect(session: ACPSession) -> None:
        if session.session_id == "slow":
            connecting.set()
            await started.wait()

    monkeypatch.setattr(ACPSession, "initialize_mcp_servers", connect)
    async with asyncio.timeout(30), AgentPool() as pool, ACPSessionManager(pool) as manager:
        agent = Agent("a", model="test")
        await pool.add_agent(agent)

        def create(session_id: str) -> Any:
            client = MagicMock(closed=False, debug_commands=False)
            return manager.create_session(agent, str(tmp_path), client, session_id=session_id)

        slow = asyncio.create_task(create("slow"))
        await connecting.wait()
        await create("other")
        await manager.close_session("other")
        with pytest.raises(ValueError, match="already exists"):
            await create("slow")
        # Closing it (all of them, too) waits until it can be closed
        closing = asyncio.create_task(manager.close_all_sessions())
        await asyncio.sleep(0)
        started.set()
        assert await closing == 1
        await slow
        assert manager.active_sessions == []
