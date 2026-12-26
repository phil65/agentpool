"""Commands of one of several client sessions on an agent with one native session.

Agents without ``capabilities.concurrent_sessions`` (Antigravity) have one conversation for
all sessions. Its ID is that of the session that ran last.
"""

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar
from unittest.mock import AsyncMock

from aclientp.schema import v2
from pydantic_ai.models.function import AgentInfo, FunctionModel
import pytest

from agentpool import Agent, AgentPool
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from pydantic_ai.messages import ModelMessage

    from agentpool.agents.capabilities import AgentCapabilities
    from agentpool_server.acp_server.session import ACPSession


class OneSessionAgent(Agent[None, str]):
    """An agent that runs its sessions one at a time, on one conversation."""

    CAPABILITIES: ClassVar[AgentCapabilities] = replace(
        Agent.CAPABILITIES, concurrent_sessions=False
    )


@pytest.mark.parametrize("running", [False, True], ids=["idle", "during-a-turn"])
async def test_clear_leaves_the_stored_messages_of_other_sessions(
    tmp_path: Path, running: bool
) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        started.set()
        await release.wait()
        yield "answer"

    async with AgentPool() as pool:
        agent = OneSessionAgent("one", model=FunctionModel(stream_function=model))
        await pool.add_agent(agent)
        server = AgentPoolACPAgent(conn=AsyncMock(), default_agent=agent)
        info = v2.Implementation(name="test", version="1")
        await server.initialize(v2.InitializeRequest(protocol_version=2, info=info))

        async def new_session() -> ACPSession:
            response = await server.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))
            session = server.session_manager.get_session(response.session_id)
            assert session is not None
            return session

        async def stored(session: ACPSession) -> int:
            return len(await pool.storage.get_session_messages(session.session_id))

        first, second = await new_session(), await new_session()
        if not running:
            release.set()
            await second.run_turn(["hello"], AsyncMock())
            assert await stored(second)
        turn = asyncio.create_task(first.run_turn(["important"], AsyncMock()))
        if running:
            await started.wait()
        else:
            await turn
        clear = asyncio.create_task(second.run_turn(["/clear"], AsyncMock()))
        if running:
            await asyncio.sleep(0.05)
            assert not clear.done()  # The turn's conversation isn't cleared meanwhile
            release.set()
        await asyncio.gather(turn, clear)
        assert await stored(first)
        assert await stored(second) == 0


async def test_spawning_a_team_with_the_agent_itself_ends(tmp_path: Path) -> None:
    """The command holds the agent's turn, which its part in the team needs, too."""
    async with AgentPool() as pool:
        agent, other = OneSessionAgent("one", model="test"), Agent("other", model="test")
        for member in (agent, other):
            await pool.add_agent(member)
        pool.create_team([agent, other], name="team")
        server = AgentPoolACPAgent(conn=AsyncMock(), default_agent=agent)
        info = v2.Implementation(name="test", version="1")
        await server.initialize(v2.InitializeRequest(protocol_version=2, info=info))
        response = await server.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))
        session = server.session_manager.get_session(response.session_id)
        assert session is not None
        async with asyncio.timeout(20):
            await session.run_turn(["/spawn team hi"], AsyncMock())
        assert agent.conversation.get_history()
        assert not agent._session_turn_lock.locked()
        # A task from then doesn't keep the turn: it waits like any other
        async with agent.session_turn():
            pass
