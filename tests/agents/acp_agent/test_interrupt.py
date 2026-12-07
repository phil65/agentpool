"""Tests for interrupting an ACP v2 agent's prompt turn."""

import asyncio
from unittest.mock import AsyncMock

from aclientp.schema.v2 import CancelSessionNotification, IdleStateSessionUpdate
import pytest

from agentpool.agents.acp_agent import acp_agent as acp_agent_module
from agentpool.agents.acp_agent.acp_agent import ACPAgent


def _agent_with_turn(
    turn_done: asyncio.Future[IdleStateSessionUpdate], cancel: AsyncMock
) -> ACPAgent:
    agent = ACPAgent(command="true")
    agent._connection = AsyncMock(cancel=cancel)
    agent._open_state("remote").turn_done = turn_done
    return agent


async def test_interrupt_waits_for_graceful_cancel() -> None:
    turn_done: asyncio.Future[IdleStateSessionUpdate] = asyncio.get_running_loop().create_future()

    def on_cancel(params: CancelSessionNotification) -> None:
        assert params.session_id == "remote"
        turn_done.set_result(IdleStateSessionUpdate(stop_reason="cancelled"))

    agent = _agent_with_turn(turn_done, AsyncMock(side_effect=on_cancel))
    await agent._interrupt()
    assert turn_done.done()
    assert not turn_done.cancelled()
    assert turn_done.result().stop_reason == "cancelled"


async def test_interrupt_forces_cancel_after_grace_period(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(acp_agent_module, "CANCEL_GRACE_PERIOD", 0.01)
    turn_done: asyncio.Future[IdleStateSessionUpdate] = asyncio.get_running_loop().create_future()
    agent = _agent_with_turn(turn_done, AsyncMock())
    await agent._interrupt()
    assert turn_done.cancelled()
    with pytest.raises(asyncio.CancelledError):
        await turn_done
