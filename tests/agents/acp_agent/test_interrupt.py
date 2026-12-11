"""Tests for interrupting an ACP v2 agent's prompt turn."""

import asyncio
import contextlib
from unittest.mock import AsyncMock, MagicMock

from aclientp.schema.v2 import CancelSessionNotification, IdleStateSessionUpdate
import pytest

from agentpool.agents.acp_agent import acp_agent as acp_agent_module
from agentpool.agents.acp_agent.acp_agent import ACPAgent
from agentpool.agents.events import RunStartedEvent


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


async def test_interrupt_before_the_prompt_keeps_it_from_the_remote_agent() -> None:
    """A cancel the remote agent got while idle does nothing: the turn must not start.

    The interrupt came while the turn was starting (the ``RunStartedEvent`` hand-off, where
    an ACP ``session/cancel`` lands): the cancel notification reached an idle remote agent,
    and the prompt sent right after it ran a whole turn for nobody.
    """
    calls: list[str] = []

    async def prompt(request: object) -> MagicMock:
        calls.append("prompt")
        return MagicMock(message_id="m1")

    async def cancel(notification: CancelSessionNotification) -> None:
        calls.append("cancel")

    agent = ACPAgent(command="true", enable_logging=False)
    agent._connection = AsyncMock(prompt=prompt, cancel=cancel)
    agent._open_state("remote")

    async def consume() -> None:
        async for event in agent.run_stream("hi"):
            if isinstance(event, RunStartedEvent):
                await agent.interrupt()  # Before the prompt went out: the remote is idle

    with contextlib.suppress(asyncio.CancelledError):
        await asyncio.wait_for(consume(), 5)
    assert calls == ["cancel"]
