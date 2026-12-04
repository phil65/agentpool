"""A turn's interruption and failure stay its own (#72.1, #72.5)."""

import asyncio
from typing import TYPE_CHECKING, Any

from pydantic_ai.models.function import AgentInfo, FunctionModel
import pytest

from agentpool import Agent
from agentpool.turns import TurnCancelled, TurnCompleted, TurnFailed


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from pydantic_ai import ModelMessage

    from agentpool.messaging import ChatMessage


def _blocking(started: asyncio.Event) -> FunctionModel:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        started.set()
        await asyncio.Event().wait()
        yield "unreachable"

    return FunctionModel(stream_function=stream)


async def test_an_interrupted_turn_leaves_its_task_uncancelled() -> None:
    """#72.1: the cancellation ``interrupt()`` used doesn't cancel the task's next turn."""

    async def body() -> tuple[Any, int, Any]:
        started = asyncio.Event()
        async with Agent(name="a", model=_blocking(started)) as first:

            async def stop() -> None:
                await started.wait()
                await first.interrupt()

            stopper = asyncio.create_task(stop())
            interrupted = await first.run_turn("hi")
            await stopper
        task = asyncio.current_task()
        assert task is not None
        cancelling = task.cancelling()
        async with Agent(name="b", model="test") as second:
            following = await second.run_turn("hi")
        return interrupted, cancelling, following

    interrupted, cancelling, following = await asyncio.create_task(body())

    assert isinstance(interrupted.outcome, TurnCancelled)
    assert cancelling == 0
    assert isinstance(following.outcome, TurnCompleted)


async def test_a_queued_turn_cancelled_from_outside_raises() -> None:
    """#72.5: a run cancelled while queued doesn't return the interrupted turn before it."""
    started = asyncio.Event()
    finalizing = asyncio.Event()
    release = asyncio.Event()
    async with Agent(name="a", model=_blocking(started)) as agent:

        async def hold(message: ChatMessage[Any]) -> None:  # Keeps the turn lock
            finalizing.set()
            await release.wait()

        agent.message_sent.connect(hold)
        first = asyncio.create_task(agent.run_turn("first"))
        await started.wait()
        await agent.interrupt()
        await finalizing.wait()  # The interrupted turn ended, still storing its answer
        second = asyncio.create_task(agent.run_turn("second"))
        await asyncio.sleep(0.01)  # Waiting for the turn lock
        second.cancel()

        with pytest.raises(asyncio.CancelledError):
            await second
        release.set()
        assert isinstance((await first).outcome, TurnCancelled)


async def test_a_run_failing_before_its_turn_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """#72.5: a failure before the turn starts isn't answered with the last failed turn."""

    async def failing(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise ValueError("model failed")
        yield "unreachable"

    async with Agent(name="a", model=FunctionModel(stream_function=failing)) as agent:
        failed = await agent.run_turn("first")
        assert isinstance(failed.outcome, TurnFailed)
        runtime = agent.runtime(None)

        async def broken_setup(*args: Any, **kwargs: Any) -> str:
            raise RuntimeError("setup failure")

        monkeypatch.setattr(runtime, "_start_default_session", broken_setup)

        with pytest.raises(RuntimeError, match="setup failure"):
            await agent.run_turn("second")
