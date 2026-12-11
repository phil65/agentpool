"""An interrupt that comes before the prompt reached the CLI still stops the turn.

The CLI ignores an interrupt while it runs no query (spawning the process, the
``RunStartedEvent`` hand-off): the prompt sent after it then ran a whole turn for nobody.
"""

import asyncio
import contextlib
from typing import Any
from unittest.mock import MagicMock

import pytest

from agentpool.agents.claude_code_agent import ClaudeCodeAgent
from agentpool.agents.claude_code_agent.cli_process import CliProcess
from agentpool.agents.claude_code_agent.idle_watch import IdleWatcher
from agentpool.agents.events import RunStartedEvent


pytestmark = pytest.mark.timeout(30)


async def test_interrupt_before_the_query_interrupts_it_once_sent() -> None:
    agent = ClaudeCodeAgent(name="cc", enable_logging=False)
    process = CliProcess("", idle_watch=IdleWatcher(agent))
    calls: list[str] = []
    answered = asyncio.Event()

    async def query(*args: Any, **kwargs: Any) -> None:
        calls.append("query")

    async def interrupt(**kwargs: Any) -> None:
        calls.append("interrupt")
        if "query" in calls:
            answered.set()

    async def receive() -> Any:
        await asyncio.Event().wait()  # The CLI's answer: never needed here
        yield None

    client = MagicMock()
    client.query = query
    client.interrupt = interrupt
    client.receive_messages = receive
    client.receive_response = receive
    client.session_state = "running"
    process.client = client
    process.idle_watch = MagicMock()

    async def stop() -> None:
        pass

    process.idle_watch.stop = stop
    agent._processes[""] = process
    agent._idle_watch.stop = stop  # type: ignore[method-assign]

    async def consume() -> None:
        async for event in agent.run_stream("hi"):
            if isinstance(event, RunStartedEvent):
                await agent.interrupt()  # Before the prompt went out: the CLI is idle

    task = asyncio.create_task(consume())
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(answered.wait(), 5)
    task.cancel()
    with contextlib.suppress(BaseException):
        await task
    assert calls[:3] == ["interrupt", "query", "interrupt"]
