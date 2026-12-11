"""An interrupt that comes before the prompt reached the server still stops the turn.

OpenCode's interrupt only stops a running execution: one sent while the turn was starting
(the ``RunStartedEvent`` hand-off, where an ACP ``session/cancel`` lands) found nothing to
stop, and the prompt sent right after it ran a whole turn for nobody.
"""

import asyncio
import contextlib

import httpx2
import pytest

from agentpool.agents.events import RunStartedEvent
from agentpool.agents.opencode_v2_agent import OpenCodeV2Agent
from opencode_v2_sdk.client import OpenCodeV2Client
from tests.agents.opencode_v2_agent.test_opencode_v2_agent import _FakeV2Server


pytestmark = pytest.mark.timeout(30)


def _actions(server: _FakeV2Server) -> list[str]:
    return [
        path.rsplit("/", 1)[-1]
        for method, path, _ in server.calls
        if method == "POST" and path.endswith(("/prompt", "/interrupt"))
    ]


async def test_interrupt_before_the_prompt_interrupts_it_once_sent() -> None:
    server = _FakeV2Server()
    http = httpx2.AsyncClient(
        base_url="http://v2.test", transport=httpx2.MockTransport(server.handle)
    )
    client = OpenCodeV2Client("http://v2.test", http_client=http)
    agent = OpenCodeV2Agent(name="oc", client=client, enable_logging=False)

    async def consume() -> None:
        async for event in agent.run_stream("hi"):
            if isinstance(event, RunStartedEvent):
                await agent.interrupt()  # Before the prompt went out: nothing runs yet

    async with http, agent:
        task = asyncio.create_task(consume())
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(5):
                while _actions(server).count("interrupt") < 2:
                    await asyncio.sleep(0.01)
        task.cancel()
        with contextlib.suppress(BaseException):
            await task
    assert _actions(server)[:3] == ["interrupt", "prompt", "interrupt"]
