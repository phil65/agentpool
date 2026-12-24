"""A connection to the CLI that failed, or whose waiting turn was cancelled (issue #112)."""

import asyncio
from typing import Any

from clawd_code_sdk import ClaudeSDKClient, ClaudeSDKError
import pytest

from agentpool.agents.claude_code_agent import ClaudeCodeAgent


pytestmark = pytest.mark.timeout(30)


async def test_the_turn_after_a_failed_connect_connects_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connects = 0

    async def connect(_client: ClaudeSDKClient) -> None:
        nonlocal connects
        connects += 1
        raise ClaudeSDKError(f"failure {connects}")

    monkeypatch.setattr(ClaudeSDKClient, "connect", connect)
    async with ClaudeCodeAgent(name="cc", enable_logging=False) as agent:
        for turn in (1, 2, 3):
            with pytest.raises(ClaudeSDKError, match=f"failure {turn}"):
                await agent.run("hi")
        await agent.set_model("opus")  # Not the stored error: applies to the next process
    assert connects == 3


async def test_a_client_that_failed_after_connecting_is_disconnected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disconnected: list[ClaudeSDKClient] = []

    async def connect(_client: ClaudeSDKClient) -> None:
        pass

    async def get_server_info(_client: ClaudeSDKClient) -> Any:
        raise ClaudeSDKError("no server info")

    async def disconnect(client: ClaudeSDKClient) -> None:
        disconnected.append(client)

    monkeypatch.setattr(ClaudeSDKClient, "connect", connect)
    monkeypatch.setattr(ClaudeSDKClient, "get_server_info", get_server_info)
    monkeypatch.setattr(ClaudeSDKClient, "disconnect", disconnect)
    async with ClaudeCodeAgent(name="cc", enable_logging=False) as agent:
        client = agent._client
        with pytest.raises(ClaudeSDKError, match="no server info"):
            await agent.ensure_initialized()
        assert disconnected == [client]
        assert agent._client is None


async def test_cancelling_a_waiting_turn_keeps_the_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connects = 0
    release = asyncio.Event()

    async def do_connect(_agent: ClaudeCodeAgent[Any, Any]) -> None:
        nonlocal connects
        connects += 1
        await release.wait()

    monkeypatch.setattr(ClaudeCodeAgent, "_do_connect", do_connect)
    async with ClaudeCodeAgent(name="cc", enable_logging=False) as agent:
        client = agent._client
        waiting = asyncio.create_task(agent.ensure_initialized())
        await asyncio.sleep(0)  # Runs until it waits for the connection
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        release.set()
        await agent.ensure_initialized()
        assert agent._client is client
    assert connects == 1
