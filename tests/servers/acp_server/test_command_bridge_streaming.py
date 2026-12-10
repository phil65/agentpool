"""Tests for streaming command functionality in sessions."""

import time
from unittest.mock import AsyncMock

from aclientp.schema import v2
import anyio
import pytest
from slashed import Command

from agentpool import Agent, AgentPool
from agentpool_server.acp_server.session import ACPSession


def _make_session() -> tuple[ACPSession, list[tuple[v2.SessionUpdate, float]]]:
    agent_pool = AgentPool()

    def simple_callback(message: str) -> str:
        return f"Response: {message}"

    agent = Agent.from_callback(name="test_agent", callback=simple_callback, agent_pool=agent_pool)
    agent_pool.register("test_agent", agent)

    captured: list[tuple[v2.SessionUpdate, float]] = []
    start_time = time.perf_counter()

    async def capture_update(session_id: str, update: v2.SessionUpdate) -> None:
        captured.append((update, time.perf_counter() - start_time))

    mock_acp_agent = AsyncMock()
    mock_acp_agent.debug_commands = False
    mock_acp_agent.send_update = AsyncMock(side_effect=capture_update)

    session = ACPSession(
        session_id="test_session",
        agent=agent,
        cwd="/tmp",
        acp_agent=mock_acp_agent,
        client_capabilities=v2.ClientCapabilities(),
    )
    return session, captured


async def test_session_command_immediate_execution() -> None:
    """Test that command execution sends updates immediately."""
    session, captured = _make_session()
    await session.execute_slash_command("/help")
    await session.flushed(session.acp_agent)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
    texts = [
        u.content.text
        for u, _ in captured
        if isinstance(u, v2.AgentMessageChunk) and isinstance(u.content, v2.TextContent)
    ]
    assert len(texts) > 0


async def test_immediate_send_with_slow_command() -> None:
    """Test immediate sending works with commands that produce output over time."""
    session, captured = _make_session()

    async def slow_command_func(ctx, args, kwargs):
        await ctx.print("Starting task...")
        await anyio.sleep(0.01)
        await ctx.print("Processing...")
        await anyio.sleep(0.01)
        await ctx.print("Completed!")

    slow_cmd = Command.from_raw(
        slow_command_func, name="slow", description="A slow command for testing"
    )
    session.command_store.register_command(slow_cmd)

    await session.execute_slash_command("/slow")
    await session.flushed(session.acp_agent)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]

    messages_with_time = [
        (u.content.text, t)
        for u, t in captured
        if isinstance(u, v2.AgentMessageChunk) and isinstance(u.content, v2.TextContent)
    ]
    assert len(messages_with_time) >= 3
    times = [t for _, t in messages_with_time]
    assert times[1] > times[0]
    assert times[2] > times[1]

    actual_messages = [m for m, _ in messages_with_time]
    for expected in ("Starting task...", "Processing...", "Completed!"):
        assert expected in actual_messages


async def test_immediate_send_error_handling(caplog: pytest.LogCaptureFixture) -> None:
    """Test that errors in commands are reported as v2 error notices immediately."""
    caplog.set_level("CRITICAL")
    session, captured = _make_session()

    async def failing_command(ctx, args, kwargs):
        await ctx.print("Starting...")
        msg = "Command failed!"
        raise ValueError(msg)

    fail_cmd = Command.from_raw(failing_command, name="fail", description="A failing command")
    session.command_store.register_command(fail_cmd)

    await session.execute_slash_command("/fail")
    await session.flushed(session.acp_agent)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]

    texts = [
        u.content.text
        for u, _ in captured
        if isinstance(u, v2.AgentMessageChunk) and isinstance(u.content, v2.TextContent)
    ]
    notices = [u for u, _ in captured if isinstance(u, v2.Notice)]
    assert any("Starting..." in t for t in texts)
    assert any(n.severity == "error" and "Command error:" in n.title for n in notices)


if __name__ == "__main__":
    pytest.main(["-v", __file__])
