"""``session/cancel`` reaches the turn it was meant for, wherever that turn is."""

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from aclientp.schema import v2
from pydantic_ai.models.function import AgentInfo, FunctionModel

from tests.servers.acp_server.test_detached_sessions import TIMEOUT, _prompt, _server


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator

    from pydantic_ai import ModelMessage
    import pytest


async def test_cancel_before_the_agent_starts_never_runs_it(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancel while the turn still prepares (rules, skills) stops it: no model call."""
    calls: list[int] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        calls.append(1)
        yield "tokens burnt for nobody"

    rules_gate = asyncio.Event()
    async with _server(FunctionModel(stream_function=stream)) as server:

        async def slow_rules(project_dir: str | None = None) -> str | None:
            await rules_gate.wait()  # The first turn waits for the rules
            return None

        monkeypatch.setattr(server.agent, "read_rules", slow_rules)
        async with server.connect() as (conn, client):
            sid = (await conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
            await conn.prompt(_prompt(sid, "hello"))
            await conn.cancel(v2.CancelSessionNotification(session_id=sid))
            session = server.session(sid)
            async with asyncio.timeout(TIMEOUT):
                while not session.is_cancelled():
                    await asyncio.sleep(0.01)
            rules_gate.set()
            await client.wait_for(lambda c: bool(c.of(v2.IdleStateSessionUpdate)))

    assert not calls
    [idle] = client.of(v2.IdleStateSessionUpdate)
    assert idle.stop_reason == "cancelled"


async def test_cancel_while_the_agent_run_starts_interrupts_it(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancel before the run could be interrupted (it resets on start) still stops it."""
    model_gate = asyncio.Event()  # Never set: only an interrupt ends the turn
    started = asyncio.Event()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield "first part. "
        await model_gate.wait()
        yield "never sent"

    async with _server(FunctionModel(stream_function=stream)) as server:
        start_gate = asyncio.Event()

        @asynccontextmanager
        async def slow_turn() -> AsyncGenerator[None]:
            started.set()
            await start_gate.wait()  # The run has not started: nothing to interrupt
            yield

        monkeypatch.setattr(server.agent, "session_turn", slow_turn)
        async with server.connect() as (conn, client):
            sid = (await conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
            await conn.prompt(_prompt(sid, "hello"))
            await asyncio.wait_for(started.wait(), TIMEOUT)
            await conn.cancel(v2.CancelSessionNotification(session_id=sid))
            session = server.session(sid)
            async with asyncio.timeout(TIMEOUT):
                while not session.is_cancelled():
                    await asyncio.sleep(0.01)
            start_gate.set()
            await client.wait_for(lambda c: bool(c.of(v2.IdleStateSessionUpdate)))

    [idle] = client.of(v2.IdleStateSessionUpdate)
    assert idle.stop_reason == "cancelled"
    assert "never sent" not in client.text()


async def test_cancel_while_idle_leaves_the_next_turn_alone(tmp_path: Any) -> None:
    """A cancel with no turn to stop doesn't cancel the next prompt's turn."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield "answer"

    async with (
        _server(FunctionModel(stream_function=stream)) as server,
        server.connect() as (conn, client),
    ):
        sid = (await conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
        await conn.cancel(v2.CancelSessionNotification(session_id=sid))
        await conn.prompt(_prompt(sid, "hello"))
        await client.wait_for(lambda c: bool(c.of(v2.IdleStateSessionUpdate)))

    [idle] = client.of(v2.IdleStateSessionUpdate)
    assert idle.stop_reason == "end_turn"
    assert client.text() == "answer"
