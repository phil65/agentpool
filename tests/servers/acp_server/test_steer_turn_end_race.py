"""A steer whose hand-over to the backend outlasts the running turn still gets its turn.

Backends with a native steer (Codex ``turn/steer``, Claude Code, outside ACP agents)
answer over the wire: the turn can end while the steer is on its way.
"""

import asyncio
from typing import TYPE_CHECKING, Any

from aclientp.schema import v2
from pydantic_ai.models.function import FunctionModel

from agentpool.agents.prompt_injection import SteerHandle
from tests.servers.acp_server.test_detached_sessions import (
    TIMEOUT,
    _Gated,
    _prompt,
    _server,
    _user_texts_of,
)


if TYPE_CHECKING:
    import pytest


async def _steer_after_turn_end(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, handle: SteerHandle
) -> tuple[list[str], list[v2.IdleStateSessionUpdate], list[list[str]]]:
    model = _Gated()
    async with _server(FunctionModel(stream_function=model)) as server:
        steering = asyncio.Event()
        steer_gate = asyncio.Event()

        async def slow_steer(message: str, **kwargs: Any) -> SteerHandle:
            steering.set()
            await steer_gate.wait()  # The backend answers once the turn has ended
            return handle

        monkeypatch.setattr(server.agent, "steer", slow_steer)
        async with server.connect() as (conn, client):
            sid = (await conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
            await conn.prompt(_prompt(sid, "one"))
            await asyncio.wait_for(model.first_part_sent.wait(), TIMEOUT)
            steer = asyncio.create_task(conn.prompt(_prompt(sid, "two", delivery="steer")))
            await asyncio.wait_for(steering.wait(), TIMEOUT)
            model.gate.set()  # Turn one ends while the steer is with the backend
            await client.wait_for(lambda c: bool(c.of(v2.IdleStateSessionUpdate)))
            steer_gate.set()
            await asyncio.wait_for(steer, TIMEOUT)
            await client.wait_for(lambda c: len(c.of(v2.IdleStateSessionUpdate)) == 2)
            return _user_texts_of(client), client.of(v2.IdleStateSessionUpdate), model.calls


async def test_steer_not_taken_after_the_turn_ended_starts_the_next_turn(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The backend refuses it (its turn is over): the steer starts the next turn."""
    handle = SteerHandle.resolved("not_inserted")
    users, idles, calls = await _steer_after_turn_end(tmp_path, monkeypatch, handle)
    assert users == ["one", "two"]
    assert [idle.stop_reason for idle in idles] == ["end_turn", "end_turn"]
    assert calls[-1] == ["two"]


async def test_steer_accepted_for_an_ended_turn_starts_the_next_turn(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The backend took it but its turn ended before inserting it: the next turn has it."""
    handle = SteerHandle(steer_id="late")  # Pending: never inserted by the ended turn
    users, idles, calls = await _steer_after_turn_end(tmp_path, monkeypatch, handle)
    assert users == ["one", "two"]
    assert [idle.stop_reason for idle in idles] == ["end_turn", "end_turn"]
    assert calls[-1] == ["two"]
