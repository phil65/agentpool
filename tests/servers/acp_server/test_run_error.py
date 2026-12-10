"""A turn whose run reports an error (``RunErrorEvent``) ends with ``stopReason: "error"``.

Several backends report a failed turn as an event and end the stream normally (Claude
Code API errors, Codex, T3, OpenCode V2, AG-UI, a nested ACP agent). The server showed
the error as a notice but ended the turn with ``end_turn``, so a client (or an outer
agentpool) saw a successful turn. The idle reports it, once: no notice repeats it (through
a nested agentpool the client got it three times).
"""

from typing import TYPE_CHECKING, Any

from aclientp.schema import v2

from agentpool.agents.events import RunErrorEvent, RunStartedEvent, StreamCompleteEvent
from agentpool.messaging import ChatMessage

from .test_quota import _initialize, _serve


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import pytest


async def test_a_run_error_ends_the_turn_with_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    async with _serve() as (conn, client, agent):
        await _initialize(conn)
        session_id = (await conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id

        async def run_stream(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            yield RunStartedEvent(session_id=session_id, run_id="r")
            yield RunErrorEvent(message="Credit balance is too low", agent_name="a")
            message = ChatMessage(content="", role="assistant", finish_reason="error")
            yield StreamCompleteEvent(message=message)

        monkeypatch.setattr(agent, "run_stream", run_stream)
        prompt = v2.PromptRequest(session_id=session_id, prompt=[v2.TextContent(text="hi")])
        await conn.prompt(prompt)
        idle = await client.wait_idle()
        assert idle.stop_reason == "error"
        assert isinstance(idle.error, v2.Error)
        assert v2.to_wire(idle.error) == {"code": -32603, "message": "Credit balance is too low"}
        assert not client.of(v2.Notice)

        # The next turn starts without it
        monkeypatch.undo()
        await conn.prompt(prompt)
        assert (await client.wait_idle()).stop_reason == "end_turn"
