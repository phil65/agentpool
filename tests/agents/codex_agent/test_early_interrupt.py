"""An interrupt before Codex started the turn still reaches it (``turn/interrupt``).

Codex names the turn only in ``turn/started``: until then ``_interrupt`` had no turn ID
and did nothing, and the turn ran to its end for nobody.
"""

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from codexed.models import TurnStartedEvent

from agentpool.agents import CodexAgent
from agentpool.agents.codex_agent.stream_adapter import CodexStreamedResponse


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def _turn_started(turn_id: str) -> TurnStartedEvent:
    params = SimpleNamespace(turn=SimpleNamespace(id=turn_id))
    return TurnStartedEvent.model_construct(method="turn/started", params=params)


def _events(*events: Any) -> AsyncIterator[Any]:
    async def gen() -> AsyncIterator[Any]:
        for event in events:
            yield event

    return gen()


async def test_interrupt_before_turn_started_is_sent_once_it_starts() -> None:
    interrupted: list[str] = []

    async def turn_interrupt(turn_id: str) -> None:
        interrupted.append(turn_id)

    adapter = CodexStreamedResponse(
        provider_name="codex", stream=_events(_turn_started("turn_7")), interrupt=turn_interrupt
    )
    await adapter.request_interrupt()  # turn/start sent, turn/started not seen yet
    assert interrupted == []
    _ = [event async for event in adapter._get_event_iterator()]
    assert interrupted == ["turn_7"]


async def test_interrupt_of_a_started_turn_is_sent_at_once() -> None:
    interrupted: list[str] = []

    async def turn_interrupt(turn_id: str) -> None:
        interrupted.append(turn_id)

    adapter = CodexStreamedResponse(
        provider_name="codex", stream=_events(), interrupt=turn_interrupt
    )
    adapter._current_turn_id = "turn_8"
    await adapter.request_interrupt()
    assert interrupted == ["turn_8"]


async def test_agent_interrupt_reaches_a_turn_not_started_yet() -> None:
    interrupted: list[str] = []

    class _FakeSession:
        async def turn_interrupt(self, turn_id: str) -> None:
            interrupted.append(turn_id)

    session = _FakeSession()
    adapter = CodexStreamedResponse(
        provider_name="codex",
        stream=_events(_turn_started("turn_9")),
        interrupt=session.turn_interrupt,
    )
    agent = CodexAgent(name="cx", enable_logging=False)
    agent._client = object()  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
    agent._sdk_session_id = "thread_1"
    agent._sessions["thread_1"] = session  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
    agent._adapters["thread_1"] = adapter
    await agent._interrupt()
    _ = [event async for event in adapter._get_event_iterator()]
    assert interrupted == ["turn_9"]
