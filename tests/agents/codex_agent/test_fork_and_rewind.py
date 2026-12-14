"""Forks and rewinds of Codex threads: cut at the turn of an answer."""

import asyncio
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from codexed.exceptions import CodexRequestError
import pytest

from agentpool.agents.backend_position import BackendPosition
from agentpool.agents.codex_agent import CodexAgent
from agentpool.agents.events import NoticeEvent
from agentpool.agents.exceptions import UnsupportedOperationError
from agentpool.messaging import ChatMessage
from agentpool.sessions import Session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


@dataclass
class _Thread:
    thread_id: str
    closed: bool = False
    gone: bool = False
    response: Any = field(
        default_factory=lambda: SimpleNamespace(
            model="m", reasoning_effort=None, collaboration_mode=None
        )
    )

    async def unsubscribe(self) -> None:
        self.closed = True
        if self.gone:
            raise CodexRequestError(-32600, "thread not loaded")


@dataclass
class _Client:
    """Forks threads, recording what each was forked from."""

    forks: list[tuple[str, str | None]] = field(default_factory=list)
    release: asyncio.Event | None = None
    """Set when a fork may be answered."""

    async def thread_fork(
        self, thread_id: str, *, last_turn_id: str | None = None, **kwargs: Any
    ) -> _Thread:
        self.forks.append((thread_id, last_turn_id))
        if self.release is not None:
            await self.release.wait()
        return _Thread(f"fork-{len(self.forks)}")


def _answer(message_id: str, turn_id: str) -> ChatMessage[str]:
    metadata = BackendPosition("t1", turn_id).metadata()
    return ChatMessage(content="a", role="assistant", message_id=message_id, metadata=metadata)


def _agent() -> tuple[CodexAgent, _Client, Session, _Thread]:
    agent = CodexAgent(name="cx", enable_logging=False)
    client = _Client()
    agent._client = client  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
    session = Session.create("cx", messages=[_answer("m1", "turn-1"), _answer("m2", "turn-2")])
    thread = _Thread("t1")
    with agent.use_session(session):
        agent._open_thread(thread, {})  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
    return agent, client, session, thread


async def test_a_fork_at_a_message_ends_with_its_turn() -> None:
    agent, client, session, thread = _agent()
    forked = await agent.fork_session(at_message_id="m1", session=session)
    assert client.forks == [("t1", "turn-1")]
    assert forked.sdk_session_id == "fork-1"
    assert agent._thread_routes["fork-1"] == forked.session_id
    assert (session.sdk_session_id, thread.closed) == ("t1", False)


async def test_a_rewind_goes_on_in_a_fork_of_the_thread() -> None:
    agent, client, session, thread = _agent()
    await agent.rewind_session("m1", session=session)
    assert client.forks == [("t1", "turn-1")]
    assert session.sdk_session_id == "fork-1"
    assert [m.message_id for m in session.history.get_history()] == ["m1"]
    assert thread.closed
    assert agent._thread_routes == {"fork-1": session.session_id}
    assert not agent._runtimes  # None left for a session without a turn


async def test_a_rewind_to_the_start_leaves_the_thread() -> None:
    agent, client, session, thread = _agent()
    await agent.rewind_session(None, session=session)
    assert not client.forks
    assert session.sdk_session_id is None  # The next turn starts a thread
    assert thread.closed


async def test_nothing_changes_at_a_message_without_a_turn() -> None:
    agent, client, session, _ = _agent()
    old = ChatMessage(content="a", role="assistant", message_id="m0")
    session.history.set_history([old, *session.history.get_history()])
    with pytest.raises(UnsupportedOperationError):
        await agent.rewind_session("m0", session=session)
    with pytest.raises(ValueError, match="not found"):
        await agent.rewind_session("unknown", session=session)
    assert not client.forks
    assert len(session.history.get_history()) == 3


async def test_a_thread_codex_closed_already_does_not_stop_the_rewind() -> None:
    agent, _, session, thread = _agent()
    thread.gone = True
    await agent.rewind_session("m1", session=session)
    assert session.sdk_session_id == "fork-1"
    assert len(session.history.get_history()) == 1


async def test_the_next_turn_tells_a_forked_thread_its_mode() -> None:
    """The thread may have planned at that turn, whatever it did later."""
    agent, _, session, _ = _agent()
    await agent.rewind_session("m1", session=session)
    with agent.use_session(session):
        mode = agent._turn_mode(agent._sessions["fork-1"])
    assert mode is not None
    assert mode.mode == "default"


async def test_a_turn_started_during_a_rewind_waits_for_it(monkeypatch: pytest.MonkeyPatch) -> None:
    agent, client, session, _ = _agent()
    client.release = asyncio.Event()
    rewind = asyncio.create_task(agent.rewind_session("m1", session=session))
    await asyncio.sleep(0)
    seen: list[str | None] = []

    async def stream_events(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        seen.append(agent._sdk_session_id)
        raise RuntimeError("far enough")
        yield

    monkeypatch.setattr(agent, "_stream_events", stream_events)
    turn = asyncio.create_task(agent.run("next", session=session))
    await asyncio.sleep(0.01)
    assert not seen
    client.release.set()
    await rewind
    with pytest.raises(RuntimeError, match="far enough"):
        await turn
    assert seen == ["fork-1"]


async def test_events_of_a_closed_thread_reach_no_other_session() -> None:
    agent, _, session, _ = _agent()
    other = Session.create("cx")
    await agent.rewind_session("m1", session=session)
    agent.runtime(other).active_runs = 1
    await agent._deliver(NoticeEvent(title="late"), "t1")
    assert agent.runtime(other).events.empty()
    await agent._deliver(NoticeEvent(title="for all"), None)
    assert not agent.runtime(other).events.empty()
