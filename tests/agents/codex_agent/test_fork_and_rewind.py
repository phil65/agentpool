"""Forks and rewinds of Codex threads: cut at the turn of an answer."""

from dataclasses import dataclass, field
from typing import Any

import pytest

from agentpool.agents.backend_position import BackendPosition
from agentpool.agents.codex_agent import CodexAgent
from agentpool.agents.exceptions import UnsupportedOperationError
from agentpool.messaging import ChatMessage
from agentpool.sessions import Session


@dataclass
class _Thread:
    thread_id: str
    closed: bool = False

    async def unsubscribe(self) -> None:
        self.closed = True


@dataclass
class _Client:
    """Forks threads, recording what each was forked from."""

    forks: list[tuple[str, str | None]] = field(default_factory=list)

    async def thread_fork(
        self, thread_id: str, *, last_turn_id: str | None = None, **kwargs: Any
    ) -> _Thread:
        self.forks.append((thread_id, last_turn_id))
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
    agent._thread_modes["t1"] = "plan"
    await agent.rewind_session("m1", session=session)
    assert client.forks == [("t1", "turn-1")]
    assert session.sdk_session_id == "fork-1"
    assert [m.message_id for m in session.history.get_history()] == ["m1"]
    assert thread.closed
    assert agent._thread_routes == {"fork-1": session.session_id}
    assert agent._thread_modes == {"fork-1": "plan"}  # A fork keeps the thread's settings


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
