"""Claude Code compacts with the CLI's ``/compact`` and forks the CLI's session."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest

from agentpool.agents.backend_position import BackendPosition
from agentpool.agents.claude_code_agent import ClaudeCodeAgent
from agentpool.agents.claude_code_agent.cli_process import CliProcess
from agentpool.agents.claude_code_agent.idle_watch import IdleWatcher
from agentpool.agents.events import CompactionEvent
from agentpool.agents.exceptions import UnsupportedOperationError
from agentpool.messaging import ChatMessage
from agentpool.sessions import Session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def _agent(prompts: list[tuple[str, bool]], phase: str = "completed") -> ClaudeCodeAgent:
    agent = ClaudeCodeAgent(name="cc")
    agent._sdk_session_id = "cli-1"

    async def run_stream(prompt: str, **kwargs: Any) -> AsyncIterator[Any]:
        prompts.append((prompt, kwargs["store_history"]))
        yield CompactionEvent(session_id="s", phase=phase, error="too short")  # type: ignore[arg-type]

    agent.run_stream = run_stream  # type: ignore[method-assign]
    return agent


async def test_compact_runs_the_clis_compact_as_an_unstored_turn() -> None:
    prompts: list[tuple[str, bool]] = []
    agent = _agent(prompts)
    assert await agent.compact() == (0, 0)  # Our copy of the conversation stays
    assert prompts == [("/compact", False)]


async def test_a_failed_compaction_is_raised() -> None:
    agent = _agent([], phase="failed")
    with pytest.raises(RuntimeError, match="too short"):
        await agent.compact()


@dataclass
class _Forked:
    session_id: str


@pytest.fixture
def forks(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str | None]]:
    """The CLI sessions forked, and the message each was cut at (the forks: cli-fork-N)."""
    import clawd_code_sdk

    calls: list[tuple[str, str | None]] = []

    def fork_session(
        session_id: str, directory: str | None = None, up_to_message_id: str | None = None
    ) -> _Forked:
        if session_id == "deleted":
            raise FileNotFoundError("Session deleted not found")
        calls.append((session_id, up_to_message_id))
        return _Forked(session_id=f"cli-fork-{len(calls)}")

    monkeypatch.setattr(clawd_code_sdk, "fork_session", fork_session)
    return calls


def _answer(message_id: str, cli_session: str, uuid: str) -> ChatMessage[str]:
    metadata = BackendPosition(cli_session, uuid).metadata()
    return ChatMessage(content="a", role="assistant", message_id=message_id, metadata=metadata)


def _session(*messages: ChatMessage[str]) -> Session:
    session = Session.create("cc", messages=list(messages))
    session.set_sdk_session_id("cli-1")
    return session


async def test_fork_copies_the_cli_session_for_the_fork(forks: list[Any]) -> None:
    agent = ClaudeCodeAgent(name="cc")
    agent._sdk_session_id = "cli-1"
    forked = await agent.fork_session()
    assert forks == [("cli-1", None)]
    assert forked.sdk_session_id == "cli-fork-1"  # The fork's turns resume the copy
    assert agent._sdk_session_id == "cli-1"  # The source keeps its own


async def test_fork_at_a_message_cuts_the_cli_session_there(forks: list[Any]) -> None:
    agent = ClaudeCodeAgent(name="cc")
    source = _session(_answer("m1", "cli-1", "uuid-1"), _answer("m2", "cli-1", "uuid-2"))
    forked = await agent.fork_session(at_message_id="m1", session=source)
    assert forks == [("cli-1", "uuid-1")]
    assert len(forked.history.get_history()) == 1
    # A fork of the fork: its answer is found where it was given
    again = await agent.fork_session(
        at_message_id=forked.history.get_history()[0].message_id, session=forked
    )
    assert forks[1:] == [("cli-1", "uuid-1")]
    assert again.sdk_session_id == "cli-fork-2"


@pytest.mark.parametrize(
    "answer",
    [
        ChatMessage(content="a", role="assistant", message_id="m1"),
        _answer("m1", "deleted", "uuid-1"),
    ],
    ids=["no-position", "deleted-session"],
)
async def test_fork_at_a_message_the_cli_does_not_have_is_refused(
    forks: list[Any], answer: ChatMessage[str]
) -> None:
    agent = ClaudeCodeAgent(name="cc")
    source = _session(answer, _answer("m2", "cli-1", "uuid-2"))
    with pytest.raises(UnsupportedOperationError):
        await agent.fork_session(at_message_id="m1", session=source)
    with pytest.raises(UnsupportedOperationError):
        await agent.rewind_session("m1", session=source)
    assert len(source.history.get_history()) == 2  # As it was


async def test_rewind_goes_on_in_a_fork_on_a_new_process(forks: list[Any]) -> None:
    agent = ClaudeCodeAgent(name="cc")
    session = _session(_answer("m1", "cli-1", "uuid-1"), _answer("m2", "cli-1", "uuid-2"))
    process = CliProcess(session.session_id, idle_watch=IdleWatcher(agent))
    client = process.client = AsyncMock()
    agent._processes[process.key] = process
    await agent.rewind_session("m1", session=session)
    assert forks == [("cli-1", "uuid-1")]
    assert session.sdk_session_id == "cli-fork-1"
    assert [m.message_id for m in session.history.get_history()] == ["m1"]
    client.disconnect.assert_awaited_once()  # It would go on from the old session
    assert not agent._processes
    await agent.rewind_session(None, session=session)
    assert session.sdk_session_id is None  # The next turn starts a new one
    assert session.history.get_history() == []
