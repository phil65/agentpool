"""Commands act on the conversation of the session they are sent in (#162)."""

import sys
from types import ModuleType
from typing import TYPE_CHECKING, Any

from pydantic_ai.messages import TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
import pytest

from agentpool import Agent, AgentPool, AgentsManifest
from agentpool.agents.acp_agent import ACPAgent
from agentpool.agents.events import CommandOutputEvent
from agentpool.messaging import ChatMessage
from agentpool_commands.pool import CompactCommand


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from pydantic_ai.messages import ModelMessage

    from agentpool.sessions import Session


SESSION_ID = "client-session"


class Harness:
    """An agent with a conversation in its default session and one in a client's session."""

    def __init__(self, pool: AgentPool) -> None:
        self.pool = pool
        self.requests: list[str] = []
        """The texts of each model request."""

        async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            parts = [part for message in messages for part in message.parts]
            texts = [str(p.content) for p in parts if isinstance(p, UserPromptPart | TextPart)]
            self.requests.append(" ".join(texts))
            yield "answer"

        self.agent = Agent(name="main", model=FunctionModel(stream_function=model))

    async def start(self) -> Session:
        await self.pool.add_agent(self.agent)
        await self.agent.run("default talk")
        session = await self.pool.sessions.open(SESSION_ID, "main")
        await self.agent.run("client talk", session=session)
        return session

    async def command(self, command: str, session: Session | None) -> str:
        events = self.agent.run_stream_with_commands(command, session=session)
        return "".join([e.output async for e in events if isinstance(e, CommandOutputEvent)])

    async def restarted(self) -> Session:
        """The client's session as a new process restores it."""
        self.pool.sessions.remove(SESSION_ID)
        return await self.pool.sessions.open(SESSION_ID, "main")


@pytest.fixture
async def harness(tmp_path: Path) -> AsyncIterator[Harness]:
    provider = {"type": "sql", "url": f"sqlite:///{(tmp_path / 'history.db').as_posix()}"}
    storage = {"title_generation_model": None, "providers": [provider]}
    async with AgentPool(AgentsManifest.model_validate({"storage": storage})) as pool:
        yield Harness(pool)


@pytest.mark.parametrize("command", ["/clear", "/reset"])
async def test_clearing_the_clients_session(harness: Harness, command: str) -> None:
    session = await harness.start()
    await harness.command(command, session)
    assert not session.history.get_history()
    # The conversation doesn't come back after a restart
    assert not (await harness.restarted()).history.get_history()
    await harness.agent.run("next", session=session)
    assert "client talk" not in harness.requests[-1]
    # The other conversation is still there
    await harness.agent.run("next")
    assert "default talk" in harness.requests[-1]


async def test_clearing_the_default_session(harness: Harness) -> None:
    session = await harness.start()
    await harness.command("/clear", None)
    assert not harness.agent.conversation.get_history()
    assert session.history.get_history()
    assert len(await harness.pool.storage.get_session_messages(SESSION_ID)) == 1


async def test_compacting_the_clients_session(harness: Harness) -> None:
    session = await harness.start()
    for number in range(7):
        await harness.agent.run(f"question {number}", session=session)
    assert "Compaction complete" in await harness.command("/compact --preset=minimal", session)
    await harness.agent.run("next", session=session)
    assert "question 6" in harness.requests[-1]
    assert "question 1" not in harness.requests[-1]
    assert len(harness.agent.conversation.get_history()) == 2
    # The result is stored: a restart doesn't bring the whole conversation back
    await harness.agent.run("after the restart", session=await harness.restarted())
    assert "question 6" in harness.requests[-1]
    assert "question 1" not in harness.requests[-1]


async def test_read_adds_to_the_clients_session(harness: Harness, tmp_path: Path) -> None:
    session = await harness.start()
    note = tmp_path / "note.txt"
    note.write_text("NOTE")
    await harness.command(f"/read {note.as_posix()}", session)
    await harness.agent.run("next")
    assert "NOTE" not in harness.requests[-1]
    await harness.agent.run("next", session=session)
    assert "NOTE" in harness.requests[-1]


async def test_copy_clipboard_copies_the_clients_session(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    copied: list[str] = []
    clipboard = ModuleType("copykitten")
    monkeypatch.setattr(clipboard, "copy", copied.append, raising=False)
    monkeypatch.setitem(sys.modules, "copykitten", clipboard)
    session = await harness.start()
    await harness.command("/copy-clipboard --num-messages=9", session)
    assert "client talk" in copied[0]
    assert "default talk" not in copied[0]


async def test_a_new_default_session_leaves_the_others_alone(harness: Harness) -> None:
    """Starting over isn't clearing: nothing stored is deleted, no other session emptied."""
    session = await harness.start()
    old_id = harness.agent.session_id
    assert old_id is not None
    with harness.agent.use_session(session):
        await harness.agent.start_new_session()
    assert not harness.agent.conversation.get_history()
    assert session.history.get_history()
    assert len(await harness.pool.storage.get_session_messages(old_id)) == 1


async def test_compact_says_when_the_agent_cannot() -> None:
    """Compacting our copy of a conversation the backend keeps would change nothing."""
    agent: ACPAgent[Any] = ACPAgent(command="unused", name="external")
    messages = [ChatMessage(content="hi", role="user")]
    agent.conversation.set_history(messages)
    agent.command_store.register_command(CompactCommand(), replace=True)
    events = agent.run_stream_with_commands("/compact --preset=minimal")
    output = "".join([e.output async for e in events if isinstance(e, CommandOutputEvent)])
    assert "Error compacting history" in output
    assert agent.conversation.get_history() == messages
