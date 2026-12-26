"""Configured knowledge / resources reach the model (#51)."""

from typing import TYPE_CHECKING

from pydantic_ai.models.function import AgentInfo, FunctionModel
import pytest

from agentpool import Agent
from agentpool.messaging.message_history import MessageHistory
from agentpool_config.knowledge import Knowledge


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from pydantic_ai import ModelMessage


async def test_message_history_loads_its_resources(tmp_path: Path) -> None:
    path = tmp_path / "facts.txt"
    path.write_text("the code word is BANANA")
    async with MessageHistory(resources=[str(path)]) as history:
        assert any("BANANA" in str(p) for p in history.get_pending_parts())


async def test_agent_knowledge_is_in_the_model_context(tmp_path: Path) -> None:
    path = tmp_path / "facts.txt"
    path.write_text("the code word is BANANA")
    seen: list[str] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(str(messages))
        yield "ok"

    knowledge = Knowledge(paths=[str(path)])
    agent = Agent(name="a", model=FunctionModel(stream_function=model), knowledge=knowledge)
    async with agent:
        await agent.run("what is the code word?")
    assert "BANANA" in seen[0]


async def test_sessions_share_loaded_knowledge_but_not_pending_context(tmp_path: Path) -> None:
    from agentpool import AgentPool, AgentsManifest

    path = tmp_path / "facts.txt"
    path.write_text("BANANA")
    seen: list[str] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(str(messages))
        yield "ok"

    storage = {"title_generation_model": None, "providers": [{"type": "memory"}]}
    async with AgentPool(AgentsManifest.model_validate({"storage": storage})) as pool:
        agent = Agent(
            name="a",
            model=FunctionModel(stream_function=model),
            knowledge=Knowledge(paths=[str(path)]),
        )
        await pool.add_agent(agent)
        path.unlink()  # Every session uses what the agent read at startup.
        agent.conversation.add_context_message("PRIVATE")
        session = pool.sessions.create("a")
        await agent.run("first", session=session)
        await agent.run("again", session=session)
        await agent.run("fork", session=pool.sessions.fork(session.session_id))
        pool.sessions.remove(session.session_id)
        restored = await pool.sessions.open(session.session_id, "a")
        await agent.run("restored", session=restored)
        assert "first" in seen[-1]
        assert "again" in seen[-1]
        await agent.run("another", session=pool.sessions.create("a"))
        await agent.run("default")

    assert len(seen) == 6
    assert all(request.count("BANANA") == 1 for request in seen)
    assert all("PRIVATE" not in request for request in seen[:-1])
    assert "PRIVATE" in seen[-1]


async def test_knowledge_converts_files_and_keeps_literal_braces(tmp_path: Path) -> None:
    html = tmp_path / "page.html"
    html.write_text("<h1>Overview</h1>")
    style = tmp_path / "style.txt"
    style.write_text('Return {"answer": 1}')
    knowledge = Knowledge.model_validate({
        "paths": [str(html)],
        "convert_to_markdown": True,
        "prompts": [
            {"type": "file", "description": "example", "path": str(style)},
            {
                "type": "text",
                "description": "template",
                "arguments": [{"name": "name", "default": "Ada"}],
                "messages": [
                    {"role": "user", "content": 'Hi {name}, use {"ok": true}'},
                    {"role": "user", "content": 'Escaped: {{"owner": "{name}"}}'},
                ],
            },
        ],
    })
    seen: list[str] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(str(messages))
        yield "ok"

    async with Agent(
        name="a", model=FunctionModel(stream_function=model), knowledge=knowledge
    ) as agent:
        await agent.run("go")
    assert "Overview" in seen[0]
    assert "<h1>" not in seen[0]
    assert 'Return {"answer": 1}' in seen[0]
    assert 'Hi Ada, use {"ok": true}' in seen[0]
    assert 'Escaped: {"owner": "Ada"}' in seen[0]


@pytest.mark.parametrize(("limit", "edited"), [(None, False), (2, False), (None, True)])
async def test_recovered_session_knows_the_current_knowledge(
    tmp_path: Path, limit: int | None, edited: bool
) -> None:
    """Once, also if the limit cut off the request that had it, or if the file has changed."""
    from agentpool import AgentPool, AgentsManifest
    from agentpool_config.session import MemoryConfig, SessionQuery

    path = tmp_path / "facts.txt"
    path.write_text("BANANA")
    provider = {"type": "sql", "url": f"sqlite:///{(tmp_path / 'history.db').as_posix()}"}
    storage = {"title_generation_model": None, "providers": [provider]}
    seen: list[str] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(str(messages))
        yield "ok"

    async def run(session: MemoryConfig | None, *prompts: str) -> str:
        async with AgentPool(AgentsManifest.model_validate({"storage": storage})) as pool:
            agent = Agent(
                name="a",
                model=FunctionModel(stream_function=model),
                knowledge=Knowledge(paths=[str(path)]),
                session=session,
                agent_pool=pool,
            )
            async with agent:
                for prompt in prompts:
                    await agent.run(prompt)
                return agent.conversation.chat_messages[-1].session_id or ""

    session_id = await run(None, "first", "second", "third")
    if edited:
        path.write_text("CHERRY")
    query = SessionQuery(name=session_id, limit=limit)
    await run(MemoryConfig(session=query), "again")
    assert "third" in seen[-1]
    assert ("first" in seen[-1]) is (limit is None)
    assert seen[-1].count("CHERRY" if edited else "BANANA") == 1
