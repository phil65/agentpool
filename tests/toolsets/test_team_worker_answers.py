"""A parallel team as a worker: the calling model sees whose answer is whose."""

import asyncio
from typing import TYPE_CHECKING, Any

from pydantic_ai.models.function import AgentInfo, FunctionModel
import pytest

from agentpool import Agent, AgentPool, AgentsManifest, Team


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from pydantic_ai import ModelMessage


def _answers(text: str, *, after: asyncio.Event | None = None, then: asyncio.Event | None = None):
    """A model that answers ``text`` once ``after`` is set, and sets ``then``."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        if after is not None:
            await after.wait()
        if then is not None:
            then.set()
        if text == "error":
            raise RuntimeError("model error")
        yield text

    return FunctionModel(stream_function=stream)


def _manifest(**teams: dict[str, Any]) -> AgentsManifest:
    agent = {"type": "native", "model": "test"}
    workers = [{"type": "team", "name": name} for name in teams]
    boss = {**agent, "tools": [{"type": "workers", "workers": workers}]}
    members = dict.fromkeys(("w1", "w2", "w3"), agent)
    return AgentsManifest.model_validate({"agents": {"boss": boss, **members}, "teams": teams})


async def _ask(pool: AgentPool[Any], team: str) -> str:
    """The worker tool's result, without its first and last lines (name, time, costs)."""
    boss = pool.get_agent("boss")
    [tool] = [t for t in await boss.tools.get_tools() if t.name == f"ask_{team}"]
    result: str = await tool.get_callable()(boss.get_context(), "hi")
    header, content, footer = result.split("-" * 40)
    assert header.startswith(f"From: {team}\n")
    assert "Tokens:" in footer
    return content.strip("\n")


@pytest.mark.parametrize("members", [["w1", "w2", "w3"], ["w3", "w2", "w1"]])
async def test_a_section_per_member_in_the_teams_order(members: list[str]) -> None:
    first, second, third = (asyncio.Event() for _ in range(3))
    async with AgentPool(_manifest(par={"mode": "parallel", "members": members})) as pool:
        models = {
            "w1": _answers("line 1\nit's line 2", after=second, then=third),
            "w2": _answers("other answer", after=first, then=second),
            "w3": _answers("error", then=first),
        }
        for name, model in models.items():
            pool.get_agent(name)._model = model
        async with asyncio.timeout(20):
            answer = await _ask(pool, "par")
    sections = {
        "w1": "## w1\n\nline 1\nit's line 2",
        "w2": "## w2\n\nother answer",
        "w3": "## w3\n\nFailed: ",
    }
    parts = answer.split("## ")[1:]
    assert [part.split("\n")[0] for part in parts] == members
    for name, part in zip(members, parts, strict=True):
        assert f"## {part}".startswith(sections[name])
    assert "model error" in answer


async def test_a_sequential_team_and_nested_ones() -> None:
    teams: dict[str, dict[str, Any]] = {
        "chain": {"mode": "sequential", "members": ["w1", "w2"]},
        "inner": {"mode": "parallel", "members": ["w2", "w3"]},
        "outer": {"mode": "parallel", "members": ["w1", "inner"]},
    }
    async with AgentPool(_manifest(**teams)) as pool:
        for name in ("w1", "w2", "w3"):
            pool.get_agent(name)._model = _answers(f"answer {name}")
        assert await _ask(pool, "chain") == "answer w2"
        outer = await _ask(pool, "outer")
    assert outer == "## w1\n\nanswer w1\n\n## inner\n\nanswer w2\n\nanswer w3"


async def test_a_teams_responses_are_in_member_order() -> None:
    done = asyncio.Event()
    async with (
        Agent(name="slow", model=_answers("slow answer", after=done)) as slow,
        Agent(name="fast", model=_answers("fast answer", then=done)) as fast,
    ):
        async with asyncio.timeout(20):
            message = await Team([slow, fast]).run("hi")
            done.clear()
            response = await Team([slow, fast]).execute("hi")
    assert message.content == ["slow answer", "fast answer"]
    assert message.metadata["agent_names"] == ["slow", "fast"]
    assert [r.agent_name for r in response] == ["slow", "fast"]
