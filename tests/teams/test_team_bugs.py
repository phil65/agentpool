"""Results of nested teams, chain statistics and queued connections (#72.6-8)."""

from typing import Any

import pytest

from agentpool import Agent, AgentPool, Team, TeamRun
from agentpool.agents.events import StreamCompleteEvent, SubAgentEvent
from agentpool.talk import Talk


def _echo(name: str) -> Agent[None, str]:
    def answer(prompt: str) -> str:
        return f"{name}({prompt})"

    return Agent.from_callback(name=name, callback=answer)


async def _final_contents(team: Any, prompt: str) -> list[tuple[str, str]]:
    return [
        (event.source_name, event.event.message.content)
        async for event in team.run_stream(prompt)
        if isinstance(event, SubAgentEvent) and isinstance(event.event, StreamCompleteEvent)
    ]


@pytest.mark.parametrize("outer", ["parallel", "sequential"])
async def test_a_chain_hands_on_the_result_of_a_deeply_nested_team(outer: str) -> None:
    """#72.6: the node after a team holding a team gets that team's result."""
    async with AgentPool() as pool:
        a, b, c = _echo("a"), _echo("b"), _echo("c")
        for agent in (a, b, c):
            await pool.add_agent(agent)
        inner = TeamRun([a, b], name="inner")
        middle = Team([inner], name="middle") if outer == "parallel" else TeamRun([inner])
        chain = TeamRun([middle, c], name="chain")

        contents = await _final_contents(chain, "go")

    assert contents == [("a", "a(go)"), ("b", "b(a(go))"), ("c", "c(b(a(go)))")]


async def test_a_parallel_team_hands_on_all_results() -> None:
    async with AgentPool() as pool:
        a, b, c = _echo("a"), _echo("b"), _echo("c")
        for agent in (a, b, c):
            await pool.add_agent(agent)
        chain = TeamRun([Team([a, b], name="both"), c], name="chain")

        contents = await _final_contents(chain, "go")

    assert contents[-1][0] == "c"
    assert "a(go)" in contents[-1][1]
    assert "b(go)" in contents[-1][1]


async def test_the_last_talk_of_a_chain_records_the_last_answer() -> None:
    """#72.7: the final node's talk statistics hold its own message, not the first one's."""
    async with AgentPool() as pool:
        a, b = _echo("a"), _echo("b")
        await pool.add_agent(a)
        await pool.add_agent(b)
        chain = TeamRun([a, b])

        await chain.execute("hi")

        last = list(chain.talk)[-1]
        assert isinstance(last, Talk)
        recorded = (last.source.name, [(m.name, m.content) for m in last.stats.messages])
    assert recorded == ("b", [("b", "b(a(hi))")])


async def test_trigger_all_returns_the_answers_of_every_target() -> None:
    """#72.8: queued connections to several targets each keep their answers."""
    async with AgentPool() as pool:
        src, one, two = _echo("src"), _echo("dst1"), _echo("dst2")
        for agent in (src, one, two):
            await pool.add_agent(agent)
        src.connect_to([one, two], queued=True)
        await src.run("hello")

        results = await src.connections.trigger_all()

    answers = {name: [m.content for m in messages] for name, messages in results.items()}
    assert answers == {"dst1": ["dst1(src(hello))"], "dst2": ["dst2(src(hello))"]}
