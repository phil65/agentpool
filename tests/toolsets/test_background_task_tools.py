"""A model can list, read and stop the tasks it started in the background (#86)."""

import asyncio
from dataclasses import replace
import re
from typing import TYPE_CHECKING, Any

from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
import pytest

from agentpool import Agent, AgentContext, AgentPool
from agentpool.agents.runtime import active_runtime
from agentpool.tools.exceptions import ToolError
from agentpool_toolsets.builtin.subagent_tools import SubagentTools, _BackgroundTask


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from pydantic_ai import ModelMessage

    from agentpool.sessions import Session


def _worker(release: asyncio.Event, *, fails: bool = False) -> Agent[Any, str]:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield "partial"
        yield " output"
        await release.wait()
        if fails:
            raise ValueError("broken")
        yield " and the rest"

    return Agent(name="worker", model=FunctionModel(stream_function=stream))


def _context(agent: Agent[Any, str], session: Session) -> AgentContext[Any]:
    return replace(agent.get_context(), runtime=agent.runtime(session))


async def _start(tools: SubagentTools, ctx: AgentContext[Any]) -> str:
    told = await tools.task(ctx, "worker", "work", "Long job", async_mode=True)
    assert "read_task_output tool" in told  # Points at the tool the model has
    match = re.search(r"Task ID: (\S+)", told)
    assert match is not None
    return match[1]


async def _until(condition: Any) -> None:
    async with asyncio.timeout(5):
        while not await condition():
            await asyncio.sleep(0.01)


async def _pool(worker: Agent[Any, str], tools: SubagentTools) -> AgentPool[None]:
    pool: AgentPool[None] = AgentPool()
    pool.register("worker", worker)
    boss = Agent(name="boss", model=TestModel())
    boss.tools.add_provider(tools)
    pool.register("boss", boss)
    return pool


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize(
    ("team", "expected"), [("parallel", "first\n\nsecond"), ("chain", "second")]
)
async def test_team_task_results(team: str, expected: str, *, background: bool) -> None:
    tools = SubagentTools()
    first = Agent(name="worker", model=TestModel(custom_output_text="first"))
    second = Agent(name="other", model=TestModel(custom_output_text="second"))
    async with await _pool(first, tools) as pool:
        await pool.add_agent(second)
        pool.create_team([first, second], name="parallel")
        pool.create_team_run([first, second], name="chain")
        boss = pool.get_agent("boss")
        assert isinstance(boss, Agent)
        ctx = _context(boss, pool.sessions.create("boss"))
        result = await tools.task(ctx, team, "work", "Team job", async_mode=background)
        if background:
            match = re.search(r"Task ID: (\S+)", result)
            assert match is not None
            task_id = match[1]
            await asyncio.wait_for(tools._started[task_id].task, timeout=5)
            output = await tools.read_task_output(ctx, task_id)
            assert output == f"Status: completed\n\n{expected}"
        else:
            assert result == expected


async def test_background_task_names_its_own_output_tool() -> None:
    from agentpool_config.toolsets import SubagentToolsetConfig

    worker = Agent(name="worker", model=TestModel(custom_output_text="done"))
    async with await _pool(worker, SubagentTools()) as pool:
        boss = pool.get_agent("boss")
        assert isinstance(boss, Agent)
        boss.tools.add_provider(SubagentToolsetConfig(namespace="team").get_provider())
        ctx = _context(boss, pool.sessions.create("boss"))
        task = await boss.tools.get_tool("team_task")
        told = await task.run(
            ctx=ctx, agent_or_team="worker", prompt="work", description="Job", async_mode=True
        )
        assert "team_read_task_output tool" in told


async def test_list_and_read_while_it_runs_and_after() -> None:
    release, tools = asyncio.Event(), SubagentTools()
    async with await _pool(_worker(release), tools) as pool:
        boss = pool.get_agent("boss")
        assert isinstance(boss, Agent)
        ctx = _context(boss, pool.sessions.create("boss"))
        assert await tools.list_background_tasks(ctx) == "No background tasks"
        first, second = await _start(tools, ctx), await _start(tools, ctx)
        assert first != second  # Same description, same second

        async def started() -> bool:
            return "partial" in await tools.read_task_output(ctx, first)

        await _until(started)
        assert (await tools.read_task_output(ctx, first)).startswith("Status: running")
        assert f"{first} (running): Long job" in await tools.list_background_tasks(ctx)
        release.set()

        async def done() -> bool:
            return "running" not in await tools.list_background_tasks(ctx)

        await _until(done)
        output = await tools.read_task_output(ctx, first)
        assert output == "Status: completed\n\npartial output and the rest"


async def test_stop_and_failure() -> None:
    release, tools = asyncio.Event(), SubagentTools()
    async with await _pool(_worker(release, fails=True), tools) as pool:
        boss = pool.get_agent("boss")
        assert isinstance(boss, Agent)
        ctx = _context(boss, pool.sessions.create("boss"))
        stopped, failing = await _start(tools, ctx), await _start(tools, ctx)
        assert await tools.stop_background_task(ctx, stopped) == f"Task {stopped}: cancelled"
        assert "not running any more" in await tools.stop_background_task(ctx, stopped)
        release.set()

        async def failed() -> bool:
            return f"{failing} (failed)" in await tools.list_background_tasks(ctx)

        await _until(failed)


async def test_tasks_belong_to_the_conversation_that_started_them() -> None:
    release, tools = asyncio.Event(), SubagentTools()
    async with await _pool(_worker(release), tools) as pool:
        boss = pool.get_agent("boss")
        assert isinstance(boss, Agent)
        ctx = _context(boss, pool.sessions.create("boss"))
        other = _context(boss, pool.sessions.create("boss"))
        task_id = await _start(tools, ctx)
        assert await tools.list_background_tasks(other) == "No background tasks"
        for call in (tools.read_task_output, tools.stop_background_task):
            with pytest.raises(ToolError, match="No background task"):
                await call(other, task_id)
        await tools.stop_background_task(ctx, task_id)


async def test_a_task_whose_end_could_not_be_reported_has_failed() -> None:
    """Its exception isn't raised at whoever lists the tasks."""

    async def broken() -> bool:
        raise RuntimeError("listener failed")

    task = asyncio.create_task(broken())
    await asyncio.wait([task])
    assert _BackgroundTask("s", "d", "/o", task).status == "failed"


async def test_a_background_task_is_not_part_of_the_turn_that_starts_it() -> None:
    """Else a run of the turn's own agent in it wouldn't wait for the turn."""
    release, tools = asyncio.Event(), SubagentTools()
    async with await _pool(_worker(release), tools) as pool:
        boss = pool.get_agent("boss")
        assert isinstance(boss, Agent)
        session = pool.sessions.create("boss")
        ctx = _context(boss, session)
        with boss.use_session(session):
            task_id = await _start(tools, ctx)
            assert active_runtime(boss) is not None
        task = tools._started[task_id].task
        assert task.get_context().run(active_runtime, boss) is None
        await tools.stop_background_task(ctx, task_id)


async def test_stopping_a_task_ends_the_subagents_run() -> None:
    release, tools = asyncio.Event(), SubagentTools()
    worker = _worker(release)
    async with await _pool(worker, tools) as pool:
        boss = pool.get_agent("boss")
        assert isinstance(boss, Agent)
        ctx = _context(boss, pool.sessions.create("boss"))
        task_id = await _start(tools, ctx)

        async def started() -> bool:
            return "partial" in await tools.read_task_output(ctx, task_id)

        await _until(started)
        assert worker._runtimes
        await tools.stop_background_task(ctx, task_id)
        assert not any(runtime.active_runs for runtime in worker._runtimes.values())
