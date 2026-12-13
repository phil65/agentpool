"""Tasks on external agents run in child sessions, like those on native agents (#89)."""

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

from aclientp.schema.v2 import CancelledPermissionOutcome, RequestPermissionResponse
from pydantic_ai.models.test import TestModel
import pytest

from agentpool import Agent, AgentContext, AgentPool
from agentpool.agents.acp_agent import ACPAgent
from agentpool.agents.agui_agent import AGUIAgent
from agentpool.agents.capabilities import AgentCapabilities
from agentpool.agents.opencode_v2_agent import OpenCodeV2Agent
from agentpool.tools.base import FunctionTool
from agentpool.tools.exceptions import ToolError
from agentpool_config.workers import AgentWorkerConfig
from agentpool_toolsets.builtin.subagent_tools import SubagentTools
from agentpool_toolsets.builtin.workers import WorkersTools
from tests.agents.opencode_v2_agent.test_concurrent_sessions import _connected


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable

    from agentpool.sessions import Session
    from tests.agents.opencode_v2_agent.test_concurrent_sessions import _Server


pytestmark = pytest.mark.timeout(30)


@asynccontextmanager
async def _delegating() -> AsyncGenerator[tuple[AgentPool[None], _Server, AgentContext[Any]]]:
    """A pool with the OpenCode agent ``oc``, and the context of a turn of ``boss``."""
    pool: AgentPool[None] = AgentPool()
    async with pool, _connected(agent_pool=pool) as (server, agent):
        pool.register("oc", agent)
        boss = Agent(name="boss", model=TestModel())
        await pool.add_agent(boss)
        yield pool, server, boss.get_context()


async def _finish(server: _Server, v2_id: str, text: str) -> None:
    server.start(v2_id)
    server.say(v2_id, text)
    server.end(v2_id)


def _children(pool: AgentPool[None], ctx: AgentContext[Any]) -> list[Session]:
    return pool.sessions.children_of(ctx.agent.active_session.session_id)


async def test_tasks_on_one_external_agent_run_at_once_in_their_own_sessions() -> None:
    tools = SubagentTools()
    async with _delegating() as (pool, server, ctx):
        first = asyncio.create_task(tools.task(ctx, "oc", "to A", "A"))
        await server.wait_for_prompts(1)
        second = asyncio.create_task(tools.task(ctx, "oc", "to B", "B"))
        await server.wait_for_prompts(2)  # Doesn't wait for the first one's turn
        assert [sid for sid, _ in server.prompts()] == ["ses_11", "ses_12"]
        await _finish(server, "ses_12", "I am B")
        assert (await second).startswith("I am B")
        assert not first.done()
        await _finish(server, "ses_11", "I am A")
        assert (await first).startswith("I am A")
        assert [c.sdk_session_id for c in _children(pool, ctx)] == ["ses_11", "ses_12"]


@pytest.mark.parametrize("restarted", [False, True])
async def test_a_task_on_an_external_agent_is_continued_by_its_session_id(restarted: bool) -> None:
    tools = SubagentTools()
    async with _delegating() as (pool, server, ctx):
        task = asyncio.create_task(tools.task(ctx, "oc", "start", "A"))
        await server.wait_for_prompts(1)
        await _finish(server, "ses_11", "started")
        result = await task
        [child] = _children(pool, ctx)
        assert f"Session ID: {child.session_id}" in result
        if restarted:  # Only storage knows it
            pool.sessions.remove(child.session_id)
        more = tools.task(ctx, "oc", "go on", "A", session_id=child.session_id)
        task = asyncio.create_task(more)
        await server.wait_for_prompts(2)
        assert server.prompts()[-1][0] == "ses_11"
        await _finish(server, "ses_11", "went on")
        assert (await task).startswith("went on")


async def test_only_tasks_of_the_conversation_are_continued() -> None:
    tools = SubagentTools()
    async with _delegating() as (pool, _server, ctx):
        foreign = pool.sessions.create("oc", parent_id="another")
        with pytest.raises(ToolError, match="No session"):
            await tools.task(ctx, "oc", "x", "Foreign", session_id=foreign.session_id)


async def test_a_fork_an_agent_would_not_see_is_refused() -> None:
    """It used to run on the agent's default session without a word."""
    tools = SubagentTools()
    async with _delegating() as (pool, server, ctx):
        with pytest.raises(ToolError, match="oc cannot start from a copy"):
            await tools.task(ctx, "oc", "x", "Fork", context="fork")
        assert server.prompts() == []
        assert _children(pool, ctx) == []


class _OneSessionAgent(AGUIAgent):
    """An agent whose backend has one session: turns of ours take turns on it."""

    CAPABILITIES = AgentCapabilities()


async def test_agents_and_teams_without_own_sessions_say_so() -> None:
    tools = SubagentTools()
    async with AgentPool() as pool:
        boss = Agent(name="boss", model=TestModel())
        await pool.add_agent(boss)
        await pool.add_agent(Agent(name="one", model=TestModel()))
        pool.register("agui", _OneSessionAgent(endpoint="http://localhost:1/run", name="agui"))
        pool.create_team(["one"], name="team")
        ctx = boss.get_context()
        for node in ("agui", "team"):
            with pytest.raises(ToolError, match=f"{node} cannot continue a session"):
                await tools.task(ctx, node, "x", "x", session_id="ses_1")
            with pytest.raises(ToolError, match=f"{node} cannot start from a copy"):
                await tools.task(ctx, node, "x", "x", context="fork")


async def _ask(name: str, **options: Any) -> Callable[[AgentContext[Any], str], Awaitable[Any]]:
    [tool] = await WorkersTools([AgentWorkerConfig(name=name, **options)]).get_tools()
    assert isinstance(tool, FunctionTool)
    return tool.fn


async def test_calls_of_an_external_worker_start_fresh_and_run_at_once() -> None:
    async with _delegating() as (pool, server, ctx):
        ask = await _ask("oc")
        first = asyncio.ensure_future(ask(ctx, "to A"))
        await server.wait_for_prompts(1)
        second = asyncio.ensure_future(ask(ctx, "to B"))
        await server.wait_for_prompts(2)
        # Both sessions are live while they run (the agent drops those of gone sessions)
        agent = pool.get_agent("oc")
        assert isinstance(agent, OpenCodeV2Agent)
        assert all(agent._live_state(sid) for sid in ("ses_11", "ses_12"))
        await _finish(server, "ses_12", "I am B")
        await _finish(server, "ses_11", "I am A")
        assert (await first, await second) == ("I am A", "I am B")
        assert _children(pool, ctx) == []  # Nothing continues a worker's session


async def test_an_external_worker_keeping_its_history_stays_in_its_session() -> None:
    async with _delegating() as (_pool, server, ctx):
        ask = await _ask("oc", reset_history_on_run=False)
        for count in (1, 2):
            call = asyncio.ensure_future(ask(ctx, "hi"))
            await server.wait_for_prompts(count)
            await _finish(server, "ses_11", "hello")
            await call
        assert [sid for sid, _ in server.prompts()] == ["ses_11", "ses_11"]


async def test_agents_taking_more_sessions_count_as_idle() -> None:
    tools = SubagentTools()
    async with _delegating() as (pool, server, ctx):
        agui = _OneSessionAgent(endpoint="http://localhost:1/run", name="agui")
        pool.register("agui", agui)
        task = asyncio.create_task(tools.task(ctx, "oc", "to A", "A"))
        await server.wait_for_prompts(1)
        assert "name: oc" in await tools.list_available_nodes(ctx, only_idle=True)
        assert "name: agui" in await tools.list_available_nodes(ctx, only_idle=True)
        async with agui._default_runtime._turn_lock:  # It runs its one session
            assert "name: agui" not in await tools.list_available_nodes(ctx, only_idle=True)
        await _finish(server, "ses_11", "done")
        await task


async def test_permissions_of_a_child_session_go_to_the_client_of_its_parent() -> None:
    """A nested ACP agent's requests are forwarded by session: the child's has no client."""
    async with AgentPool() as pool:
        agent = ACPAgent(command="true", name="nested", agent_pool=pool)
        mine, other = AsyncMock(), AsyncMock()
        answer = RequestPermissionResponse(outcome=CancelledPermissionOutcome())
        mine.return_value = other.return_value = answer
        root = pool.sessions.create("boss")
        agent.set_permission_callback(mine, session_id=root.session_id)
        agent.set_permission_callback(other, session_id="another")  # The latest one
        child = pool.sessions.register(root.child("nested"))
        grandchild = pool.sessions.register(child.child("nested"))
        for session in (root, child, grandchild):
            assert agent.permission_callback(session.session_id) is mine
        assert agent.permission_callback(pool.sessions.create("boss").session_id) is None
        assert agent.permission_callback(None) is other
