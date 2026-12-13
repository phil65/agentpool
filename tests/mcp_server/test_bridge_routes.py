"""The tool bridge routes each session's tool calls to the turn running on its route."""

from dataclasses import replace

from fastmcp import Client
from pydantic_ai.models.test import TestModel

from agentpool import Agent, AgentContext
from agentpool.mcp_server.tool_bridge import ToolManagerBridge
from agentpool.sessions import Session


async def _text(url: str, tool: str, token: str) -> str:
    async with Client(url, auth=token) as client:
        result = await client.call_tool(tool, {})
    return "".join(block.text for block in result.content if block.type == "text")


async def test_tool_calls_run_with_the_context_of_their_route() -> None:
    async def whoami(ctx: AgentContext) -> str:
        """Name the session whose turn this call belongs to."""
        return str(ctx.data)

    agent = Agent(name="bridged", model=TestModel(), tools=[whoami])
    async with agent, ToolManagerBridge(node=agent) as bridge:
        first, second = Session.create("bridged"), Session.create("bridged")
        a = replace(agent.get_context(data="A"), runtime=agent.runtime(first))
        b = replace(agent.get_context(data="B"), runtime=agent.runtime(second))
        async with (
            bridge.set_run_context(a, route=first.session_id),
            bridge.set_run_context(b, route=second.session_id),
        ):
            assert await _text(bridge.url_for(first.session_id), "whoami", bridge.token) == "A"
            assert await _text(bridge.url_for(second.session_id), "whoami", bridge.token) == "B"
            # The plain URL is the default session's: no turn runs on it
            assert await _text(bridge.url, "whoami", bridge.token) == "None"
        assert bridge.context(first.session_id) is None  # Cleared when the turn ends


async def test_injections_reach_the_tool_calls_of_their_own_session() -> None:
    async def work() -> str:
        """Do some work."""
        return "done"

    agent = Agent(name="bridged", model=TestModel(), tools=[work])
    async with agent, ToolManagerBridge(node=agent) as bridge:
        first, second = Session.create("bridged"), Session.create("bridged")
        agent.runtime(first).injections.inject("FOR FIRST")
        a = replace(agent.get_context(), runtime=agent.runtime(first))
        b = replace(agent.get_context(), runtime=agent.runtime(second))
        async with (
            bridge.set_run_context(a, route=first.session_id),
            bridge.set_run_context(b, route=second.session_id),
        ):
            assert "FOR FIRST" not in await _text(
                bridge.url_for(second.session_id), "work", bridge.token
            )
            assert "FOR FIRST" in await _text(
                bridge.url_for(first.session_id), "work", bridge.token
            )


async def test_tool_calls_run_in_the_session_environment_of_their_turn() -> None:
    from exxec import LocalExecutionEnvironment

    from agentpool.sessions.environment import SessionEnvironment, use_session_environment

    async def where(ctx: AgentContext) -> str:
        """Report the working directory."""
        return str(ctx.agent.env.cwd)

    agent = Agent(name="bridged", model=TestModel(), tools=[where])
    session_env = SessionEnvironment(env=LocalExecutionEnvironment(cwd="/srv/session"))
    async with agent, ToolManagerBridge(node=agent) as bridge:
        session = Session.create("bridged")
        with use_session_environment(session_env):  # As in the session's turn
            async with bridge.set_run_context(agent.get_context(), route=session.session_id):
                # The call runs in the bridge server's task, which the turn's context
                # doesn't reach: the route carries the environment there
                where_it_ran = await _text(
                    bridge.url_for(session.session_id), "where", bridge.token
                )
        assert where_it_ran == "/srv/session"


async def test_the_session_of_the_turn_acts_in_its_tool_calls() -> None:
    """Tools asking the agent for its session (``task``: the parent) get the turn's."""

    async def acting(ctx: AgentContext) -> str:
        """Name the session acting."""
        return ctx.agent.active_session.session_id

    agent = Agent(name="bridged", model=TestModel(), tools=[acting])
    async with agent, ToolManagerBridge(node=agent) as bridge:
        session = Session.create("bridged")
        context = replace(agent.get_context(), runtime=agent.runtime(session))
        async with bridge.set_run_context(context, route=session.session_id):
            url = bridge.url_for(session.session_id)
            assert await _text(url, "acting", bridge.token) == session.session_id
