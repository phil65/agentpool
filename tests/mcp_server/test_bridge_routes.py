"""The tool bridge routes each session's tool calls to the turn running on its route."""

import asyncio
from contextlib import AsyncExitStack
from dataclasses import replace
from typing import Any

from fastmcp import Client
from pydantic_ai.models.test import TestModel
import pytest

from agentpool import Agent, AgentContext
from agentpool.mcp_server.tool_bridge import BridgeRoute, ToolManagerBridge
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


async def test_route_exposes_session_environment_providers_only_on_its_route() -> None:
    """Session-scoped providers appear on their own route's tools/list and tools/call only."""
    from exxec import LocalExecutionEnvironment
    from fastmcp.exceptions import ToolError

    from agentpool.resource_providers import StaticResourceProvider
    from agentpool.sessions.environment import SessionEnvironment, use_session_environment
    from agentpool.tools.base import FunctionTool

    async def global_tool() -> str:
        """Agent-level tool."""
        return "global"

    async def tool_a() -> str:
        """Session A tool."""
        return "from-a"

    async def hidden_a() -> str:
        """Disabled session A tool."""
        return "hidden"

    async def tool_b() -> str:
        """Session B tool."""
        return "from-b"

    disabled_tool = FunctionTool.from_callable(hidden_a, enabled=False)
    provider_a = StaticResourceProvider(
        name="session-a", tools=[FunctionTool.from_callable(tool_a), disabled_tool]
    )
    provider_b = StaticResourceProvider(
        name="session-b", tools=[FunctionTool.from_callable(tool_b)]
    )
    env_a = SessionEnvironment(env=LocalExecutionEnvironment(), providers=(provider_a,))
    env_b = SessionEnvironment(env=LocalExecutionEnvironment(), providers=(provider_b,))

    agent = Agent(name="bridged", model=TestModel(), tools=[global_tool])
    async with agent, ToolManagerBridge(node=agent) as bridge:
        first, second = Session.create("bridged"), Session.create("bridged")
        with use_session_environment(env_a):
            ctx_a = bridge.set_run_context(agent.get_context(), route=first.session_id)
            await ctx_a.__aenter__()
        with use_session_environment(env_b):
            ctx_b = bridge.set_run_context(agent.get_context(), route=second.session_id)
            await ctx_b.__aenter__()
        try:
            async with Client(bridge.url_for(first.session_id), auth=bridge.token) as client_a:
                names_a = {t.name for t in await client_a.list_tools()}
                assert names_a == {"global_tool", "tool_a"}
                result_a = await client_a.call_tool("tool_a", {})
                assert result_a.content[0].text == "from-a"  # type: ignore[union-attr]
                with pytest.raises(ToolError):
                    await client_a.call_tool("tool_b", {})

            async with Client(bridge.url_for(second.session_id), auth=bridge.token) as client_b:
                names_b = {t.name for t in await client_b.list_tools()}
                assert names_b == {"global_tool", "tool_b"}
                result_b = await client_b.call_tool("tool_b", {})
                assert result_b.content[0].text == "from-b"  # type: ignore[union-attr]

            async with Client(bridge.url, auth=bridge.token) as default_client:
                default_names = {t.name for t in await default_client.list_tools()}
                assert default_names == {"global_tool"}
        finally:
            await ctx_b.__aexit__(None, None, None)
            await ctx_a.__aexit__(None, None, None)


async def test_route_environment_updates_tools_between_turns() -> None:
    """Updating a route's SessionEnvironment exposes the new tools and flags the change."""
    from exxec import LocalExecutionEnvironment

    from agentpool.resource_providers import StaticResourceProvider
    from agentpool.sessions.environment import SessionEnvironment
    from agentpool.tools.base import FunctionTool

    async def first_tool() -> str:
        """First tool."""
        return "1"

    async def second_tool() -> str:
        """Second tool."""
        return "2"

    env_1 = SessionEnvironment(
        env=LocalExecutionEnvironment(),
        providers=(
            StaticResourceProvider(name="p1", tools=[FunctionTool.from_callable(first_tool)]),
        ),
    )
    env_2 = SessionEnvironment(
        env=LocalExecutionEnvironment(),
        providers=(
            StaticResourceProvider(name="p2", tools=[FunctionTool.from_callable(second_tool)]),
        ),
    )

    agent = Agent(name="bridged", model=TestModel())
    async with agent, ToolManagerBridge(node=agent) as bridge:
        sid = Session.create("bridged").session_id
        changed_initial = await bridge.set_route_environment(sid, env_1)
        assert not changed_initial
        async with Client(bridge.url_for(sid), auth=bridge.token) as client:
            assert {t.name for t in await client.list_tools()} == {"first_tool"}
            changed_same = await bridge.set_route_environment(sid, env_1)
            assert not changed_same
            changed_new = await bridge.set_route_environment(sid, env_2)
            assert changed_new
            assert {t.name for t in await client.list_tools()} == {"second_tool"}
            changed_clear = await bridge.set_route_environment(sid, None)
            assert changed_clear
            assert await client.list_tools() == []


async def test_route_correlates_tool_call_id_from_note_tool_start() -> None:
    """Backends without MCP _meta toolUseId correlate call IDs via note_tool_start."""
    import asyncio

    seen_ids: list[str | None] = []

    async def capture(ctx: AgentContext, value: int) -> str:
        """Capture tool_call_id."""
        seen_ids.append(ctx.tool_call_id)
        return str(value)

    agent = Agent(name="bridged", model=TestModel(), tools=[capture])
    async with agent, ToolManagerBridge(node=agent) as bridge:
        sid = Session.create("bridged").session_id
        async with bridge.set_run_context(
            agent.get_context(), route=sid, track_tool_starts=True
        ) as route:
            # Even when the HTTP call arrives slightly before note_tool_start:
            async def announce_soon() -> None:
                await asyncio.sleep(0.02)
                route.note_tool_start("backend_tc_42", "capture", {"value": 7})

            announcer = asyncio.create_task(announce_soon())
            async with Client(bridge.url_for(sid), auth=bridge.token) as client:
                result = await client.call_tool("capture", {"value": 7})
            await announcer
        assert result.content[0].text == "7"  # type: ignore[union-attr]
        assert seen_ids == ["backend_tc_42"]


async def test_positional_only_run_context_preserves_ctx_parameter_on_bridge() -> None:
    """ClientTools with positional-only RunContext still expose and receive a 'ctx' param."""
    import asyncio
    from dataclasses import dataclass
    import json

    from exxec import LocalExecutionEnvironment

    from agentpool.sessions.environment import SessionEnvironment, use_session_environment
    from agentpool_server.served_turns.client_tools import ClientTools

    @dataclass
    class _Spec:
        name: str
        description: str | None
        parameters: dict[str, object]

    spec = _Spec(
        name="odd",
        description="Accepts ctx and non-identifier params",
        parameters={
            "type": "object",
            "properties": {"ctx": {"type": "string"}, "from": {"type": "string"}},
            "required": ["ctx", "from"],
        },
    )
    client_tools = ClientTools([spec])
    env = SessionEnvironment(env=LocalExecutionEnvironment(), providers=(client_tools.provider,))

    agent = Agent(name="bridged", model=TestModel())
    async with agent, ToolManagerBridge(node=agent) as bridge, AsyncExitStack() as stack:
        sid = Session.create("bridged").session_id
        turn = bridge.set_run_context(agent.get_context(), route=sid, track_tool_starts=True)
        with use_session_environment(env):
            route = await stack.enter_async_context(turn)
        async with Client(bridge.url_for(sid), auth=bridge.token) as client:
            listed = await client.list_tools()
            assert [t.name for t in listed] == ["odd"]
            assert set(listed[0].input_schema["properties"]) == {"ctx", "from"}

            route.note_tool_start("call_odd", "odd", {"ctx": "c", "from": "a"})
            call_task = asyncio.create_task(client.call_tool("odd", {"ctx": "c", "from": "a"}))
            for _ in range(50):
                if "call_odd" in client_tools.pending:
                    break
                await asyncio.sleep(0.01)
            assert "call_odd" in client_tools.pending
            assert json.loads(client_tools.pending["call_odd"].arguments) == {
                "ctx": "c",
                "from": "a",
            }
            client_tools.resolve({"call_odd": "ok"})
            assert not client_tools.pending  # Answered: the turn doesn't wait for the client now
            result = await call_task
            assert result.content[0].text == "ok"  # type: ignore[union-attr]


async def test_parallel_calls_of_one_tool_keep_their_own_ids() -> None:
    """The second call may reach the bridge before it is announced."""
    route = BridgeRoute("s", tracks_tool_starts=True)
    route.note_tool_start("paris", "weather", {"city": "Paris"})
    london = asyncio.create_task(route.resolve_tool_call_id(None, "weather", {"city": "London"}))
    await asyncio.sleep(0.02)
    route.note_tool_start("london", "weather", {"city": "London"})
    assert await london == "london"
    assert await route.resolve_tool_call_id(None, "weather", {"city": "Paris"}) == "paris"


async def test_calls_match_starts_announced_differently() -> None:
    route = BridgeRoute("s", tracks_tool_starts=True)
    route.note_tool_start("other", "forecast_weather", {})
    route.note_tool_start("prefixed", "mcp__agentpool-x-tools__weather", {"city": "Rome"})
    assert await route.resolve_tool_call_id(None, "weather", {"city": "Rome"}) == "prefixed"
    route.note_tool_start("no-args", "weather", {})
    assert await route.resolve_tool_call_id(None, "weather", {"city": "Rome"}) == "no-args"
    route.note_tool_start("more-args", "weather", {"city": "Rome", "unit": "C"})
    assert await route.resolve_tool_call_id(None, "weather", {"city": "Rome"}) == "more-args"


async def test_turn_without_session_environment_has_no_tools_of_the_last_one() -> None:
    from exxec import LocalExecutionEnvironment

    from agentpool.resource_providers import StaticResourceProvider
    from agentpool.sessions.environment import SessionEnvironment, use_session_environment
    from agentpool.tools.base import FunctionTool

    async def session_tool() -> str:
        """A session's tool."""
        return "x"

    provider = StaticResourceProvider(name="s", tools=[FunctionTool.from_callable(session_tool)])
    env = SessionEnvironment(env=LocalExecutionEnvironment(), providers=(provider,))
    agent = Agent(name="bridged", model=TestModel())
    changes: list[Any] = []

    async def on_message(message: Any) -> None:
        changes.append(message)

    async with agent, ToolManagerBridge(node=agent) as bridge:
        sid = Session.create("bridged").session_id
        url = bridge.url_for(sid)
        # The handshake protocol, as Claude Code and Codex speak it
        async with Client(
            url, auth=bridge.token, message_handler=on_message, mode="legacy"
        ) as client:
            assert await client.list_tools() == []  # Connected before the first turn
            with use_session_environment(env):
                async with bridge.set_run_context(agent.get_context(), route=sid):
                    assert [tool.name for tool in await client.list_tools()] == ["session_tool"]
                    async with asyncio.timeout(5):  # Told that there is something new
                        while not changes:
                            await asyncio.sleep(0.01)
            async with bridge.set_run_context(agent.get_context(), route=sid):
                assert await client.list_tools() == []


async def test_a_lazily_started_bridge_keeps_nothing_of_the_session_starting_it() -> None:
    """Calls of a session without an environment don't run in the first session's."""
    from exxec import LocalExecutionEnvironment

    from agentpool.sessions.environment import SessionEnvironment, use_session_environment

    async def where(ctx: AgentContext) -> str:
        """Report the working directory."""
        return str(ctx.agent.env.cwd)

    agent = Agent(name="bridged", model=TestModel(), tools=[where])
    first, second = Session.create("bridged"), Session.create("bridged")
    session_env = SessionEnvironment(env=LocalExecutionEnvironment(cwd="/srv/first"))
    async with agent:
        bridge = ToolManagerBridge(node=agent)
        try:
            with agent.use_session(first), use_session_environment(session_env):
                await bridge.ensure_started()
            async with bridge.set_run_context(agent.get_context(), route=second.session_id):
                ran_in = await _text(bridge.url_for(second.session_id), "where", bridge.token)
        finally:
            await bridge.stop()
    assert ran_in != "/srv/first"


async def test_a_turn_failing_to_start_leaves_its_route() -> None:
    from exxec import LocalExecutionEnvironment

    from agentpool.resource_providers import ResourceProvider
    from agentpool.sessions.environment import SessionEnvironment, use_session_environment

    class Broken(ResourceProvider):
        async def get_tools(self) -> Any:
            raise RuntimeError("no tools")

    env = SessionEnvironment(env=LocalExecutionEnvironment(), providers=(Broken(name="broken"),))
    agent = Agent(name="bridged", model=TestModel())
    async with agent, ToolManagerBridge(node=agent) as bridge:
        with use_session_environment(env), pytest.raises(RuntimeError, match="no tools"):
            async with bridge.set_run_context(agent.get_context(), route="s"):
                pass
        assert bridge.context("s") is None
