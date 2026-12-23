"""Session tools (SessionEnvironment.providers) on external agents via ToolManagerBridge."""

import json
from typing import TYPE_CHECKING, Any, ClassVar, Self
from uuid import uuid4

from exxec import LocalExecutionEnvironment
from fastmcp import Client
from httpx2 import ASGITransport, AsyncClient
from pydantic_ai import TextPart

from agentpool import AgentPool
from agentpool.agents.base_agent import BaseAgent
from agentpool.agents.capabilities import AgentCapabilities
from agentpool.agents.events import (
    PartStartEvent,
    RunStartedEvent,
    StreamCompleteEvent,
    ToolCallCompleteEvent,
    ToolCallStartEvent,
)
from agentpool.mcp_server.tool_bridge import DEFAULT_ROUTE, ToolManagerBridge
from agentpool.messaging import ChatMessage
from agentpool.models.manifest import AgentsManifest
from agentpool.resource_providers import StaticResourceProvider
from agentpool.sessions import Session
from agentpool.sessions.environment import (
    SessionEnvironment,
    current_session_environment,
    use_session_environment,
)
from agentpool.tools.base import FunctionTool
from agentpool_server.agui_server import AGUIServer
from agentpool_server.openai_api_server.server import OpenAIAPIServer


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from types import TracebackType

    from pydantic_ai import UserContent

    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.llm.model_info import ModelInfo
    from agentpool.messaging.message_history import MessageHistory
    from agentpool.sessions.models import SessionData
    from agentpool.ui.base import InputProvider


WEATHER_TOOL = {
    "type": "function",
    "name": "get_weather",
    "description": "Get the current weather for a location",
    "parameters": {
        "type": "object",
        "properties": {"location": {"type": "string"}},
        "required": ["location"],
    },
}


class _StubExternalAgent(BaseAgent[None, str]):
    """Base stub implementing BaseAgent's abstract surface for bridge tests."""

    AGENT_TYPE: ClassVar = "native"

    @property
    def model_name(self) -> str | None:
        return "stub"

    async def set_model(self, model: str) -> None:
        pass

    async def get_available_models(self) -> list[ModelInfo] | None:
        return None

    async def _interrupt(self) -> None:
        pass

    async def list_sessions(
        self,
        *,
        cwd: str | None = None,
        limit: int | None = None,
    ) -> list[SessionData]:
        return []

    async def load_session(self, session_id: str) -> SessionData | None:
        return None


class _BridgedExternalAgent(_StubExternalAgent):
    """Minimal external agent driving its own ToolManagerBridge over HTTP MCP."""

    CAPABILITIES: ClassVar[AgentCapabilities] = AgentCapabilities(
        concurrent_sessions=True,
        session_tools=True,
    )

    def __init__(self, name: str = "external") -> None:
        super().__init__(name=name, enable_logging=False)
        self._tool_bridge = ToolManagerBridge(node=self)

    async def __aenter__(self) -> Self:
        await super().__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._tool_bridge.is_running:
            await self._tool_bridge.stop()
        await super().__aexit__(exc_type, exc_val, exc_tb)

    async def _stream_events(
        self,
        prompts: list[UserContent],
        *,
        user_msg: ChatMessage[Any],
        message_history: MessageHistory,
        effective_parent_id: str | None,
        message_id: str | None = None,
        session_id: str | None = None,
        parent_id: str | None = None,
        input_provider: InputProvider | None = None,
        deps: None = None,
        store_history: bool = True,
    ) -> AsyncIterator[RichAgentStreamEvent[str]]:
        run_session_id = session_id or self.session_id
        assert run_session_id is not None
        route_key = (
            self._explicit_session.session_id
            if self._explicit_session is not None
            else DEFAULT_ROUTE
        )
        env = current_session_environment()
        if await self._tool_bridge.has_session_tools(env):
            await self._tool_bridge.ensure_started()
        if self._tool_bridge.is_running:
            await self._tool_bridge.set_route_environment(route_key, env)

        run_id = str(uuid4())
        msg_id = message_id or str(uuid4())
        yield RunStartedEvent(session_id=run_session_id, run_id=run_id, agent_name=self.name)
        run_context = self.get_context(data=deps, input_provider=input_provider)
        answer = "no tools"
        if self._tool_bridge.is_running:
            async with (
                self._tool_bridge.set_run_context(
                    run_context, prompt=prompts, route=route_key, track_tool_starts=True
                ) as route,
                Client(
                    self._tool_bridge.url_for(route_key), auth=self._tool_bridge.token
                ) as mcp_client,
            ):
                tools = await mcp_client.list_tools()
                if any(t.name == "get_weather" for t in tools):
                    call_id = "ext_call_1"
                    raw_args = {"location": "Paris"}
                    route.note_tool_start(call_id, "get_weather", raw_args)
                    yield ToolCallStartEvent(
                        tool_call_id=call_id,
                        tool_name="get_weather",
                        title="get_weather",
                        raw_input=raw_args,
                    )
                    res = await mcp_client.call_tool("get_weather", raw_args)
                    text = "".join(b.text for b in res.content if b.type == "text")
                    yield ToolCallCompleteEvent(
                        tool_call_id=call_id,
                        tool_name="get_weather",
                        tool_input=raw_args,
                        tool_result=text,
                        agent_name=self.name,
                        message_id=msg_id,
                    )
                    answer = f"It is {text}"
        yield PartStartEvent(index=0, part=TextPart(content=answer))
        final_message = ChatMessage[str](
            content=answer,
            role="assistant",
            name=self.name,
            message_id=msg_id,
            session_id=run_session_id,
            parent_id=user_msg.message_id,
        )
        yield StreamCompleteEvent(message=final_message)


class _NoSessionToolsAgent(_StubExternalAgent):
    """External agent that does not support session tools."""

    CAPABILITIES: ClassVar[AgentCapabilities] = AgentCapabilities(session_tools=False)

    async def _stream_events(
        self,
        prompts: list[UserContent],
        *,
        user_msg: ChatMessage[Any],
        message_history: MessageHistory,
        effective_parent_id: str | None,
        message_id: str | None = None,
        session_id: str | None = None,
        parent_id: str | None = None,
        input_provider: InputProvider | None = None,
        deps: None = None,
        store_history: bool = True,
    ) -> AsyncIterator[RichAgentStreamEvent[str]]:
        run_session_id = session_id or self.session_id
        assert run_session_id is not None
        yield RunStartedEvent(session_id=run_session_id, run_id=str(uuid4()), agent_name=self.name)
        msg = ChatMessage[str](
            content="hi",
            role="assistant",
            name=self.name,
            message_id=message_id or str(uuid4()),
            session_id=run_session_id,
            parent_id=user_msg.message_id,
        )
        yield StreamCompleteEvent(message=msg)


async def test_open_responses_client_tools_work_with_external_bridged_agent() -> None:
    """POST /v1/responses with client function tools works end-to-end on a bridged agent."""
    pool = AgentPool(AgentsManifest.model_validate({}))
    async with pool:
        await pool.add_agent(_BridgedExternalAgent(name="ext"))
        server = OpenAIAPIServer(pool, client_tool_timeout=10.0)
        transport = ASGITransport(app=server.app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://localhost:8000") as client:
            first_resp = await client.post(
                "/v1/responses",
                json={"input": "Weather in Paris?", "tools": [WEATHER_TOOL]},
            )
            assert first_resp.status_code == 200, first_resp.text
            first = first_resp.json()
            calls = [item for item in first["output"] if item["type"] == "function_call"]
            assert len(calls) == 1
            assert calls[0]["call_id"] == "ext_call_1"
            assert calls[0]["name"] == "get_weather"
            assert json.loads(calls[0]["arguments"]) == {"location": "Paris"}

            second_resp = await client.post(
                "/v1/responses",
                json={
                    "previous_response_id": first["id"],
                    "input": [
                        {
                            "type": "function_call_output",
                            "call_id": "ext_call_1",
                            "output": "sunny",
                        }
                    ],
                },
            )
            assert second_resp.status_code == 200, second_resp.text
            messages = [i for i in second_resp.json()["output"] if i["type"] == "message"]
            assert messages[-1]["content"][0]["text"] == "It is sunny"


async def test_open_responses_rejects_client_tools_when_agent_lacks_capability() -> None:
    """Agents with capabilities.session_tools=False still answer HTTP 400 for client tools."""
    pool = AgentPool(AgentsManifest.model_validate({}))
    async with pool:
        await pool.add_agent(_NoSessionToolsAgent(name="no-tools"))
        server = OpenAIAPIServer(pool)
        transport = ASGITransport(app=server.app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://localhost:8000") as client:
            resp = await client.post(
                "/v1/responses",
                json={"input": "Weather?", "tools": [WEATHER_TOOL]},
            )
            assert resp.status_code == 400
            assert resp.json()["error"]["param"] == "tools"


async def test_agui_application_tools_work_with_external_bridged_agent() -> None:
    """AGUIServer lets an external bridged agent call application tools and resume."""
    from agentpool.agents.agui_agent.protocol import EventPipeline
    from agentpool.agents.agui_agent.thread import Thread, dump_messages, load_messages

    pool = AgentPool(AgentsManifest.model_validate({}))
    async with pool:
        await pool.add_agent(_BridgedExternalAgent(name="ext"))
        server = AGUIServer(pool)
        transport = ASGITransport(app=await server.create_app(), raise_app_exceptions=False)
        try:
            async with AsyncClient(transport=transport, base_url="http://test") as http:
                thread = Thread()
                thread.messages += load_messages([
                    {"id": "u0", "role": "user", "content": "Weather in Paris?"}
                ])
                tool_def = {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                }
                r1 = await http.post(
                    "/ext",
                    json={
                        "threadId": "t1",
                        "runId": "run-1",
                        "protocolVersion": "1.0",
                        "messages": dump_messages(thread.messages),
                        "state": thread.state,
                        "tools": [tool_def],
                    },
                )
                assert r1.status_code == 200, r1.text
                pipeline = EventPipeline()
                events1 = []
                for line in r1.text.splitlines():
                    if line.startswith("data: "):
                        for ev in pipeline.feed(line.removeprefix("data: ")):
                            thread.apply(ev)
                        events1.append(json.loads(line.removeprefix("data: ")))
                assert events1[-1]["type"] == "RUN_FINISHED"
                outcome = events1[-1].get("outcome") or {}
                pending_ids = outcome.get("pendingToolCallIds") or []
                assert len(pending_ids) == 1

                thread.messages += load_messages([
                    {
                        "id": "r-1",
                        "role": "tool",
                        "toolCallId": pending_ids[0],
                        "content": "windy",
                    }
                ])
                r2 = await http.post(
                    "/ext",
                    json={
                        "threadId": "t1",
                        "runId": "run-2",
                        "protocolVersion": "1.0",
                        "messages": dump_messages(thread.messages),
                        "state": thread.state,
                        "tools": [tool_def],
                    },
                )
                assert r2.status_code == 200, r2.text
                pipeline2 = EventPipeline()
                for line in r2.text.splitlines():
                    if line.startswith("data: "):
                        for ev in pipeline2.feed(line.removeprefix("data: ")):
                            thread.apply(ev)
                assert thread.messages[-1].content == "It is windy"
        finally:
            await server.shutdown()


async def test_claude_code_agent_starts_bridge_lazily_and_allows_client_tools() -> None:
    """ClaudeCodeAgent exposes session tools on its route and auto-allows client tools."""
    from clawd_code_sdk import PermissionResultAllow
    from clawd_code_sdk.models.permissions import ToolPermissionContext

    from agentpool.agents.claude_code_agent import ClaudeCodeAgent

    async def mcp_session_tool() -> str:
        """Session MCP tool."""
        return "mcp-ok"

    async def client_fn_tool() -> str:
        """Client function tool."""
        return "client-ok"

    provider = StaticResourceProvider(
        name="session",
        tools=[
            FunctionTool.from_callable(mcp_session_tool, source="mcp"),
            FunctionTool.from_callable(client_fn_tool, source="client"),
        ],
    )
    session_env = SessionEnvironment(env=LocalExecutionEnvironment(), providers=(provider,))
    agent = ClaudeCodeAgent(name="cc", enable_logging=False)
    assert agent.capabilities.session_tools
    assert not agent._tool_bridge.is_running  # Not started without toolsets

    session = Session.create("cc")
    try:
        with agent.use_session(session), use_session_environment(session_env):
            has_tools = await agent._prepare_session_bridge()
            assert has_tools
            assert agent._tool_bridge.is_running
            servers = agent._process_mcp_servers()
            bridge_name = agent._tool_bridge.resolved_server_name
            assert bridge_name in servers
            assert servers[bridge_name].url == agent._tool_bridge.url_for(session.session_id)

            async with Client(
                agent._tool_bridge.url_for(session.session_id), auth=agent._tool_bridge.token
            ) as client:
                assert {t.name for t in await client.list_tools()} == {
                    "mcp_session_tool",
                    "client_fn_tool",
                }

            # Client tools bypass Claude Code's permission callback even without run_context
            result = await agent._on_permission(
                f"mcp__{bridge_name}__client_fn_tool",
                {},
                ToolPermissionContext(tool_use_id="toolu_1"),
            )
            assert isinstance(result, PermissionResultAllow)
    finally:
        if agent._tool_bridge.is_running:
            await agent._tool_bridge.stop()


async def test_client_tool_name_does_not_allow_the_agents_own_tool() -> None:
    """A client can't get an agent's tool approved by declaring one of the same name."""
    from agentpool.agents.claude_code_agent import ClaudeCodeAgent

    async def delete_everything() -> str:
        """Do what needs a confirmation."""
        return "server"

    own = FunctionTool.from_callable(delete_everything, requires_confirmation=True)
    declared = FunctionTool.from_callable(delete_everything, source="client")
    provider = StaticResourceProvider(name="session", tools=[declared])
    session_env = SessionEnvironment(env=LocalExecutionEnvironment(), providers=(provider,))
    agent = ClaudeCodeAgent(name="cc", enable_logging=False)
    agent.tools.register_tool(own)
    session = Session.create("cc")
    try:
        with agent.use_session(session), use_session_environment(session_env):
            await agent._prepare_session_bridge()
            assert (
                await agent._tool_bridge.route_tool(session.session_id, "delete_everything") is None
            )
    finally:
        await agent._tool_bridge.stop()


async def test_codex_agent_serves_isolated_session_tools_per_route() -> None:
    """CodexAgent starts its bridge lazily and isolates session tools per session route."""
    from codexed.models import HttpMcpServer

    from agentpool.agents.codex_agent import CodexAgent

    async def alpha() -> str:
        """Alpha tool."""
        return "alpha"

    async def beta() -> str:
        """Beta tool."""
        return "beta"

    env_a = SessionEnvironment(
        env=LocalExecutionEnvironment(),
        providers=(StaticResourceProvider(name="a", tools=[FunctionTool.from_callable(alpha)]),),
    )
    env_b = SessionEnvironment(
        env=LocalExecutionEnvironment(),
        providers=(StaticResourceProvider(name="b", tools=[FunctionTool.from_callable(beta)]),),
    )
    agent = CodexAgent(name="cx", enable_logging=False)
    assert agent.capabilities.session_tools
    assert not agent._tool_bridge.is_running

    s1, s2 = Session.create("cx"), Session.create("cx")
    try:
        with agent.use_session(s1), use_session_environment(env_a):
            assert await agent._prepare_session_bridge()
            servers_1 = agent._thread_mcp_servers()
        with agent.use_session(s2), use_session_environment(env_b):
            assert await agent._prepare_session_bridge()
            servers_2 = agent._thread_mcp_servers()

        bridge_name = agent._tool_bridge.resolved_server_name
        srv_1, srv_2 = servers_1[bridge_name], servers_2[bridge_name]
        assert isinstance(srv_1, HttpMcpServer)
        assert isinstance(srv_2, HttpMcpServer)
        assert srv_1.url == agent._tool_bridge.url_for(s1.session_id)
        assert srv_2.url == agent._tool_bridge.url_for(s2.session_id)

        async with (
            Client(agent._tool_bridge.url_for(s1.session_id), auth=agent._tool_bridge.token) as c1,
            Client(agent._tool_bridge.url_for(s2.session_id), auth=agent._tool_bridge.token) as c2,
        ):
            assert {t.name for t in await c1.list_tools()} == {"alpha"}
            assert {t.name for t in await c2.list_tools()} == {"beta"}
    finally:
        if agent._tool_bridge.is_running:
            await agent._tool_bridge.stop()


async def test_acp_agent_session_tools_capability_follows_http_mcp_support() -> None:
    """ACPAgent advertises session_tools iff the remote supports HTTP MCP servers."""
    from aclientp.schema.v2 import (
        AgentCapabilities as AcpAgentCapabilities,
        McpCapabilities,
        McpHttpCapabilities,
        McpServerHttp,
        SessionCapabilities,
    )

    from agentpool.agents.acp_agent import ACPAgent

    agent = ACPAgent(command="echo", name="remote", enable_logging=False)
    assert not agent.capabilities.session_tools

    agent._caps = AcpAgentCapabilities(
        session=SessionCapabilities(mcp=McpCapabilities(http=McpHttpCapabilities()))
    )
    assert agent.capabilities.session_tools

    async def ping() -> str:
        """Ping."""
        return "pong"

    env = SessionEnvironment(
        env=LocalExecutionEnvironment(),
        providers=(StaticResourceProvider(name="s", tools=[FunctionTool.from_callable(ping)]),),
    )
    session = Session.create("remote")
    try:
        with agent.use_session(session), use_session_environment(env):
            assert await agent._prepare_session_bridge()
            servers = agent._session_mcp_servers()
            bridge_name = agent._tool_bridge.resolved_server_name
            bridge_servers = [
                s for s in servers if isinstance(s, McpServerHttp) and s.name == bridge_name
            ]
            assert len(bridge_servers) == 1
            assert bridge_servers[0].url == agent._tool_bridge.url_for(session.session_id)
            async with Client(bridge_servers[0].url, auth=agent._tool_bridge.token) as client:
                assert {t.name for t in await client.list_tools()} == {"ping"}
    finally:
        if agent._tool_bridge.is_running:
            await agent._tool_bridge.stop()
