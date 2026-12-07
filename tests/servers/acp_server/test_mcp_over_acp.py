"""MCP servers the client provides over the ACP connection (``"type": "acp"``, v1 and v2).

The client side is aclientp's ``McpOverAcpProvider`` on an in-memory connection; the
agent calls the client's tool, and the call goes out as ``mcp/message``.
"""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import json
from typing import TYPE_CHECKING, Any

from aclientp.client.connection import ClientSideConnection
from aclientp.client.implementations import NoOpClient
from aclientp.mcp_over_acp import McpOutcome, McpOverAcpProvider, McpProtocolError
from aclientp.router import RoutedAgentConnection
from aclientp.schema import (
    CancelNotification,
    InitializeRequest,
    MessageMcpRequest,
    MessageMcpResponse,
    NewSessionRequest,
    PromptRequest,
    SessionNotification,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    v2,
)
from aclientp.v2.agent import AgentSideConnection as V2AgentSideConnection
from aclientp.v2.client import Client as V2Client, ClientSideConnection as V2ClientSideConnection
import anyio
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from agentpool import Agent, AgentPool
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent
from tests.servers.acp_server.test_v2_agent import _Reader, _Writer


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator

    from aclientp.mcp_over_acp import McpAdmission, McpOperation
    from pydantic_ai import ModelMessage


TIMEOUT = 10
WORD_COUNT = {
    "name": "word_count",
    "description": "Count the words of a text.",
    "inputSchema": {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
}

LISTED = {"resultType": "complete", "ttlMs": 0, "cacheScope": "private"}
"""What a 2026-07-28 list result carries besides the items."""


@dataclass
class ClientTools:
    """The client's MCP server: records what it was asked, and for which session / call."""

    provider: McpOverAcpProvider = field(default_factory=McpOverAcpProvider)
    calls: list[McpOperation] = field(default_factory=list)
    methods: list[str] = field(default_factory=list)
    known_sessions: set[str] = field(default_factory=set)
    admitted_unknown: list[str] = field(default_factory=list)
    block: bool = False
    """Calls never finish (until cancelled)."""
    call_started: asyncio.Event = field(default_factory=asyncio.Event)
    cancelled: asyncio.Event = field(default_factory=asyncio.Event)

    async def handle(self, op: McpOperation) -> McpOutcome:
        self.methods.append(op.method)
        match op.method:
            case "tools/list":
                return McpOutcome(result={"tools": [WORD_COUNT], **LISTED})
            case "tools/call":
                self.calls.append(op)
                self.call_started.set()
                if self.block:
                    try:
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        self.cancelled.set()
                        raise
                token = ((op.params or {}).get("_meta") or {}).get("progressToken")
                if token is not None:
                    progress = {"progressToken": token, "progress": 1, "total": 2}
                    await op.notify("notifications/progress", {**progress, "message": "halfway"})
                text = (op.params or {})["arguments"]["text"]
                content = [{"type": "text", "text": f"{len(text.split())} words"}]
                return McpOutcome(result={"content": content, "resultType": "complete"})
            case _:
                raise McpProtocolError(-32601, f"Method not found: {op.method}")

    def admit(self, request: McpAdmission) -> None:
        # The agent waits until the client knows the session before it asks anything
        if request.require_session() not in self.known_sessions:
            self.admitted_unknown.append(request.method)


def _model(seen: list[str] | None = None) -> FunctionModel:
    """Calls the client's ``word_count`` tool once, then answers (``seen``: what it got)."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        if len(messages) == 1:
            [name] = [t.name for t in info.function_tools if t.name.endswith("word_count")]
            args = '{"text": "one two three"}'
            yield {0: DeltaToolCall(name=name, json_args=args, tool_call_id="call-1")}
        else:
            if seen is not None:
                seen.append(str(messages[-1]))
            yield "done"

    return FunctionModel(stream_function=stream)


def _streams() -> tuple[Any, ...]:
    to_agent_send, to_agent_recv = anyio.create_memory_object_stream[bytes](100)
    to_client_send, to_client_recv = anyio.create_memory_object_stream[bytes](100)
    return (
        _Writer(to_client_send),
        _Reader(to_agent_recv),
        _Writer(to_agent_send),
        _Reader(to_client_recv),
    )


class _V1Client(NoOpClient):
    def __init__(self, tools: ClientTools) -> None:
        super().__init__()
        self.tools = tools
        self.conn: ClientSideConnection | None = None
        self.updates: list[Any] = []

    async def session_update(self, params: SessionNotification) -> None:
        self.updates.append(params.update)

    async def mcp_message(self, params: MessageMcpRequest) -> MessageMcpResponse:
        assert self.conn is not None
        return (await self.tools.provider.handle_request(self.conn, params)).to_v1()


@asynccontextmanager
async def _v1(
    tools: ClientTools, seen: list[str] | None = None
) -> AsyncGenerator[tuple[ClientSideConnection, _V1Client]]:
    async with AgentPool() as pool:
        agent = Agent(name="a", model=_model(seen), agent_pool=pool)
        pool.register("a", agent)
        agent_writer, agent_reader, client_writer, client_reader = _streams()
        agent_conn = RoutedAgentConnection(
            agent_writer,
            agent_reader,
            v2=lambda conn: AgentPoolACPAgent(conn, default_agent=agent, load_skills=False),
        )
        client = _V1Client(tools)
        client_conn = ClientSideConnection(lambda _agent: client, client_writer, client_reader)
        client.conn = client_conn
        yield client_conn, client
        await client_conn.close()
        await agent_conn.close()


async def test_v1_agent_calls_the_clients_tool_over_acp() -> None:
    tools = ClientTools()
    seen: list[str] = []
    async with _v1(tools, seen) as (conn, client):
        init = await conn.initialize(InitializeRequest(protocol_version=1))
        assert init.agent_capabilities is not None
        mcp_caps = init.agent_capabilities.mcp_capabilities
        assert mcp_caps is not None
        assert mcp_caps.acp

        server = tools.provider.register_server(
            conn, name="client-tools", handler=tools.handle, admit=tools.admit
        )
        session = await conn.new_session(
            NewSessionRequest(cwd="/tmp", mcp_servers=[server.declaration])
        )
        tools.known_sessions.add(session.session_id)
        prompt = [TextContentBlock(text="count")]
        response = await asyncio.wait_for(
            conn.prompt(PromptRequest(session_id=session.session_id, prompt=prompt)), TIMEOUT
        )

        assert response.stop_reason == "end_turn"
        [call] = tools.calls
        assert call.session_id == session.session_id
        started = [u for u in client.updates if isinstance(u, ToolCallStart)]
        assert [u.tool_call_id for u in started] == [call.tool_call_id]
        assert call.tool_call_id is not None
        # The tool's progress reached the client's tool call, its result the model
        titles = [
            u.title
            for u in client.updates
            if isinstance(u, ToolCallProgress) and u.tool_call_id == call.tool_call_id
        ]
        assert "halfway (50%)" in titles
        [tool_result] = seen
        assert "3 words" in tool_result
        assert "tools/list" in tools.methods
        assert not tools.admitted_unknown  # Nothing was asked before the client knew it
        await server.dispose()


async def test_v1_cancelling_the_turn_cancels_the_clients_tool() -> None:
    tools = ClientTools(block=True)
    async with _v1(tools) as (conn, _client):
        await conn.initialize(InitializeRequest(protocol_version=1))
        server = tools.provider.register_server(conn, name="client-tools", handler=tools.handle)
        session = await conn.new_session(
            NewSessionRequest(cwd="/tmp", mcp_servers=[server.declaration])
        )
        prompt = [TextContentBlock(text="count")]
        turn = asyncio.create_task(
            conn.prompt(PromptRequest(session_id=session.session_id, prompt=prompt))
        )
        await asyncio.wait_for(tools.call_started.wait(), TIMEOUT)
        await conn.cancel(CancelNotification(session_id=session.session_id))

        await asyncio.wait_for(tools.cancelled.wait(), TIMEOUT)  # $/cancel_request reached it
        assert (await asyncio.wait_for(turn, TIMEOUT)).stop_reason == "cancelled"
        await server.dispose()


async def test_v1_unserved_server_does_not_break_the_session() -> None:
    """A declared server the client no longer serves offers nothing; the session works."""
    tools = ClientTools()
    async with _v1(tools) as (conn, _client):
        await conn.initialize(InitializeRequest(protocol_version=1))
        server = tools.provider.register_server(conn, name="gone", handler=tools.handle)
        declaration = server.declaration
        await server.dispose()  # Its requests now fail with "server unavailable"
        session = await conn.new_session(NewSessionRequest(cwd="/tmp", mcp_servers=[declaration]))
        assert session.session_id


class _V2Client(V2Client):
    def __init__(self, tools: ClientTools) -> None:
        self.tools = tools
        self.conn: V2ClientSideConnection | None = None
        self.updates: list[Any] = []
        self.notifications: list[v2.UpdateSessionNotification] = []
        self.idle = asyncio.Event()

    async def session_update(self, params: v2.UpdateSessionNotification) -> None:
        self.updates.append(params.update)
        self.notifications.append(params)
        if isinstance(params.update, v2.SubagentUpdate):
            self.tools.known_sessions.add(params.update.session_id)
        if isinstance(params.update, v2.IdleStateSessionUpdate):
            self.idle.set()

    async def mcp_message(
        self, params: v2.MessageMcpRequest
    ) -> v2.MessageMcpResult | v2.MessageMcpError:
        assert self.conn is not None
        return (await self.tools.provider.handle_request(self.conn, params)).to_v2()

    async def wait_idle(self, session_id: str) -> v2.IdleStateSessionUpdate:
        """Wait until ``session_id`` itself reports ``idle``."""
        async with asyncio.timeout(TIMEOUT):
            while True:
                for n in self.notifications:
                    if n.session_id == session_id and isinstance(
                        n.update, v2.IdleStateSessionUpdate
                    ):
                        return n.update
                await asyncio.sleep(0.01)


async def test_v2_agent_calls_the_clients_tool_over_acp() -> None:
    tools = ClientTools()
    async with AgentPool() as pool:
        agent = Agent(name="a", model=_model(), agent_pool=pool)
        pool.register("a", agent)
        agent_writer, agent_reader, client_writer, client_reader = _streams()
        agent_conn = V2AgentSideConnection(
            lambda conn: AgentPoolACPAgent(conn, default_agent=agent, load_skills=False),
            agent_writer,
            agent_reader,
        )
        client = _V2Client(tools)
        conn = V2ClientSideConnection(client, client_writer, client_reader)
        client.conn = conn
        try:
            info = v2.Implementation(name="test-client", version="1")
            init = await conn.initialize(v2.InitializeRequest(protocol_version=2, info=info))
            assert isinstance(init.capabilities, v2.AgentCapabilities)
            session_caps = init.capabilities.session
            assert isinstance(session_caps, v2.SessionCapabilities)
            assert isinstance(session_caps.mcp, v2.McpCapabilities)
            assert v2.is_set(session_caps.mcp.acp)

            server = tools.provider.register_server(
                conn, name="client-tools", handler=tools.handle, admit=tools.admit
            )
            request = v2.NewSessionRequest(cwd="/tmp", mcp_servers=[server.v2_declaration])
            session = await conn.new_session(request)
            tools.known_sessions.add(session.session_id)
            prompt = [v2.TextContent(text="count")]
            await conn.prompt(v2.PromptRequest(session_id=session.session_id, prompt=prompt))
            await asyncio.wait_for(client.idle.wait(), TIMEOUT)

            [call] = tools.calls
            assert call.session_id == session.session_id
            tool_calls = {
                u.tool_call_id for u in client.updates if isinstance(u, v2.ToolCallSessionUpdate)
            }
            assert tool_calls == {call.tool_call_id}
            assert not tools.admitted_unknown
            await server.dispose()
        finally:
            await conn.close()
            await agent_conn.close()


@asynccontextmanager
async def _v2_with_subagent(
    tools: ClientTools,
    lead_model: FunctionModel,
    helper_model: FunctionModel,
) -> AsyncGenerator[tuple[V2ClientSideConnection, _V2Client, str]]:
    """Connected v2 client + parent agent (with ``SubagentTools``) + ``helper`` agent."""
    from agentpool_config.toolsets import SubagentToolsetConfig

    async with AgentPool() as pool:
        await pool.add_agent(Agent(name="helper", model=helper_model))
        agent = Agent(
            name="a",
            model=lead_model,
            toolsets=[SubagentToolsetConfig().get_provider()],
            agent_pool=pool,
        )
        pool.register("a", agent)
        agent_writer, agent_reader, client_writer, client_reader = _streams()
        agent_conn = V2AgentSideConnection(
            lambda conn: AgentPoolACPAgent(conn, default_agent=agent, load_skills=False),
            agent_writer,
            agent_reader,
        )
        client = _V2Client(tools)
        conn = V2ClientSideConnection(client, client_writer, client_reader)
        client.conn = conn
        try:
            info = v2.Implementation(name="test-client", version="1")
            await conn.initialize(v2.InitializeRequest(protocol_version=2, info=info))
            server = tools.provider.register_server(
                conn, name="client-tools", handler=tools.handle, admit=tools.admit
            )
            request = v2.NewSessionRequest(cwd="/tmp", mcp_servers=[server.v2_declaration])
            session = await conn.new_session(request)
            tools.known_sessions.add(session.session_id)
            try:
                yield conn, client, session.session_id
            finally:
                await server.dispose()
        finally:
            await conn.close()
            await agent_conn.close()


async def test_v2_subagent_mcp_requests_name_child_session_and_tool_call() -> None:
    """MCP-over-ACP calls from a subagent name the child session and its tool call."""

    async def helper_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        if len(messages) == 1:
            [name] = [t.name for t in info.function_tools if t.name.endswith("word_count")]
            args = json.dumps({"text": "one two three"})
            yield {0: DeltaToolCall(name=name, json_args=args, tool_call_id="child-call-1")}
        else:
            yield "counted"

    async def lead_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        if len(messages) == 1:
            args = {"agent_or_team": "helper", "prompt": "count words", "description": "Count"}
            yield {0: DeltaToolCall(name="task", json_args=json.dumps(args), tool_call_id="c-task")}
        elif len(messages) == 3:
            [name] = [t.name for t in info.function_tools if t.name.endswith("word_count")]
            args = json.dumps({"text": "parent call"})
            yield {0: DeltaToolCall(name=name, json_args=args, tool_call_id="parent-call-1")}
        else:
            yield "all done"

    tools = ClientTools()
    lead_model = FunctionModel(stream_function=lead_stream)
    helper_model = FunctionModel(stream_function=helper_stream)
    async with _v2_with_subagent(tools, lead_model, helper_model) as (conn, client, session_id):
        prompt = [v2.TextContent(text="delegate then count")]
        await conn.prompt(v2.PromptRequest(session_id=session_id, prompt=prompt))
        idle = await client.wait_idle(session_id)
        assert idle.stop_reason == "end_turn"

        child_id = next(
            n.update.session_id
            for n in client.notifications
            if n.session_id == session_id and isinstance(n.update, v2.SubagentUpdate)
        )
        [child_call, parent_call] = tools.calls
        assert child_call.session_id == child_id
        assert child_call.session_id != session_id
        assert child_call.tool_call_id == "child-call-1"
        assert parent_call.session_id == session_id
        assert parent_call.tool_call_id == "parent-call-1"
        assert not tools.admitted_unknown  # Child announced before its MCP call went out


async def test_v2_background_subagent_mcp_request_names_child_session() -> None:
    """A background subagent calling MCP-over-ACP after parent idle still names its child ID."""
    proceed = asyncio.Event()

    async def helper_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        if len(messages) == 1:
            await proceed.wait()
            [name] = [t.name for t in info.function_tools if t.name.endswith("word_count")]
            args = json.dumps({"text": "in background"})
            yield {0: DeltaToolCall(name=name, json_args=args, tool_call_id="bg-child-call")}
        else:
            yield "bg done"

    async def lead_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        if len(messages) == 1:
            args = {
                "agent_or_team": "helper",
                "prompt": "count in background",
                "description": "Count bg",
                "async_mode": True,
            }
            yield {
                0: DeltaToolCall(name="task", json_args=json.dumps(args), tool_call_id="c-bg-task")
            }
        else:
            yield "started"

    tools = ClientTools()
    lead_model = FunctionModel(stream_function=lead_stream)
    helper_model = FunctionModel(stream_function=helper_stream)
    async with _v2_with_subagent(tools, lead_model, helper_model) as (conn, client, session_id):
        prompt = [v2.TextContent(text="start background")]
        await conn.prompt(v2.PromptRequest(session_id=session_id, prompt=prompt))
        idle = await client.wait_idle(session_id)
        assert idle.stop_reason == "end_turn"
        child_id = next(
            n.update.session_id
            for n in client.notifications
            if n.session_id == session_id and isinstance(n.update, v2.SubagentUpdate)
        )
        assert v2.is_set(idle.background)
        assert list(idle.background or ()) == [v2.BackgroundSubagent(session_id=child_id)]

        proceed.set()
        await asyncio.wait_for(tools.call_started.wait(), TIMEOUT)
        await client.wait_idle(child_id)

        [bg_call] = tools.calls
        assert bg_call.session_id == child_id
        assert bg_call.tool_call_id == "bg-child-call"
        assert not tools.admitted_unknown
