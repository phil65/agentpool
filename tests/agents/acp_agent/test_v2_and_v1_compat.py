"""End-to-end tests for ACPAgent speaking ACP v2 natively and ACP v1 via wrap_v1_compat."""

import asyncio
from typing import Any

from aclientp.agent.connection import AgentSideConnection as V1AgentSideConnection
from aclientp.agent.protocol import Agent as V1Agent
from aclientp.schema import (
    AgentCapabilities as V1AgentCapabilities,
    AgentMessageChunk as V1AgentMessageChunk,
    AgentPlanUpdate as V1AgentPlanUpdate,
    AllowedOutcome as V1AllowedOutcome,
    DeniedOutcome as V1DeniedOutcome,
    Implementation as V1Implementation,
    InitializeResponse as V1InitializeResponse,
    LoadSessionResponse as V1LoadSessionResponse,
    NewSessionResponse as V1NewSessionResponse,
    PermissionOption as V1PermissionOption,
    PlanEntry as V1PlanEntry,
    PromptResponse as V1PromptResponse,
    RequestPermissionRequest as V1RequestPermissionRequest,
    RequestPermissionResponse as V1RequestPermissionResponse,
    SelectSessionConfigOption as V1SelectSessionConfigOption,
    SessionCapabilities as V1SessionCapabilities,
    SessionConfigSelectOption as V1SessionConfigSelectOption,
    SessionMode as V1SessionMode,
    SessionModeState as V1SessionModeState,
    SessionNotification as V1SessionNotification,
    SetSessionConfigOptionResponse as V1SetSessionConfigOptionResponse,
    SetSessionModeResponse as V1SetSessionModeResponse,
    ToolCallProgress as V1ToolCallProgress,
    ToolCallStart as V1ToolCallStart,
    ToolCallUpdate as V1ToolCallUpdate,
    UserMessageChunk as V1UserMessageChunk,
)
from aclientp.schema.v2 import (
    AgentAuthCapabilities,
    AgentCapabilities,
    AgentMessageChunk,
    AuthAccount,
    AuthStatusCapabilities,
    AuthStatusRequest,
    AuthStatusResponse,
    CancelSessionNotification,
    CloseSessionRequest,
    CloseSessionResponse,
    Command,
    CommandPermissionSubject,
    Content,
    Error,
    ForkSessionRequest,
    ForkSessionResponse,
    IdleStateSessionUpdate,
    Implementation,
    InitializeRequest,
    InitializeResponse,
    ListSessionsRequest,
    ListSessionsResponse,
    NewSessionRequest,
    NewSessionResponse,
    PermissionOption,
    PromptRequest,
    PromptResponse,
    ReplayComplete,
    ReplayFromStart,
    RequestPermissionRequest,
    RequiresActionStateSessionUpdate,
    ResumeSessionRequest,
    ResumeSessionResponse,
    RunningStateSessionUpdate,
    SelectedPermissionOutcome,
    SelectSessionConfigOption,
    SessionCapabilities,
    SessionConfigSelectOption,
    SessionForkCapabilities,
    SessionInfo,
    SetConfigOptionIdRequest,
    SetSessionConfigOptionRequest,
    SetSessionConfigOptionResponse,
    TextContent,
    ToolCallContentChunk,
    ToolCallPermissionSubject,
    ToolCallSessionUpdate,
    ToolCallUpdate,
    UpdateSessionNotification,
    Usage,
    UserMessageChunk,
    is_set,
)
from aclientp.v2.agent import Agent as V2Agent, AgentSideConnection as V2AgentSideConnection
import anyio
from anyio.abc import ByteReceiveStream, ByteSendStream

from agentpool.agents.acp_agent import ACPAgent
from agentpool.agents.events import (
    PlanUpdateEvent,
    RunErrorEvent,
    StreamCompleteEvent,
    ToolCallCompleteEvent,
    ToolCallProgressEvent,
    ToolCallStartEvent,
)
from agentpool.tools.decisions import Approve
from agentpool.ui.mock_provider import MockInputProvider
from agentpool_server.acp_server.session import (
    _v1_to_v2_permission_response,
    _v2_to_v1_permission_request,
)


class _MemByteWriter(ByteSendStream):
    def __init__(self, send_stream: anyio.streams.memory.MemoryObjectSendStream[bytes]) -> None:
        self._send = send_stream

    async def send(self, item: bytes) -> None:
        await self._send.send(item)

    async def aclose(self) -> None:
        await self._send.aclose()


class _MemByteReader(ByteReceiveStream):
    def __init__(self, recv_stream: anyio.streams.memory.MemoryObjectReceiveStream[bytes]) -> None:
        self._recv = recv_stream
        self._buf = bytearray()

    async def receive(self, max_bytes: int = 65536) -> bytes:
        if not self._buf:
            chunk = await self._recv.receive()
            self._buf.extend(chunk)
        out = bytes(self._buf[:max_bytes])
        del self._buf[:max_bytes]
        return out

    async def aclose(self) -> None:
        await self._recv.aclose()


def _pipe_pair() -> tuple[
    tuple[ByteReceiveStream, ByteSendStream],
    tuple[ByteReceiveStream, ByteSendStream],
]:
    """Create connected (client_reader, client_writer) and (server_reader, server_writer)."""
    c2s_send, c2s_recv = anyio.create_memory_object_stream[bytes](256)
    s2c_send, s2c_recv = anyio.create_memory_object_stream[bytes](256)
    return (
        (_MemByteReader(s2c_recv), _MemByteWriter(c2s_send)),
        (_MemByteReader(c2s_recv), _MemByteWriter(s2c_send)),
    )


class _FakeV2Agent(V2Agent):
    """Minimal spec-compliant ACP v2 agent for in-memory roundtrip tests."""

    def __init__(self, conn: V2AgentSideConnection) -> None:
        self.conn = conn
        self.mode = "ask"
        self.closed_sessions: list[str] = []
        self.cancelled_sessions: list[str] = []
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._cancel_event: asyncio.Event | None = None

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def _config_options(self) -> list[SelectSessionConfigOption]:
        return [
            SelectSessionConfigOption(
                config_id="mode",
                name="Mode",
                category="mode",
                current_value=self.mode,
                options=[
                    SessionConfigSelectOption(value="ask", name="Ask"),
                    SessionConfigSelectOption(value="code", name="Code"),
                ],
            ),
            SelectSessionConfigOption(
                config_id="model",
                name="Model",
                category="model",
                current_value="v2-model",
                options=[SessionConfigSelectOption(value="v2-model", name="V2 Model")],
            ),
        ]

    async def initialize(self, params: InitializeRequest) -> InitializeResponse:
        assert params.protocol_version == 2
        return InitializeResponse(
            protocol_version=2,
            info=Implementation(name="fake-v2", version="2.0.0"),
            capabilities=AgentCapabilities(
                session=SessionCapabilities(fork=SessionForkCapabilities()),
                auth=AgentAuthCapabilities(status=AuthStatusCapabilities()),
            ),
        )

    async def auth_status(self, params: AuthStatusRequest) -> AuthStatusResponse:
        return AuthStatusResponse(
            state="authenticated",
            accounts=[AuthAccount(label="V2 Account", active=True, email="v2@example.com")],
        )

    async def new_session(self, params: NewSessionRequest) -> NewSessionResponse:
        return NewSessionResponse(
            session_id="v2-sess-1",
            config_options=self._config_options(),
            available_commands=[Command(name="ping", description="Ping command")],
        )

    async def list_sessions(self, params: ListSessionsRequest) -> ListSessionsResponse:
        return ListSessionsResponse(
            sessions=[SessionInfo(session_id="v2-sess-1", cwd="/tmp", title="Main V2")]
        )

    async def fork_session(self, params: ForkSessionRequest) -> ForkSessionResponse:
        return ForkSessionResponse(
            session_id="v2-sess-fork",
            config_options=self._config_options(),
        )

    async def close_session(self, params: CloseSessionRequest) -> CloseSessionResponse:
        self.closed_sessions.append(params.session_id)
        return CloseSessionResponse()

    async def set_session_config_option(
        self, params: SetSessionConfigOptionRequest
    ) -> SetSessionConfigOptionResponse:
        if isinstance(params, SetConfigOptionIdRequest) and params.config_id == "mode":
            self.mode = params.value
        return SetSessionConfigOptionResponse(config_options=self._config_options())

    async def resume_session(self, params: ResumeSessionRequest) -> ResumeSessionResponse:
        if is_set(params.replay_from) and isinstance(params.replay_from, ReplayFromStart):
            await self.conn.session_update(
                UpdateSessionNotification(
                    session_id=params.session_id,
                    update=UserMessageChunk(message_id="u1", content=TextContent(text="Old ask")),
                )
            )
            await self.conn.session_update(
                UpdateSessionNotification(
                    session_id=params.session_id,
                    update=AgentMessageChunk(
                        message_id="a1", content=TextContent(text="Old reply")
                    ),
                )
            )
            await self.conn.session_update(
                UpdateSessionNotification(session_id=params.session_id, update=ReplayComplete())
            )
        await self.conn.session_update(
            UpdateSessionNotification(session_id=params.session_id, update=IdleStateSessionUpdate())
        )
        return ResumeSessionResponse(config_options=self._config_options())

    async def prompt(self, params: PromptRequest) -> PromptResponse:
        text = "".join(b.text for b in params.prompt if isinstance(b, TextContent))
        if text == "fail":
            self._spawn(self._run_error_turn(params.session_id))
        elif text == "wait-cancel":
            self._cancel_event = asyncio.Event()
            self._spawn(self._run_cancellable_turn(params.session_id, self._cancel_event))
        else:
            self._spawn(self._run_normal_turn(params.session_id, text))
        return PromptResponse(message_id="user-msg-1")

    async def cancel(self, params: CancelSessionNotification) -> None:
        self.cancelled_sessions.append(params.session_id)
        if self._cancel_event is not None:
            self._cancel_event.set()

    async def _run_normal_turn(self, session_id: str, text: str) -> None:
        await self.conn.session_update(
            UpdateSessionNotification(session_id=session_id, update=RunningStateSessionUpdate())
        )
        # Tool call upsert + content chunk + requires_action permission + completion
        await self.conn.session_update(
            UpdateSessionNotification(
                session_id=session_id,
                update=ToolCallSessionUpdate(
                    tool_call_id="tc-1",
                    name="run_cmd",
                    title="Run echo",
                    kind="execute",
                    status="in_progress",
                    raw_input={"cmd": "echo ok"},
                ),
            )
        )
        await self.conn.session_update(
            UpdateSessionNotification(
                session_id=session_id,
                update=ToolCallContentChunk(
                    tool_call_id="tc-1", content=Content(content=TextContent(text="ok\n"))
                ),
            )
        )
        await self.conn.session_update(
            UpdateSessionNotification(
                session_id=session_id, update=RequiresActionStateSessionUpdate()
            )
        )
        perm = await self.conn.request_permission(
            RequestPermissionRequest(
                session_id=session_id,
                title="Allow command?",
                subject=CommandPermissionSubject(
                    command="echo ok", cwd="/tmp", tool_call_id="tc-1"
                ),
                options=[PermissionOption(option_id="allow", name="Allow", kind="allow_once")],
            )
        )
        assert isinstance(perm.outcome, SelectedPermissionOutcome)
        assert perm.outcome.option_id == "allow"
        await self.conn.session_update(
            UpdateSessionNotification(session_id=session_id, update=RunningStateSessionUpdate())
        )
        await self.conn.session_update(
            UpdateSessionNotification(
                session_id=session_id,
                update=ToolCallSessionUpdate(
                    tool_call_id="tc-1", status="completed", raw_output="ok"
                ),
            )
        )
        await self.conn.session_update(
            UpdateSessionNotification(
                session_id=session_id,
                update=AgentMessageChunk(
                    message_id="a-1", content=TextContent(text=f"V2 reply: {text}")
                ),
            )
        )
        await self.conn.session_update(
            UpdateSessionNotification(
                session_id=session_id,
                update=IdleStateSessionUpdate(
                    stop_reason="end_turn",
                    usage=Usage(total_tokens=30, input_tokens=10, output_tokens=20),
                ),
            )
        )

    async def _run_error_turn(self, session_id: str) -> None:
        await self.conn.session_update(
            UpdateSessionNotification(session_id=session_id, update=RunningStateSessionUpdate())
        )
        await self.conn.session_update(
            UpdateSessionNotification(
                session_id=session_id,
                update=IdleStateSessionUpdate(
                    stop_reason="error",
                    error=Error(code=-32000, message="backend exploded"),
                ),
            )
        )

    async def _run_cancellable_turn(self, session_id: str, cancel_event: asyncio.Event) -> None:
        await self.conn.session_update(
            UpdateSessionNotification(session_id=session_id, update=RunningStateSessionUpdate())
        )
        await self.conn.session_update(
            UpdateSessionNotification(
                session_id=session_id,
                update=AgentMessageChunk(message_id="a-c", content=TextContent(text="partial")),
            )
        )
        await cancel_event.wait()
        await self.conn.session_update(
            UpdateSessionNotification(
                session_id=session_id,
                update=IdleStateSessionUpdate(stop_reason="cancelled"),
            )
        )


async def test_acp_agent_drives_native_v2_agent_turns() -> None:
    """ACPAgent talks natively to an ACP v2 agent: turns, tools, permissions, errors."""
    (c_reader, c_writer), (s_reader, s_writer) = _pipe_pair()
    server_agent: _FakeV2Agent | None = None

    def make_server(conn: V2AgentSideConnection) -> _FakeV2Agent:
        nonlocal server_agent
        server_agent = _FakeV2Agent(conn)
        return server_agent

    server_conn = V2AgentSideConnection(make_server, s_writer, s_reader)
    provider = MockInputProvider(tool_confirmation=Approve())
    agent = ACPAgent(command="true", name="v2_client", cwd="/tmp", input_provider=provider)
    try:
        await agent._initialize(c_reader, c_writer)
        await agent._create_session()
        assert server_agent is not None
        assert agent._agent_info is not None
        assert agent._agent_info.name == "fake-v2"
        assert agent.model_name == "v2-model"
        assert agent.is_backend_command("ping")

        # Normal turn with tool call patch, content chunk, requires_action permission, and usage
        events = [e async for e in agent.run_stream("hello")]
        starts = [e for e in events if isinstance(e, ToolCallStartEvent)]
        progresses = [e for e in events if isinstance(e, ToolCallProgressEvent)]
        completes = [e for e in events if isinstance(e, ToolCallCompleteEvent)]
        final = [e for e in events if isinstance(e, StreamCompleteEvent)]
        assert len(starts) == 1
        assert starts[0].tool_name == "run_cmd"
        assert len(progresses) == 1
        assert len(completes) == 1
        assert completes[0].tool_name == "run_cmd"
        assert completes[0].tool_input == {"cmd": "echo ok"}
        assert completes[0].tool_result == "ok"
        assert len(final) == 1
        assert final[0].message.content == "V2 reply: hello"
        assert final[0].message.usage.input_tokens == 10
        assert final[0].message.usage.output_tokens == 20
        assert len(provider.calls) == 1

        # Error turn via idle state_update with stopReason="error"
        err_events = [e async for e in agent.run_stream("fail")]
        run_errors = [e for e in err_events if isinstance(e, RunErrorEvent)]
        err_complete = [e for e in err_events if isinstance(e, StreamCompleteEvent)]
        assert len(run_errors) == 1
        assert run_errors[0].message == "backend exploded"
        assert err_complete[0].message.finish_reason == "error"
    finally:
        await agent._cleanup()
        await server_conn.close()


async def test_acp_agent_drives_native_v2_agent_session_lifecycle() -> None:
    """ACPAgent v2 session lifecycle: auth, fork, mode, list, resume+replay, close."""
    (c_reader, c_writer), (s_reader, s_writer) = _pipe_pair()
    server_agent: _FakeV2Agent | None = None

    def make_server(conn: V2AgentSideConnection) -> _FakeV2Agent:
        nonlocal server_agent
        server_agent = _FakeV2Agent(conn)
        return server_agent

    server_conn = V2AgentSideConnection(make_server, s_writer, s_reader)
    provider = MockInputProvider(tool_confirmation=Approve())
    agent = ACPAgent(command="true", name="v2_client", cwd="/tmp", input_provider=provider)
    try:
        await agent._initialize(c_reader, c_writer)
        await agent._create_session()
        assert server_agent is not None

        # Auth status
        auth = await agent.get_auth_status()
        assert auth.state == "authenticated"
        assert auth.accounts[0].email == "v2@example.com"

        # Ephemeral fork (store_history=False) closes forked session afterward
        fork_res = await agent.run("ephemeral", store_history=False)
        assert fork_res.content == "V2 reply: ephemeral"
        assert "v2-sess-fork" in server_agent.closed_sessions

        # Set mode via v2 config option
        await agent.set_mode("code", category_id="mode")
        assert server_agent.mode == "code"

        # List sessions
        listed = await agent.list_sessions()
        assert [s.session_id for s in listed] == ["v2-sess-1"]

        # Resume session with replay_from=ReplayFromStart() until replay_complete
        restored = await agent.load_session("v2-sess-1")
        assert restored is not None
        assert [m.content for m in agent.conversation.chat_messages] == ["Old ask", "Old reply"]

        # Close session
        await agent.close_session("v2-sess-1")
        assert "v2-sess-1" in server_agent.closed_sessions
    finally:
        await agent._cleanup()
        await server_conn.close()


class _FakeV1Agent(V1Agent):
    """Minimal ACP v1-only agent driven by ACPAgent through aclientp.v1_compat."""

    def __init__(self, conn: V1AgentSideConnection) -> None:
        self.conn = conn
        self.current_mode = "ask"
        self.current_model = "v1-default"

    async def initialize(self, params: Any) -> V1InitializeResponse:
        return V1InitializeResponse(
            protocol_version=1,
            agent_info=V1Implementation(name="fake-v1", version="1.0.0"),
            agent_capabilities=V1AgentCapabilities(
                load_session=True,
                session_capabilities=V1SessionCapabilities(),
            ),
        )

    def _v1_config_options(self) -> list[V1SelectSessionConfigOption]:
        return [
            V1SelectSessionConfigOption(
                id="model",
                name="Model",
                category="model",
                current_value=self.current_model,
                options=[
                    V1SessionConfigSelectOption(value="v1-default", name="V1 Default"),
                    V1SessionConfigSelectOption(value="v1-pro", name="V1 Pro"),
                ],
            )
        ]

    async def new_session(self, params: Any) -> V1NewSessionResponse:
        return V1NewSessionResponse(
            session_id="v1-sess-1",
            modes=V1SessionModeState(
                current_mode_id=self.current_mode,
                available_modes=[
                    V1SessionMode(id="ask", name="Ask"),
                    V1SessionMode(id="code", name="Code"),
                ],
            ),
            config_options=self._v1_config_options(),
        )

    async def set_session_mode(self, params: Any) -> V1SetSessionModeResponse:
        self.current_mode = params.mode_id
        return V1SetSessionModeResponse()

    async def set_session_config_option(self, params: Any) -> V1SetSessionConfigOptionResponse:
        if params.config_id == "model":
            self.current_model = params.value
        return V1SetSessionConfigOptionResponse(config_options=self._v1_config_options())

    async def load_session(self, params: Any) -> V1LoadSessionResponse:
        await self.conn.session_update(
            V1SessionNotification(
                session_id=params.session_id, update=V1UserMessageChunk.text("V1 user")
            )
        )
        await self.conn.session_update(
            V1SessionNotification(
                session_id=params.session_id, update=V1AgentMessageChunk.text("V1 assistant")
            )
        )
        return V1LoadSessionResponse(
            modes=V1SessionModeState(
                current_mode_id=self.current_mode,
                available_modes=[V1SessionMode(id="ask", name="Ask")],
            )
        )

    async def prompt(self, params: Any) -> V1PromptResponse:
        sid = params.session_id
        await self.conn.session_update(
            V1SessionNotification(
                session_id=sid,
                update=V1AgentPlanUpdate(
                    entries=[V1PlanEntry(content="Do work", priority="high", status="in_progress")]
                ),
            )
        )
        await self.conn.session_update(
            V1SessionNotification(
                session_id=sid,
                update=V1ToolCallStart(
                    tool_call_id="v1-tc",
                    title="read_file",
                    kind="read",
                    raw_input={"path": "/tmp/a"},
                ),
            )
        )
        perm = await self.conn.request_permission(
            V1RequestPermissionRequest(
                session_id=sid,
                tool_call=V1ToolCallUpdate(tool_call_id="v1-tc", title="read_file"),
                options=[V1PermissionOption(option_id="yes", name="Yes", kind="allow_once")],
            )
        )
        assert isinstance(perm.outcome, V1AllowedOutcome)
        assert perm.outcome.option_id == "yes"
        await self.conn.session_update(
            V1SessionNotification(
                session_id=sid,
                update=V1ToolCallProgress(
                    tool_call_id="v1-tc", status="completed", raw_output="file-data"
                ),
            )
        )
        await self.conn.session_update(
            V1SessionNotification(session_id=sid, update=V1AgentMessageChunk.text("Hello from v1!"))
        )
        return V1PromptResponse(stop_reason="end_turn")


async def test_acp_agent_drives_v1_agent_through_compat_layer() -> None:
    """ACPAgent (v2 client) transparently drives a v1-only ACP agent via wrap_v1_compat."""
    (c_reader, c_writer), (s_reader, s_writer) = _pipe_pair()
    v1_server: _FakeV1Agent | None = None

    def make_v1(conn: V1AgentSideConnection) -> _FakeV1Agent:
        nonlocal v1_server
        v1_server = _FakeV1Agent(conn)
        return v1_server

    server_conn = V1AgentSideConnection(make_v1, s_writer, s_reader)
    provider = MockInputProvider(tool_confirmation=Approve())
    agent = ACPAgent(command="true", name="v1_compat_client", cwd="/tmp", input_provider=provider)
    try:
        await agent._initialize(c_reader, c_writer)
        await agent._create_session()
        assert v1_server is not None
        assert agent._agent_info is not None
        assert agent._agent_info.name == "fake-v1"
        assert agent.model_name == "v1-default"

        # Legacy v1 modes and models are exposed as v2 config options and settable
        modes = await agent.get_modes()
        assert {m.category for m in modes} >= {"mode", "model"}
        await agent.set_mode("code", category_id="mode")
        assert v1_server.current_mode == "code"
        await agent.set_model("v1-pro")
        assert v1_server.current_model == "v1-pro"

        # Prompt roundtrip: plan, tool call, v1 permission, message chunk, synthesized idle
        events = [e async for e in agent.run_stream("hi v1")]
        assert any(isinstance(e, PlanUpdateEvent) for e in events)
        starts = [e for e in events if isinstance(e, ToolCallStartEvent)]
        completes = [e for e in events if isinstance(e, ToolCallCompleteEvent)]
        finals = [e for e in events if isinstance(e, StreamCompleteEvent)]
        assert len(starts) == 1
        assert len(completes) == 1
        assert completes[0].tool_name == "read_file"
        assert completes[0].tool_input == {"path": "/tmp/a"}
        assert completes[0].tool_result == "file-data"
        assert finals[0].message.content == "Hello from v1!"
        assert len(provider.calls) == 1

        # v1 session/load via v2 session/resume with ReplayFromStart
        loaded = await agent.load_session("v1-sess-1")
        assert loaded is not None
        assert [m.content for m in agent.conversation.chat_messages] == [
            "V1 user",
            "V1 assistant",
        ]
    finally:
        await agent._cleanup()
        await server_conn.close()


def test_server_permission_translation_roundtrip() -> None:
    """Server translates nested ACPAgent v2 permission requests to v1 and responses back."""
    v2_req = RequestPermissionRequest(
        session_id="child-sess",
        title="Approve edit",
        subject=ToolCallPermissionSubject(
            tool_call=ToolCallUpdate(
                tool_call_id="tc-9",
                name="edit_file",
                title="Edit main.py",
                kind="edit",
                raw_input={"path": "/a.py"},
            )
        ),
        options=[
            PermissionOption(option_id="allow", name="Allow", kind="allow_once"),
            PermissionOption(option_id="deny", name="Deny", kind="reject_once"),
        ],
    )
    v1_req = _v2_to_v1_permission_request(v2_req, "parent-sess")
    assert v1_req.session_id == "parent-sess"
    assert v1_req.tool_call.tool_call_id == "tc-9"
    assert v1_req.tool_call.title == "Edit main.py"
    assert v1_req.tool_call.kind == "edit"
    assert v1_req.tool_call.raw_input == {"path": "/a.py"}
    assert [o.option_id for o in v1_req.options] == ["allow", "deny"]

    cmd_req = RequestPermissionRequest(
        session_id="child-sess",
        title="Run bash",
        subject=CommandPermissionSubject(command="ls -la", cwd="/tmp", tool_call_id="tc-cmd"),
        options=[PermissionOption(option_id="ok", name="OK", kind="allow_once")],
    )
    v1_cmd = _v2_to_v1_permission_request(cmd_req, "parent-sess")
    assert v1_cmd.tool_call.tool_call_id == "tc-cmd"
    assert v1_cmd.tool_call.kind == "execute"
    assert v1_cmd.tool_call.raw_input == {"command": "ls -la", "cwd": "/tmp"}

    v2_allowed = _v1_to_v2_permission_response(
        V1RequestPermissionResponse(outcome=V1AllowedOutcome(option_id="allow"))
    )
    assert isinstance(v2_allowed.outcome, SelectedPermissionOutcome)
    assert v2_allowed.outcome.option_id == "allow"

    v2_denied = _v1_to_v2_permission_response(
        V1RequestPermissionResponse(outcome=V1DeniedOutcome())
    )
    assert v2_denied.outcome.outcome == "cancelled"
