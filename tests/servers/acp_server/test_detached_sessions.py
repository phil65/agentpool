"""Detached sessions: sessions and running turns outlive the client connection.

See ``src/agentpool_server/acp_server/DETACHED_SESSIONS.md``. Each test serves several
connections from one ``ACPSessionManager`` (as ``ACPServer`` does): a client disconnects
mid-turn, another one attaches to the session later.
"""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from aclientp import RequestError
from aclientp.schema import v2
from aclientp.v2.agent import AgentSideConnection
from aclientp.v2.client import Client, ClientSideConnection
import anyio
from pydantic import MISSING
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
import pytest

from agentpool import Agent, AgentPool, AgentsManifest
from agentpool_config.storage import SQLStorageConfig, StorageConfig
from agentpool_server.acp_server import client_link
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent
from agentpool_server.acp_server.delivery import PendingPrompt, SessionDeliveryQueue
from agentpool_server.acp_server.session import SessionClosedError
from agentpool_server.acp_server.session_manager import ACPSessionManager
from tests.servers.acp_server.test_v2_delivery import _Reader, _user_texts, _Writer


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence

    from pydantic_ai import ModelMessage

    from agentpool_server.acp_server.session import ACPSession


TIMEOUT = 5.0
INVALID_REQUEST = -32600
REQUEST_CANCELLED = -32800


class _Client(Client):
    """Records updates and permission requests in one ordered log."""

    def __init__(self, *, answer_permissions: bool = True) -> None:
        self.log: list[v2.SessionUpdate | v2.RequestPermissionRequest] = []
        self.answer_permissions = answer_permissions
        self.asked = asyncio.Event()
        self.changed = asyncio.Event()

    async def session_update(self, params: v2.UpdateSessionNotification) -> None:
        self.log.append(params.update)
        self.changed.set()

    async def request_permission(
        self, params: v2.RequestPermissionRequest
    ) -> v2.RequestPermissionResponse:
        self.log.append(params)
        self.asked.set()
        self.changed.set()
        if not self.answer_permissions:
            await asyncio.Event().wait()  # The user never answers here
        allow = next(o for o in params.options if o.kind == "allow_once")
        return v2.RequestPermissionResponse(
            outcome=v2.SelectedPermissionOutcome(option_id=allow.option_id)
        )

    @property
    def updates(self) -> list[v2.SessionUpdate]:
        return [u for u in self.log if not isinstance(u, v2.RequestPermissionRequest)]

    def of[T](self, kind: type[T]) -> list[T]:
        return [u for u in self.log if isinstance(u, kind)]

    def index(self, predicate: Callable[[Any], bool]) -> int:
        return next(i for i, item in enumerate(self.log) if predicate(item))

    def text(self) -> str:
        return "".join(
            u.content.text
            for u in self.of(v2.AgentMessageChunk)
            if isinstance(u.content, v2.TextContent)
        )

    async def wait_for(self, predicate: Callable[[_Client], bool]) -> None:
        async with asyncio.timeout(TIMEOUT):
            while not predicate(self):
                self.changed.clear()
                await self.changed.wait()


async def _until(predicate: Callable[[], bool]) -> None:
    async with asyncio.timeout(TIMEOUT):
        while not predicate():
            await asyncio.sleep(0.01)


@dataclass
class _Server:
    agent: Agent[None, str]
    manager: ACPSessionManager

    @asynccontextmanager
    async def connect(
        self,
        client: _Client | None = None,
        *,
        capabilities: v2.ClientCapabilities | Any = MISSING,
    ) -> AsyncGenerator[tuple[ClientSideConnection, _Client]]:
        """A client connection; leaving the block disconnects it."""
        client = client or _Client()
        to_agent_send, to_agent_recv = anyio.create_memory_object_stream[bytes](500)
        to_client_send, to_client_recv = anyio.create_memory_object_stream[bytes](500)
        agent_conn = AgentSideConnection(
            lambda conn: AgentPoolACPAgent(
                conn, default_agent=self.agent, load_skills=False, sessions=self.manager
            ),
            _Writer(to_client_send),
            _Reader(to_agent_recv),
        )
        client_conn = ClientSideConnection(client, _Writer(to_agent_send), _Reader(to_client_recv))
        await client_conn.initialize(
            v2.InitializeRequest(
                protocol_version=2,
                info=v2.Implementation(name="t", version="1"),
                capabilities=capabilities,
            )
        )
        try:
            yield client_conn, client
        finally:
            await client_conn.close()
            await agent_conn.close()

    def session(self, session_id: str) -> ACPSession:
        session = self.manager.get_session(session_id)
        assert session is not None
        return session

    async def detached(self, session_id: str) -> ACPSession:
        """The session, once its connection's disconnect has been noticed."""
        session = self.session(session_id)
        await _until(lambda: session.acp_agent is None)
        return session


@asynccontextmanager
async def _server(
    model: FunctionModel,
    tools: Sequence[Callable[..., Any]] = (),
    *,
    tool_confirmation_mode: Any = "never",
    idle_timeout: float = 1800,
    request_timeout: float = 86400,
) -> AsyncGenerator[_Server]:
    storage = StorageConfig(providers=[SQLStorageConfig(url="sqlite+aiosqlite:///:memory:")])
    async with AgentPool(AgentsManifest(storage=storage)) as pool:
        agent = Agent(
            name="a",
            model=model,
            tools=list(tools),
            tool_confirmation_mode=tool_confirmation_mode,
            agent_pool=pool,
        )
        pool.register("a", agent)
        manager = ACPSessionManager(
            pool, idle_timeout=idle_timeout, request_timeout=request_timeout
        )
        try:
            yield _Server(agent, manager)
        finally:
            await manager.__aexit__(None, None, None)


def _prompt(
    session_id: str,
    text: str,
    *,
    delivery: v2.PromptDelivery | Any = MISSING,
    idempotency_key: str | Any = MISSING,
) -> v2.PromptRequest:
    return v2.PromptRequest(
        session_id=session_id,
        prompt=[v2.TextContent(text=text)],
        delivery=delivery,
        idempotency_key=idempotency_key,
    )


def _resume(session_id: str, cwd: str, *, replay: bool = True) -> v2.ResumeSessionRequest:
    return v2.ResumeSessionRequest(
        session_id=session_id,
        cwd=cwd,
        replay_from=v2.ReplayFromStart() if replay else MISSING,
    )


def _user_text(update: v2.UserMessage | v2.UserMessageChunk) -> str:
    match update:
        case v2.UserMessageChunk(content=v2.TextContent(text=text)):
            return text
        case v2.UserMessage(content=list() as blocks):
            return "".join(b.text for b in blocks if isinstance(b, v2.TextContent))
        case _:
            return ""


def _user_texts_of(client: _Client) -> list[str]:
    """The user messages the client saw, live (``user_message``) or replayed (chunks)."""
    return [
        _user_text(u) for u in client.log if isinstance(u, v2.UserMessage | v2.UserMessageChunk)
    ]


def _is_user(text: str) -> Callable[[Any], bool]:
    return lambda u: isinstance(u, v2.UserMessage | v2.UserMessageChunk) and _user_text(u) == text


def _is_chunk(text: str) -> Callable[[Any], bool]:
    return lambda u: (
        isinstance(u, v2.AgentMessageChunk)
        and isinstance(u.content, v2.TextContent)
        and text in u.content.text
    )


def _is_state(kind: type[Any]) -> Callable[[Any], bool]:
    return lambda u: isinstance(u, kind)


class _Gated:
    """A model whose first turn answers in two parts with a gate in between."""

    def __init__(self, *, turns_before: int = 0) -> None:
        self.calls: list[list[str]] = []
        self.first_part_sent = asyncio.Event()
        self.gate = asyncio.Event()
        self.turns_before = turns_before
        """Turns answered at once before the gated one."""

    async def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        self.calls.append(_user_texts([messages[-1]]))
        if len(self.calls) != self.turns_before + 1:
            yield f"reply {len(self.calls)}"
            return
        yield "first part. "
        self.first_part_sent.set()
        await self.gate.wait()
        yield "second part."


# --- Disconnect mid-turn -------------------------------------------------------------


async def test_turn_finishes_after_disconnect_and_resume_replays_it(tmp_path: Any) -> None:
    model = _Gated()
    async with _server(FunctionModel(stream_function=model)) as server:
        async with server.connect() as (conn, _):
            sid = (await conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
            await conn.prompt(_prompt(sid, "hello"))
            await asyncio.wait_for(model.first_part_sent.wait(), TIMEOUT)
        session = await server.detached(sid)
        assert session.delivery.turn_running  # Not cancelled with the connection
        model.gate.set()
        await _until(lambda: not session.delivery.turn_running)

        async with server.connect() as (conn, client):
            await conn.resume_session(_resume(sid, str(tmp_path)))
            await client.wait_for(lambda c: bool(c.of(v2.IdleStateSessionUpdate)))

    assert _user_texts_of(client) == ["hello"]
    assert client.text() == "first part. second part."
    replayed = client.index(_is_state(v2.ReplayComplete))
    assert client.index(_is_chunk("second part.")) < replayed
    assert client.index(_is_state(v2.IdleStateSessionUpdate)) > replayed  # Current state
    assert not client.of(v2.RunningStateSessionUpdate)


async def test_resume_mid_turn_gets_history_buffer_state_then_live_updates(
    tmp_path: Any,
) -> None:
    model = _Gated(turns_before=1)
    async with _server(FunctionModel(stream_function=model)) as server:
        async with server.connect() as (conn, first):
            sid = (await conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
            await conn.prompt(_prompt(sid, "one"))
            await first.wait_for(lambda c: bool(c.of(v2.IdleStateSessionUpdate)))
            await conn.prompt(_prompt(sid, "two"))
            await asyncio.wait_for(model.first_part_sent.wait(), TIMEOUT)
        await server.detached(sid)

        async with server.connect() as (conn, client):
            await conn.resume_session(_resume(sid, str(tmp_path)))
            await client.wait_for(lambda c: bool(c.of(v2.RunningStateSessionUpdate)))
            model.gate.set()
            await client.wait_for(lambda c: bool(c.of(v2.IdleStateSessionUpdate)))

    # History (turn one), the running turn so far, replay_complete, running, live, idle
    assert _user_texts_of(client) == ["one", "two"]
    order = [
        client.index(_is_user("one")),
        client.index(_is_chunk("reply 1")),
        client.index(_is_user("two")),
        client.index(_is_chunk("first part.")),
        client.index(_is_state(v2.ReplayComplete)),
        client.index(_is_state(v2.RunningStateSessionUpdate)),
        client.index(_is_chunk("second part.")),
        client.index(_is_state(v2.IdleStateSessionUpdate)),
    ]
    assert order == sorted(order)
    assert client.text() == "reply 1first part. second part."
    [idle] = client.of(v2.IdleStateSessionUpdate)
    assert idle.stop_reason == "end_turn"


async def test_resume_mid_turn_without_replay_gets_state_and_live_updates(
    tmp_path: Any,
) -> None:
    model = _Gated()
    async with _server(FunctionModel(stream_function=model)) as server:
        async with server.connect() as (conn, _):
            sid = (await conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
            await conn.prompt(_prompt(sid, "hello"))
            await asyncio.wait_for(model.first_part_sent.wait(), TIMEOUT)
        await server.detached(sid)

        async with server.connect() as (conn, client):
            await conn.resume_session(_resume(sid, str(tmp_path), replay=False))
            model.gate.set()
            await client.wait_for(lambda c: bool(c.of(v2.IdleStateSessionUpdate)))

    assert isinstance(client.log[0], v2.RunningStateSessionUpdate)
    assert not client.of(v2.UserMessage)
    assert not client.of(v2.ReplayComplete)
    assert client.text() == "second part."


class _SlowHandler:
    """A connection whose first update (the history replay's) waits until released."""

    closed = False
    client_capabilities = v2.ClientCapabilities()
    client_info = None

    def __init__(self) -> None:
        self.sent: list[v2.SessionUpdate] = []
        self.replaying = asyncio.Event()
        self.release = asyncio.Event()

    async def send_update(self, session_id: str, update: v2.SessionUpdate) -> None:
        if not self.sent and not self.release.is_set():
            self.replaying.set()
            await self.release.wait()
        self.sent.append(update)


async def test_a_turn_ending_during_a_slow_replay_is_replayed_once(tmp_path: Any) -> None:
    """The turn ends while the history is sent, without sending anything itself.

    Its messages join the history (beyond the mark) and its buffer is cleared: the
    replay must still contain it once, from the buffer taken with the history.
    """
    model = _Gated()
    async with _server(FunctionModel(stream_function=model)) as server:
        model.gate.set()
        async with server.connect() as (conn, client):
            sid = (await conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
            await conn.prompt(_prompt(sid, "one"))
            await client.wait_for(lambda c: bool(c.of(v2.IdleStateSessionUpdate)))
        session = await server.detached(sid)
        history = await session.history()
        # Turn "two" runs: the history is at the mark, the buffer has its updates
        session.turn_buffer.start()
        session.turn_buffer.history_mark = len(history.chat_messages)
        two = v2.UserMessage(message_id="m2", content=[v2.TextContent(text="two")])
        session.turn_buffer.add(v2.UpdateSessionNotification(session_id=sid, update=two))

        handler = _SlowHandler()
        attaching = asyncio.create_task(session.attach(handler, replay=True))  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        await asyncio.wait_for(handler.replaying.wait(), TIMEOUT)
        # Turn "two" ends meanwhile: its messages join the history, its buffer goes
        history.chat_messages.extend(list(history.chat_messages))
        session.turn_buffer.stop()
        handler.release.set()
        await asyncio.wait_for(attaching, TIMEOUT)

    users = [
        _user_text(u) for u in handler.sent if isinstance(u, v2.UserMessage | v2.UserMessageChunk)
    ]
    assert users == ["one", "two"]
    assert isinstance(handler.sent[-1], v2.IdleStateSessionUpdate | v2.RunningStateSessionUpdate)


# --- Idle timeout ----------------------------------------------------------------------


async def test_idle_timeout_closes_a_detached_session_but_not_its_running_turn(
    tmp_path: Any,
) -> None:
    model = _Gated()
    async with _server(FunctionModel(stream_function=model), idle_timeout=0.05) as server:
        async with server.connect() as (conn, _):
            sid = (await conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
            await conn.prompt(_prompt(sid, "hello"))
            await asyncio.wait_for(model.first_part_sent.wait(), TIMEOUT)
        await server.detached(sid)
        await asyncio.sleep(0.2)
        assert server.manager.get_session(sid) is not None  # Its turn holds it open

        model.gate.set()
        await _until(lambda: server.manager.get_session(sid) is None)
        assert await server.manager.storage.load_session(sid) is not None  # Resumable

        async with server.connect() as (conn, client):
            await conn.resume_session(_resume(sid, str(tmp_path)))
    assert client.text() == "first part. second part."


async def test_an_attached_session_does_not_time_out(tmp_path: Any) -> None:
    model = _Gated()
    async with _server(FunctionModel(stream_function=model), idle_timeout=0.05) as server:
        async with server.connect() as (conn, _):
            sid = (await conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
            await asyncio.sleep(0.2)
            assert server.manager.get_session(sid) is not None
        await _until(lambda: server.manager.get_session(sid) is None)


# --- Takeover --------------------------------------------------------------------------


async def test_resume_from_a_second_connection_takes_the_session_over(tmp_path: Any) -> None:
    model = _Gated(turns_before=1)
    async with (
        _server(FunctionModel(stream_function=model)) as server,
        server.connect() as (first_conn, first),
    ):
        sid = (await first_conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
        async with server.connect() as (conn, client):
            await conn.resume_session(_resume(sid, str(tmp_path)))
            seen_by_first = len(first.log)
            await conn.prompt(_prompt(sid, "one"))
            await client.wait_for(lambda c: len(c.of(v2.IdleStateSessionUpdate)) == 2)
            assert client.text() == "reply 1"
            assert len(first.log) == seen_by_first  # Gets nothing further
            with pytest.raises(RequestError) as refused:
                await first_conn.prompt(_prompt(sid, "mine?"))
            assert refused.value.code == INVALID_REQUEST
            assert server.session(sid).acp_agent is not None
        # The new holder went away: the session is detached, not the first connection's
        await server.detached(sid)


# --- Requests waiting for the user -----------------------------------------------------


def _tool_model(gate: asyncio.Event | None = None) -> Callable[..., AsyncIterator[Any]]:
    calls: list[int] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        calls.append(1)
        if len(calls) == 1:
            if gate is not None:
                await gate.wait()
            yield {0: DeltaToolCall(name="gated_tool", json_args="{}", tool_call_id="c1")}
        else:
            yield "finished"

    return model


async def test_permission_raised_while_detached_is_sent_on_attach(tmp_path: Any) -> None:
    ran: list[str] = []
    gate = asyncio.Event()

    async def gated_tool() -> str:
        """Tool needing approval."""
        ran.append("ran")
        return "done"

    async with _server(
        FunctionModel(stream_function=_tool_model(gate)),
        tools=[gated_tool],
        tool_confirmation_mode="always",
    ) as server:
        async with server.connect() as (conn, _):
            sid = (await conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
            await conn.prompt(_prompt(sid, "run it"))
        session = await server.detached(sid)
        gate.set()
        await _until(lambda: session.requires_action)  # Asked while nobody is attached
        await asyncio.sleep(0.05)
        assert not ran

        async with server.connect() as (conn, client):
            await conn.resume_session(_resume(sid, str(tmp_path), replay=False))
            await client.wait_for(lambda c: bool(c.of(v2.IdleStateSessionUpdate)))

    assert ran == ["ran"]
    state = client.index(_is_state(v2.RequiresActionStateSessionUpdate))
    asked = client.index(_is_state(v2.RequestPermissionRequest))
    assert state < asked  # The client sees requires_action first
    assert [r.session_id for r in client.of(v2.RequestPermissionRequest)] == [sid]
    [idle] = client.of(v2.IdleStateSessionUpdate)
    assert idle.stop_reason == "end_turn"


async def test_permission_pending_on_disconnect_is_asked_again_on_attach(
    tmp_path: Any,
) -> None:
    ran: list[str] = []

    async def gated_tool() -> str:
        """Tool needing approval."""
        ran.append("ran")
        return "done"

    async with _server(
        FunctionModel(stream_function=_tool_model()),
        tools=[gated_tool],
        tool_confirmation_mode="always",
    ) as server:
        async with server.connect(_Client(answer_permissions=False)) as (conn, first):
            sid = (await conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
            await conn.prompt(_prompt(sid, "run it"))
            await asyncio.wait_for(first.asked.wait(), TIMEOUT)
        await server.detached(sid)

        async with server.connect() as (conn, client):
            await conn.resume_session(_resume(sid, str(tmp_path), replay=False))
            await client.wait_for(lambda c: bool(c.of(v2.IdleStateSessionUpdate)))

    assert ran == ["ran"]
    assert len(client.of(v2.RequestPermissionRequest)) == 1


async def test_an_unanswered_permission_is_refused_after_the_timeout(tmp_path: Any) -> None:
    ran: list[str] = []

    async def gated_tool() -> str:
        """Tool needing approval."""
        ran.append("ran")
        return "done"

    async with _server(
        FunctionModel(stream_function=_tool_model()),
        tools=[gated_tool],
        tool_confirmation_mode="always",
        request_timeout=0.05,
    ) as server:
        async with server.connect(_Client(answer_permissions=False)) as (conn, first):
            sid = (await conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
            await conn.prompt(_prompt(sid, "run it"))
            await asyncio.wait_for(first.asked.wait(), TIMEOUT)
            await asyncio.sleep(0.2)  # No timeout while a connection is attached
            assert server.session(sid).requires_action
        session = await server.detached(sid)
        await _until(lambda: not session.delivery.turn_running)  # Refused: the turn went on
        assert not ran

        async with server.connect() as (conn, client):
            await conn.resume_session(_resume(sid, str(tmp_path)))
    assert "finished" in client.text()  # The model went on after the refusal


# --- Prompts ---------------------------------------------------------------------------


async def test_prompt_retried_after_reconnecting_is_inserted_once(tmp_path: Any) -> None:
    model = _Gated()
    async with _server(FunctionModel(stream_function=model)) as server:
        async with server.connect() as (conn, _):
            sid = (await conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
            await conn.prompt(_prompt(sid, "one"))
            await asyncio.wait_for(model.first_part_sent.wait(), TIMEOUT)
            queued = asyncio.create_task(
                conn.prompt(_prompt(sid, "two", delivery="queue", idempotency_key="k2"))
            )
            await _until(lambda: bool(server.session(sid).delivery.waiting_queue))
        with pytest.raises(ConnectionError):  # Never answered on the first connection
            await queued
        await server.detached(sid)

        async with server.connect() as (conn, client):
            await conn.resume_session(_resume(sid, str(tmp_path), replay=False))
            retry = asyncio.create_task(
                conn.prompt(_prompt(sid, "two", delivery="queue", idempotency_key="k2"))
            )
            await asyncio.sleep(0.05)
            assert not retry.done()  # Waits for the queued attempt, doesn't queue another
            model.gate.set()
            answer = await asyncio.wait_for(retry, TIMEOUT)
            await client.wait_for(lambda c: len(c.of(v2.IdleStateSessionUpdate)) == 2)
            again = await conn.prompt(_prompt(sid, "two", idempotency_key="k2"))

    assert model.calls == [["one"], ["two"]]
    [inserted] = [u for u in client.of(v2.UserMessage) if _user_text(u) == "two"]
    assert inserted.message_id == answer.message_id == again.message_id


async def test_queued_prompts_of_a_detached_session_run_after_its_turn(tmp_path: Any) -> None:
    model = _Gated()
    async with _server(FunctionModel(stream_function=model)) as server:
        async with server.connect() as (conn, _):
            sid = (await conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
            await conn.prompt(_prompt(sid, "one"))
            await asyncio.wait_for(model.first_part_sent.wait(), TIMEOUT)
            queued = [
                asyncio.create_task(conn.prompt(_prompt(sid, text, delivery="queue")))
                for text in ("two", "three")
            ]
            await _until(lambda: len(server.session(sid).delivery.waiting_queue) == 2)
        for answer in await asyncio.gather(*queued, return_exceptions=True):
            assert isinstance(answer, ConnectionError)  # Never answered: its connection went
        session = await server.detached(sid)
        model.gate.set()
        await _until(lambda: len(model.calls) == 3 and not session.delivery.turn_running)

        async with server.connect() as (conn, client):
            await conn.resume_session(_resume(sid, str(tmp_path)))

    assert model.calls == [["one"], ["two"], ["three"]]
    assert _user_texts_of(client) == ["one", "two", "three"]


async def test_close_of_a_detached_running_session_cancels_its_turn(tmp_path: Any) -> None:
    model = _Gated()
    async with _server(FunctionModel(stream_function=model)) as server:
        async with server.connect() as (conn, _):
            sid = (await conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
            await conn.prompt(_prompt(sid, "one"))
            await asyncio.wait_for(model.first_part_sent.wait(), TIMEOUT)
            queued = asyncio.create_task(conn.prompt(_prompt(sid, "two", delivery="queue")))
            await _until(lambda: bool(server.session(sid).delivery.waiting_queue))
        with pytest.raises(ConnectionError):
            await queued
        session = await server.detached(sid)

        async with server.connect() as (conn, _):
            await conn.close_session(v2.CloseSessionRequest(session_id=sid))
        assert server.manager.get_session(sid) is None
        assert not session.delivery.turn_running
        assert model.calls == [["one"]]  # Cancelled; the queued prompt was dropped


# --- MCP over ACP ----------------------------------------------------------------------


async def test_acp_mcp_requests_fail_clearly_while_detached() -> None:
    from mcp.shared.exceptions import MCPError

    from agentpool_server.acp_server.mcp_over_acp import AcpMcpTransport

    caller: Any = object()
    transport = AcpMcpTransport(caller, object(), "srv", "s1")  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
    transport.open()
    transport.detach()
    async with transport.connect_session() as mcp_session:
        with pytest.raises(MCPError, match="not connected"):
            await mcp_session.list_tools()


# --- Review fixes: slow clients, races with closing, lost requests ---------------------


class _Handler:
    """A connection a session can attach to, without a wire."""

    client_info = None
    debug_commands = False

    def __init__(self, *, stall: bool = False, permission_error: Exception | None = None) -> None:
        self.closed = False
        self.client_capabilities = v2.ClientCapabilities()
        self.sent: list[v2.SessionUpdate] = []
        self.stall = stall
        self.permission_error = permission_error

    async def send_update(self, session_id: str, update: v2.SessionUpdate) -> None:
        if self.stall:  # A client that stopped reading (sleeping laptop, half-open TCP)
            await asyncio.Event().wait()
        self.sent.append(update)

    async def request_permission(self, params: Any) -> v2.RequestPermissionResponse:
        if self.permission_error is not None:
            raise self.permission_error
        await asyncio.Event().wait()
        raise AssertionError


def _permission(session_id: str) -> v2.RequestPermissionRequest:
    return v2.RequestPermissionRequest(
        session_id=session_id,
        title="Run it",
        subject=v2.ToolCallPermissionSubject(
            tool_call=v2.ToolCallUpdate(tool_call_id="t1", title="Run it")
        ),
        options=[
            v2.PermissionOption(option_id="allow", name="Allow", kind="allow_once"),
            v2.PermissionOption(option_id="deny", name="Deny", kind="reject_once"),
        ],
    )


def _denied(response: v2.RequestPermissionResponse) -> bool:
    return response.outcome == v2.SelectedPermissionOutcome(option_id="deny")


async def _idle_detached(server: _Server, cwd: str) -> ACPSession:
    async with server.connect() as (conn, _):
        sid = (await conn.new_session(v2.NewSessionRequest(cwd=cwd))).session_id
    return await server.detached(sid)


async def test_a_stalled_client_blocks_neither_the_turn_nor_a_takeover(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client_link, "SEND_TIMEOUT", 5.0)
    async with _server(FunctionModel(stream_function=_Gated())) as server:
        session = await _idle_detached(server, str(tmp_path))
        stalled, good = _Handler(stall=True), _Handler()
        attaching = asyncio.create_task(server.manager.attach(session, stalled))  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        await _until(lambda: session.acp_agent is stalled)
        chunk = v2.AgentMessageChunk(message_id="m", content=v2.TextContent(text="live"))
        await asyncio.wait_for(session.send_update(chunk), 0.1)  # Doesn't wait for it
        await asyncio.wait_for(server.manager.attach(session, good), 1)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        assert session.acp_agent is good
        assert isinstance(good.sent[-1], v2.IdleStateSessionUpdate)
        await asyncio.wait_for(attaching, 1)  # Its writes were dropped with it
        assert stalled.sent == []


async def test_a_client_that_stalls_too_long_is_detached(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client_link, "SEND_TIMEOUT", 0.1)
    async with _server(FunctionModel(stream_function=_Gated())) as server:
        session = await _idle_detached(server, str(tmp_path))
        stalled = _Handler(stall=True)
        await asyncio.wait_for(server.manager.attach(session, stalled), 1)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        assert session.acp_agent is None  # Its disconnect may never come
        assert session.session_id in server.manager._idle_timers


async def test_a_steer_cancelled_while_handed_over_leaves_no_key_behind() -> None:
    from types import SimpleNamespace

    entered = asyncio.Event()

    async def steer(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        await asyncio.Event().wait()

    agent = SimpleNamespace(capabilities=SimpleNamespace(native_steer=True), steer=steer)
    session: Any = SimpleNamespace(agent=agent, _command_store_for=lambda name: None)
    queue = SessionDeliveryQueue("s")
    queue.turn_running = queue.agent_streaming = True

    async def record(message_id: str) -> None:
        pass

    pending = PendingPrompt(
        message_id="m",
        raw_blocks=[v2.TextContent(text="hint")],
        contents=["hint"],
        delivery="steer",
        record_claim=record,
        idempotency_key="k",
    )

    async def send(update: v2.SessionUpdate) -> None:
        pass

    task = asyncio.create_task(
        queue.enqueue_busy(session, pending, requires_action=False, send_update=send)
    )
    await asyncio.wait_for(entered.wait(), TIMEOUT)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert queue.pending_with_key("k") is None  # A retry inserts it instead of hanging


async def test_attach_to_a_session_closed_meanwhile_fails(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _server(FunctionModel(stream_function=_Gated())) as server:
        session = await _idle_detached(server, str(tmp_path))
        reading, release = asyncio.Event(), asyncio.Event()
        history = session.history

        async def slow_history() -> Any:
            reading.set()
            await release.wait()
            return await history()

        monkeypatch.setattr(session, "history", slow_history)
        handler = _Handler()
        attaching = asyncio.create_task(server.manager.attach(session, handler, replay=True))  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        await asyncio.wait_for(reading.wait(), TIMEOUT)
        await server.manager.close_session(session.session_id)
        release.set()
        with pytest.raises(SessionClosedError):
            await attaching
        assert session.acp_agent is None
        assert handler.sent == []


async def test_attach_stops_an_idle_timer_armed_while_it_waited(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _server(FunctionModel(stream_function=_Gated())) as server:
        session = await _idle_detached(server, str(tmp_path))
        reading, release = asyncio.Event(), asyncio.Event()
        history = session.history

        async def slow_history() -> Any:
            reading.set()
            await release.wait()
            return await history()

        monkeypatch.setattr(session, "history", slow_history)
        attaching = asyncio.create_task(server.manager.attach(session, _Handler(), replay=True))  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        await asyncio.wait_for(reading.wait(), TIMEOUT)
        server.manager.session_idle(session)  # As when its turn ends meanwhile
        assert session.session_id in server.manager._idle_timers
        release.set()
        await asyncio.wait_for(attaching, TIMEOUT)
        assert session.session_id not in server.manager._idle_timers


async def test_close_refuses_the_requests_still_waiting(tmp_path: Any) -> None:
    async with _server(FunctionModel(stream_function=_Gated())) as server:
        session = await _idle_detached(server, str(tmp_path))
        # Asked from outside the session's tasks, as an external agent's callback does
        asking = asyncio.create_task(session.request_permission(_permission(session.session_id)))
        await _until(lambda: session.requires_action)
        await server.manager.close_session(session.session_id)
        assert _denied(await asyncio.wait_for(asking, TIMEOUT))


async def test_a_request_whose_write_fails_detaches_and_times_out(tmp_path: Any) -> None:
    async with _server(FunctionModel(stream_function=_Gated()), request_timeout=0.05) as server:
        session = await _idle_detached(server, str(tmp_path))
        # A failed write; aclientp notices only EOF as a disconnect
        broken = _Handler(permission_error=ConnectionError("Failed to write message"))
        await server.manager.attach(session, broken)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        response = await asyncio.wait_for(
            session.request_permission(_permission(session.session_id)), TIMEOUT
        )
        assert _denied(response)
        assert session.acp_agent is None


async def test_reopening_waits_for_a_close_in_progress(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _server(FunctionModel(stream_function=_Gated())) as server:
        session = await _idle_detached(server, str(tmp_path))
        sid = session.session_id
        closing, release = asyncio.Event(), asyncio.Event()
        close = session.close

        async def slow_close() -> None:
            closing.set()
            await release.wait()
            await close()

        monkeypatch.setattr(session, "close", slow_close)
        closed = asyncio.create_task(server.manager.close_session(sid))
        await asyncio.wait_for(closing.wait(), TIMEOUT)
        async with server.connect() as (conn, _):
            resuming = asyncio.create_task(conn.resume_session(_resume(sid, str(tmp_path))))
            await asyncio.sleep(0.1)
            assert not resuming.done()  # Its close would remove the new one's pool session
            release.set()
            await asyncio.wait_for(closed, TIMEOUT)
            await asyncio.wait_for(resuming, TIMEOUT)
            reopened = server.session(sid)
            assert reopened is not session
            pool = server.agent.agent_pool
            assert pool is not None
            assert pool.sessions.get(sid) is not None


async def test_a_retry_after_takeover_can_withdraw_the_waiting_prompt(tmp_path: Any) -> None:
    from tests.servers.acp_server.test_v2_delivery import _send_prompt_with_id

    model = _Gated()
    async with (
        _server(FunctionModel(stream_function=model)) as server,
        server.connect() as (first_conn, _),
    ):
        sid = (await first_conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
        await first_conn.prompt(_prompt(sid, "one"))
        await asyncio.wait_for(model.first_part_sent.wait(), TIMEOUT)
        first = asyncio.create_task(
            first_conn.prompt(_prompt(sid, "two", delivery="queue", idempotency_key="k"))
        )
        await _until(lambda: bool(server.session(sid).delivery.waiting_queue))
        async with server.connect() as (conn, _):  # The first one still holds the request
            await conn.resume_session(_resume(sid, str(tmp_path), replay=False))
            request_id, retry = await _send_prompt_with_id(
                conn,
                {
                    "sessionId": sid,
                    "delivery": "queue",
                    "idempotencyKey": "k",
                    "prompt": [{"type": "text", "text": "two"}],
                },
            )
            await asyncio.sleep(0.05)
            await conn.connection.cancel_request(request_id)
            with pytest.raises(RequestError) as withdrawn:
                await asyncio.wait_for(retry, TIMEOUT)
            assert withdrawn.value.code == REQUEST_CANCELLED
            with pytest.raises(RequestError):  # The first attempt ends with it
                await asyncio.wait_for(first, TIMEOUT)
            model.gate.set()
            await _until(lambda: not server.session(sid).delivery.turn_running)
    assert model.calls == [["one"]]  # Never inserted


async def test_a_closed_connection_does_not_attach(tmp_path: Any) -> None:
    async with _server(FunctionModel(stream_function=_Gated())) as server:
        session = await _idle_detached(server, str(tmp_path))
        gone = _Handler()
        gone.closed = True  # Its disconnect ran while it was attaching
        with pytest.raises(ConnectionError):
            await server.manager.attach(session, gone)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        assert session.acp_agent is None
        assert session.session_id in server.manager._idle_timers
        created = await server.manager.create_session(
            agent=server.agent,
            cwd=str(tmp_path),
            acp_agent=gone,  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        )
        assert created.acp_agent is None


async def test_prompts_queued_while_a_turn_was_claimed_run_if_it_does_not_start(
    tmp_path: Any,
) -> None:
    model = _Gated()
    model.gate.set()
    async with _server(FunctionModel(stream_function=model)) as server:
        session = await _idle_detached(server, str(tmp_path))
        session.begin_turn()  # A prompt claimed the turn, then failed to record its key

        async def record(message_id: str) -> None:
            pass

        queued = PendingPrompt(
            message_id="m2",
            raw_blocks=[v2.TextContent(text="queued")],
            contents=["queued"],
            delivery="queue",
            record_claim=record,
        )
        session.delivery.waiting_queue.append(queued)  # Came meanwhile, found it busy
        session.abandon_turn()
        await asyncio.wait_for(queued.inserted.wait(), TIMEOUT)
        await _until(lambda: not session.delivery.turn_running)
    assert model.calls == [["queued"]]


async def test_an_abandoned_turn_lets_a_detached_session_time_out(tmp_path: Any) -> None:
    async with _server(FunctionModel(stream_function=_Gated())) as server:
        session = await _idle_detached(server, str(tmp_path))
        session.begin_turn()
        server.manager._stop_idle_timer(session.session_id)
        session.abandon_turn()
        assert session.session_id in server.manager._idle_timers


async def test_attach_takes_the_capabilities_of_the_attaching_client(tmp_path: Any) -> None:
    elicitation = v2.ElicitationCapabilities(form=v2.ElicitationFormCapabilities())
    async with _server(FunctionModel(stream_function=_Gated())) as server:
        session = await _idle_detached(server, str(tmp_path))
        assert not v2.is_set(session.client_capabilities.elicitation)
        caps = v2.ClientCapabilities(elicitation=elicitation)
        async with server.connect(capabilities=caps) as (conn, _):
            await conn.resume_session(_resume(session.session_id, str(tmp_path), replay=False))
            assert session.client_capabilities.elicitation == elicitation
