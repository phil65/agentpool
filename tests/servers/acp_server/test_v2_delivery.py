"""Wire-level tests for ACP v2 prompt delivery (``steer`` / ``queue``, RFD #1261)."""

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from aclientp import RequestError
from aclientp.schema import v2
from aclientp.v2.agent import AgentSideConnection
from aclientp.v2.client import Client, ClientSideConnection
import anyio
from anyio.abc import ByteReceiveStream, ByteSendStream
from pydantic import MISSING
from pydantic_ai import ModelRequest, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
import pytest

from agentpool import Agent, AgentContext, AgentPool, AgentsManifest
from agentpool.agents.events import RunStartedEvent, SubAgentEvent
from agentpool.agents.prompt_injection import SteerHandle
from agentpool.agents.staged_content import is_injected
from agentpool_config.storage import SQLStorageConfig, StorageConfig
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence

    from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
    from pydantic_ai import ModelMessage


TIMEOUT = 5.0
REQUEST_CANCELLED = -32800
INVALID_PARAMS = -32602


class _Reader(ByteReceiveStream):
    def __init__(self, stream: MemoryObjectReceiveStream[bytes]) -> None:
        self._stream = stream

    async def receive(self, max_bytes: int = 65536) -> bytes:
        try:
            return await self._stream.receive()
        except anyio.ClosedResourceError as exc:
            raise anyio.EndOfStream from exc

    async def aclose(self) -> None:
        await self._stream.aclose()


class _Writer(ByteSendStream):
    def __init__(self, stream: MemoryObjectSendStream[bytes]) -> None:
        self._stream = stream

    async def send(self, item: bytes) -> None:
        await self._stream.send(item)

    async def aclose(self) -> None:
        await self._stream.aclose()


class _DeliveryClient(Client):
    """Records updates and optionally holds permission requests open behind a gate."""

    def __init__(self, *, hold_permission: asyncio.Event | None = None) -> None:
        self.updates: list[v2.SessionUpdate] = []
        self.idle_queue: asyncio.Queue[v2.IdleStateSessionUpdate] = asyncio.Queue()
        self.requires_action = asyncio.Event()
        self.hold_permission = hold_permission
        self.permission_requests: list[v2.RequestPermissionRequest] = []

    async def session_update(self, params: v2.UpdateSessionNotification) -> None:
        self.updates.append(params.update)
        match params.update:
            case v2.IdleStateSessionUpdate() as idle:
                self.idle_queue.put_nowait(idle)
            case v2.RequiresActionStateSessionUpdate():
                self.requires_action.set()

    async def request_permission(
        self, params: v2.RequestPermissionRequest
    ) -> v2.RequestPermissionResponse:
        self.permission_requests.append(params)
        if self.hold_permission is not None:
            await self.hold_permission.wait()
        option = params.options[0]
        return v2.RequestPermissionResponse(
            outcome=v2.SelectedPermissionOutcome(option_id=option.option_id)
        )

    def of[T](self, kind: type[T]) -> list[T]:
        return [u for u in self.updates if isinstance(u, kind)]

    async def next_idle(self) -> v2.IdleStateSessionUpdate:
        return await asyncio.wait_for(self.idle_queue.get(), TIMEOUT)


def _user_texts(messages: Sequence[ModelMessage]) -> list[str]:
    out: list[str] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, UserPromptPart):
                    if isinstance(part.content, str):
                        if not is_injected(part.content):
                            out.append(part.content)
                    else:
                        out.extend(str(item) for item in part.content if not is_injected(item))
    return out


def _user_msg_text(msg: v2.UserMessage) -> str:
    if not v2.is_set(msg.content) or msg.content is None:
        return ""
    return "".join(b.text for b in msg.content if isinstance(b, v2.TextContent))


@asynccontextmanager
async def _serve(
    model: FunctionModel,
    tools: Sequence[Callable[..., Any]] = (),
    *,
    tool_confirmation_mode: Any = "never",
    hold_permission: asyncio.Event | None = None,
    storage_url: str = "sqlite+aiosqlite:///:memory:",
) -> AsyncGenerator[tuple[ClientSideConnection, _DeliveryClient, Agent[None, str]]]:
    storage = StorageConfig(providers=[SQLStorageConfig(url=storage_url)])
    async with AgentPool(AgentsManifest(storage=storage)) as pool:
        agent = Agent(
            name="a",
            model=model,
            tools=list(tools),
            tool_confirmation_mode=tool_confirmation_mode,
            agent_pool=pool,
        )
        pool.register("a", agent)
        to_agent_send, to_agent_recv = anyio.create_memory_object_stream[bytes](200)
        to_client_send, to_client_recv = anyio.create_memory_object_stream[bytes](200)
        agent_conn = AgentSideConnection(
            lambda conn: AgentPoolACPAgent(conn, default_agent=agent, load_skills=False),
            _Writer(to_client_send),
            _Reader(to_agent_recv),
        )
        client = _DeliveryClient(hold_permission=hold_permission)
        client_conn = ClientSideConnection(client, _Writer(to_agent_send), _Reader(to_client_recv))
        try:
            yield client_conn, client, agent
        finally:
            await client_conn.close()
            await agent_conn.close()


async def _init(conn: ClientSideConnection) -> v2.InitializeResponse:
    return await conn.initialize(
        v2.InitializeRequest(protocol_version=2, info=v2.Implementation(name="test", version="0.1"))
    )


async def _new_session(conn: ClientSideConnection, cwd: str) -> str:
    await _init(conn)
    resp = await conn.new_session(v2.NewSessionRequest(cwd=cwd))
    return resp.session_id


def _prompt(
    session_id: str,
    text: str,
    *,
    delivery: v2.PromptDelivery | Any | None = MISSING,
    idempotency_key: str | Any | None = MISSING,
) -> v2.PromptRequest:
    return v2.PromptRequest(
        session_id=session_id,
        prompt=[v2.TextContent(text=text)],
        delivery=delivery,
        idempotency_key=idempotency_key,
    )


async def _send_prompt_with_id(
    conn: ClientSideConnection, params: dict[str, Any]
) -> tuple[int, asyncio.Task[Any]]:
    """Start a raw ``session/prompt`` request and return its assigned JSON-RPC request ID."""
    request_id = conn.connection._next_request_id
    task = asyncio.create_task(conn.connection.send_request("session/prompt", params))
    # Let send_request allocate its ID and enqueue the frame before returning
    while conn.connection._next_request_id == request_id:
        await asyncio.sleep(0)
    return request_id, task


# --- Capability advertisement & validation -----------------------------------------


async def test_initialize_advertises_steer_and_queue(tmp_path: Any) -> None:
    async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield "ok"

    async with _serve(FunctionModel(stream_function=reply)) as (conn, _, _):
        init = await _init(conn)

    assert v2.is_set(init.capabilities)
    assert init.capabilities is not None
    assert v2.is_set(init.capabilities.session)
    assert init.capabilities.session is not None
    assert v2.is_set(init.capabilities.session.prompt)
    prompt_caps = init.capabilities.session.prompt
    assert prompt_caps is not None
    assert v2.is_set(prompt_caps.delivery)
    delivery_caps = prompt_caps.delivery
    assert isinstance(delivery_caps, v2.PromptDeliveryCapabilities)
    assert isinstance(delivery_caps.steer, v2.PromptDeliverySteerCapabilities)
    assert isinstance(delivery_caps.queue, v2.PromptDeliveryQueueCapabilities)


async def test_unknown_delivery_value_rejected_with_invalid_params(tmp_path: Any) -> None:
    calls = 0

    async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        yield "ok"

    async with _serve(FunctionModel(stream_function=reply)) as (conn, client, _):
        sid = await _new_session(conn, str(tmp_path))
        with pytest.raises(RequestError) as exc_info:
            await conn.connection.send_request(
                "session/prompt",
                {
                    "sessionId": sid,
                    "delivery": "interrupt_now",
                    "prompt": [{"type": "text", "text": "bad"}],
                },
            )
        assert exc_info.value.code == INVALID_PARAMS
        await asyncio.sleep(0.05)
        assert calls == 0
        assert client.of(v2.UserMessage) == []


# --- Idle session ------------------------------------------------------------------


@pytest.mark.parametrize("delivery", [MISSING, None, "steer", "queue"])
async def test_idle_session_inserts_immediately_with_matching_user_message(
    tmp_path: Any, delivery: Any
) -> None:
    async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield "done"

    async with _serve(FunctionModel(stream_function=reply)) as (conn, client, _):
        sid = await _new_session(conn, str(tmp_path))
        resp = await conn.prompt(_prompt(sid, "hello", delivery=delivery))
        idle = await client.next_idle()

    assert idle.stop_reason == "end_turn"
    user_msgs = client.of(v2.UserMessage)
    assert len(user_msgs) == 1
    assert user_msgs[0].message_id == resp.message_id
    assert _user_msg_text(user_msgs[0]) == "hello"


# --- Steer at safe point -----------------------------------------------------------


async def test_steer_inserts_at_safe_point_without_idle_and_user_message_before_reply(
    tmp_path: Any,
) -> None:
    """Multiple steers wait for running tool calls, then enter together before the next step."""
    tool_started = asyncio.Event()
    release = asyncio.Event()
    step = 0

    async def work() -> str:
        """Slow tool."""
        tool_started.set()
        await release.wait()
        return "tool output"

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        nonlocal step
        step += 1
        if step == 1:
            yield {0: DeltaToolCall(name="work", json_args="{}", tool_call_id="c1")}
        else:
            yield "adjusted reply"

    async with _serve(FunctionModel(stream_function=model), tools=[work]) as (conn, client, _):
        sid = await _new_session(conn, str(tmp_path))
        p1 = await conn.prompt(_prompt(sid, "initial"))
        await asyncio.wait_for(tool_started.wait(), TIMEOUT)

        s1_task = asyncio.create_task(conn.prompt(_prompt(sid, "steer one", delivery="steer")))
        s2_task = asyncio.create_task(conn.prompt(_prompt(sid, "steer two", delivery="steer")))
        await asyncio.sleep(0.05)

        # Neither steer has been inserted yet while the tool is still running
        assert not s1_task.done()
        assert not s2_task.done()
        assert [m.message_id for m in client.of(v2.UserMessage)] == [p1.message_id]

        release.set()
        s1, s2 = await asyncio.wait_for(asyncio.gather(s1_task, s2_task), TIMEOUT)
        idle = await client.next_idle()

    assert idle.stop_reason == "end_turn"
    # Single turn: one running -> one idle
    assert len(client.of(v2.RunningStateSessionUpdate)) == 1
    assert len(client.of(v2.IdleStateSessionUpdate)) == 1

    # Ordering: tool completed -> steer 1 user_message -> steer 2 user_message -> reply chunk
    tool_done_idx = next(
        i
        for i, u in enumerate(client.updates)
        if isinstance(u, v2.ToolCallSessionUpdate) and u.status == "completed"
    )
    s1_idx = next(
        i
        for i, u in enumerate(client.updates)
        if isinstance(u, v2.UserMessage) and u.message_id == s1.message_id
    )
    s2_idx = next(
        i
        for i, u in enumerate(client.updates)
        if isinstance(u, v2.UserMessage) and u.message_id == s2.message_id
    )
    reply_idx = next(
        i
        for i, u in enumerate(client.updates)
        if isinstance(u, v2.AgentMessageChunk)
        and isinstance(u.content, v2.TextContent)
        and "adjusted" in u.content.text
    )
    assert tool_done_idx < s1_idx < s2_idx < reply_idx
    assert [_user_msg_text(m) for m in client.of(v2.UserMessage)] == [
        "initial",
        "steer one",
        "steer two",
    ]


# --- Queue -------------------------------------------------------------------------


async def test_queue_holds_until_idle_then_starts_own_turns_in_order(tmp_path: Any) -> None:
    """Queued prompts never join the running turn even if it hits tool safe points."""
    tool_started = asyncio.Event()
    release = asyncio.Event()
    turn_prompts: list[list[str]] = []
    step = 0

    async def work() -> str:
        """Tool during turn 1."""
        tool_started.set()
        await release.wait()
        return "ok"

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        nonlocal step
        step += 1
        if step == 1:
            turn_prompts.append(_user_texts(messages))
            yield {0: DeltaToolCall(name="work", json_args="{}", tool_call_id="c1")}
        elif step == 2:
            yield "turn 1 done"
        else:
            turn_prompts.append(_user_texts([messages[-1]]))
            yield f"reply {step}"

    async with _serve(FunctionModel(stream_function=model), tools=[work]) as (conn, client, _):
        sid = await _new_session(conn, str(tmp_path))
        p1 = await conn.prompt(_prompt(sid, "turn 1"))
        await asyncio.wait_for(tool_started.wait(), TIMEOUT)

        q1_task = asyncio.create_task(conn.prompt(_prompt(sid, "queued 1", delivery="queue")))
        q2_task = asyncio.create_task(conn.prompt(_prompt(sid, "queued 2", delivery="queue")))
        await asyncio.sleep(0.05)
        assert not q1_task.done()
        assert not q2_task.done()

        release.set()
        idle1 = await client.next_idle()
        q1 = await asyncio.wait_for(q1_task, TIMEOUT)
        idle2 = await client.next_idle()
        q2 = await asyncio.wait_for(q2_task, TIMEOUT)
        idle3 = await client.next_idle()

    assert [idle1.stop_reason, idle2.stop_reason, idle3.stop_reason] == ["end_turn"] * 3
    assert len(client.of(v2.RunningStateSessionUpdate)) == 3
    # Each queued prompt arrived after the preceding idle
    idle_indices = [
        i for i, u in enumerate(client.updates) if isinstance(u, v2.IdleStateSessionUpdate)
    ]
    user_indices = {
        u.message_id: i for i, u in enumerate(client.updates) if isinstance(u, v2.UserMessage)
    }
    assert user_indices[p1.message_id] < idle_indices[0] < user_indices[q1.message_id]
    assert idle_indices[1] < user_indices[q2.message_id] < idle_indices[2]
    assert turn_prompts[1] == ["queued 1"]
    assert turn_prompts[2] == ["queued 2"]


# --- Turn ends before steer safe point --------------------------------------------


async def test_turn_ends_before_steer_starts_next_turn_together_before_queue(
    tmp_path: Any,
) -> None:
    """When turn 1 ends with no safe point, waiting steers go together first, then queue."""
    started = asyncio.Event()
    release = asyncio.Event()
    turns_seen: list[list[str]] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        texts = _user_texts([messages[-1]])
        turns_seen.append(texts)
        if len(turns_seen) == 1:
            started.set()
            await release.wait()
        yield f"ok {len(turns_seen)}"

    async with _serve(FunctionModel(stream_function=model)) as (conn, client, _):
        sid = await _new_session(conn, str(tmp_path))
        await conn.prompt(_prompt(sid, "t1"))
        await asyncio.wait_for(started.wait(), TIMEOUT)

        q1 = asyncio.create_task(conn.prompt(_prompt(sid, "q1", delivery="queue")))
        s1 = asyncio.create_task(conn.prompt(_prompt(sid, "s1", delivery="steer")))
        s2 = asyncio.create_task(conn.prompt(_prompt(sid, "s2", delivery="steer")))
        q2 = asyncio.create_task(conn.prompt(_prompt(sid, "q2", delivery="queue")))
        await asyncio.sleep(0.05)

        release.set()
        await asyncio.wait_for(asyncio.gather(q1, s1, s2, q2), TIMEOUT)
        idles = [await client.next_idle() for _ in range(4)]

    assert [i.stop_reason for i in idles] == ["end_turn"] * 4
    # Turn 1: t1; Turn 2: s1 + s2 together; Turn 3: q1; Turn 4: q2
    assert turns_seen == [["t1"], ["s1", "s2"], ["q1"], ["q2"]]
    assert [_user_msg_text(m) for m in client.of(v2.UserMessage)] == ["t1", "s1", "s2", "q1", "q2"]


# --- session/cancel preserves pending prompts --------------------------------------


async def test_session_cancel_stops_turn_and_runs_pending_steers_then_queue(
    tmp_path: Any,
) -> None:
    """session/cancel ends current turn as cancelled, then waiting steers and queue go next."""
    tool_started = asyncio.Event()
    turns_seen: list[list[str]] = []

    async def slow_tool() -> str:
        """Sleeps until cancelled."""
        tool_started.set()
        await asyncio.sleep(30)
        return "never"

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        texts = _user_texts([messages[-1]])
        turns_seen.append(texts)
        if len(turns_seen) == 1:
            yield {0: DeltaToolCall(name="slow_tool", json_args="{}", tool_call_id="c1")}
        else:
            yield f"answered {texts}"

    async with _serve(FunctionModel(stream_function=model), tools=[slow_tool]) as (
        conn,
        client,
        _,
    ):
        sid = await _new_session(conn, str(tmp_path))
        await conn.prompt(_prompt(sid, "slow"))
        await asyncio.wait_for(tool_started.wait(), TIMEOUT)

        steer_task = asyncio.create_task(conn.prompt(_prompt(sid, "pivot now", delivery="steer")))
        queue_task = asyncio.create_task(conn.prompt(_prompt(sid, "then tests", delivery="queue")))
        await asyncio.sleep(0.05)

        await conn.cancel(v2.CancelSessionNotification(session_id=sid))

        idle1 = await client.next_idle()
        steer_resp = await asyncio.wait_for(steer_task, TIMEOUT)
        idle2 = await client.next_idle()
        queue_resp = await asyncio.wait_for(queue_task, TIMEOUT)
        idle3 = await client.next_idle()

    assert idle1.stop_reason == "cancelled"
    assert idle2.stop_reason == "end_turn"
    assert idle3.stop_reason == "end_turn"
    assert turns_seen == [["slow"], ["pivot now"], ["then tests"]]
    assert steer_resp.message_id != queue_resp.message_id


# --- $/cancel_request withdrawal vs after insertion --------------------------------


async def test_cancel_request_withdraws_pending_steer_and_queued_with_32800(
    tmp_path: Any,
) -> None:
    """$/cancel_request withdraws pending prompts before insertion with -32800."""
    tool_started = asyncio.Event()
    release = asyncio.Event()
    seen_after_tool: list[str] = []
    step = 0

    async def work() -> str:
        """Hold turn open."""
        tool_started.set()
        await release.wait()
        return "done"

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        nonlocal step
        step += 1
        if step == 1:
            yield {0: DeltaToolCall(name="work", json_args="{}", tool_call_id="c1")}
        else:
            seen_after_tool.extend(_user_texts([messages[-1]]))
            yield "ok"

    async with _serve(FunctionModel(stream_function=model), tools=[work]) as (conn, client, _):
        sid = await _new_session(conn, str(tmp_path))
        await conn.prompt(_prompt(sid, "initial"))
        await asyncio.wait_for(tool_started.wait(), TIMEOUT)

        # Send raw requests so we know their exact JSON-RPC request IDs for $/cancel_request
        drop_steer_id, drop_steer = await _send_prompt_with_id(
            conn,
            {
                "sessionId": sid,
                "delivery": "steer",
                "prompt": [{"type": "text", "text": "drop steer"}],
            },
        )
        drop_queue_id, drop_queue = await _send_prompt_with_id(
            conn,
            {
                "sessionId": sid,
                "delivery": "queue",
                "prompt": [{"type": "text", "text": "drop queue"}],
            },
        )
        keep_steer = asyncio.create_task(conn.prompt(_prompt(sid, "keep steer", delivery="steer")))
        await asyncio.sleep(0.05)

        await conn.connection.cancel_request(drop_steer_id)
        await conn.connection.cancel_request(drop_queue_id)

        with pytest.raises(RequestError) as steer_err:
            await asyncio.wait_for(drop_steer, TIMEOUT)
        with pytest.raises(RequestError) as queue_err:
            await asyncio.wait_for(drop_queue, TIMEOUT)
        assert steer_err.value.code == REQUEST_CANCELLED
        assert queue_err.value.code == REQUEST_CANCELLED

        release.set()
        kept = await asyncio.wait_for(keep_steer, TIMEOUT)
        idle = await client.next_idle()

    assert idle.stop_reason == "end_turn"
    assert kept.message_id
    # Only initial + keep steer were ever inserted
    assert [_user_msg_text(m) for m in client.of(v2.UserMessage)] == ["initial", "keep steer"]
    assert all("drop" not in t for t in seen_after_tool)
    assert any("keep steer" in t for t in seen_after_tool)
    assert len(client.of(v2.IdleStateSessionUpdate)) == 1  # Dropped queue started no turn


async def test_cancel_request_after_insertion_returns_message_id(tmp_path: Any) -> None:
    """Once insertion commits, a late $/cancel_request still succeeds with the messageId."""

    async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield "ok"

    async with _serve(FunctionModel(stream_function=reply)) as (conn, client, _):
        sid = await _new_session(conn, str(tmp_path))
        req_id = conn.connection._next_request_id
        resp = await conn.prompt(_prompt(sid, "already in"))
        # Cancelling an already-answered request is a no-op; response already succeeded
        await conn.connection.cancel_request(req_id)
        idle = await client.next_idle()

    assert resp.message_id
    assert idle.stop_reason == "end_turn"
    assert [m.message_id for m in client.of(v2.UserMessage)] == [resp.message_id]


async def test_cancel_request_during_insertion_does_not_fail_the_prompt(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its user_message is out already: the prompt succeeds and its turn runs."""
    from aclientp.v2.idempotency import PromptClaim

    recording, recorded = asyncio.Event(), asyncio.Event()

    async def record(self: PromptClaim, message_id: str) -> None:
        recording.set()
        await recorded.wait()

    monkeypatch.setattr(PromptClaim, "record", record)

    async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield "ok"

    async with _serve(FunctionModel(stream_function=reply)) as (conn, client, _):
        sid = await _new_session(conn, str(tmp_path))
        prompt = {"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}]}
        request_id, request = await _send_prompt_with_id(conn, prompt)
        await asyncio.wait_for(recording.wait(), TIMEOUT)
        await conn.connection.cancel_request(request_id)
        await asyncio.sleep(0.05)
        recorded.set()
        answer = await asyncio.wait_for(request, TIMEOUT)
        idle = await client.next_idle()

    assert [m.message_id for m in client.of(v2.UserMessage)] == [answer["messageId"]]
    assert idle.stop_reason == "end_turn"


async def test_cancel_request_during_a_steers_insertion_does_not_fail_it(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The backend took it at once: only its record is still to be written."""
    from aclientp.v2.idempotency import PromptClaim

    recording, may_record, may_reply = asyncio.Event(), asyncio.Event(), asyncio.Event()
    recorded: list[str] = []

    async def record(self: PromptClaim, message_id: str) -> None:
        if may_reply.is_set() or not client.of(v2.AgentMessageChunk):
            return  # The first prompt's
        recording.set()
        await may_record.wait()
        recorded.append(message_id)

    async def steer(self: Agent[Any, Any], text: str, **_: Any) -> SteerHandle:
        return SteerHandle.resolved("inserted")

    monkeypatch.setattr(PromptClaim, "record", record)
    monkeypatch.setattr(Agent, "steer", steer)

    async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield "started"
        await may_reply.wait()
        yield "done"

    async with _serve(FunctionModel(stream_function=reply)) as (conn, client, _):
        sid = await _new_session(conn, str(tmp_path))
        await conn.prompt(_prompt(sid, "go"))
        async with asyncio.timeout(TIMEOUT):
            while not client.of(v2.AgentMessageChunk):
                await asyncio.sleep(0.01)
        steered = {"sessionId": sid, "prompt": [{"type": "text", "text": "and this"}]}
        request_id, request = await _send_prompt_with_id(conn, steered)
        await asyncio.wait_for(recording.wait(), TIMEOUT)
        await conn.connection.cancel_request(request_id)
        await asyncio.sleep(0.05)
        may_record.set()
        answer = await asyncio.wait_for(request, TIMEOUT)
        may_reply.set()
        await client.next_idle()

    assert recorded == [answer["messageId"]]
    assert client.of(v2.UserMessage)[-1].message_id == answer["messageId"]


async def test_no_turn_starts_on_a_session_closed_during_the_insertion(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aclientp.v2.idempotency import PromptClaim

    recording, may_record = asyncio.Event(), asyncio.Event()
    turns: list[str] = []

    async def record(self: PromptClaim, message_id: str) -> None:
        recording.set()
        await may_record.wait()

    monkeypatch.setattr(PromptClaim, "record", record)

    async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        turns.append("ran")
        yield "ok"

    async with _serve(FunctionModel(stream_function=reply)) as (conn, client, agent):
        sid = await _new_session(conn, str(tmp_path))
        request = asyncio.create_task(conn.prompt(_prompt(sid, "go")))
        await asyncio.wait_for(recording.wait(), TIMEOUT)
        await asyncio.wait_for(conn.close_session(v2.CloseSessionRequest(session_id=sid)), TIMEOUT)
        may_record.set()
        response = await asyncio.wait_for(request, TIMEOUT)
        await asyncio.sleep(0.05)
        assert agent.agent_pool is not None
        assert sid not in agent.agent_pool.sessions  # A turn would add it again

    assert [m.message_id for m in client.of(v2.UserMessage)] == [response.message_id]
    assert turns == []


# --- Connection close drops pending prompts ---------------------------------------


async def test_connection_close_drops_pending_prompts_without_inserting(tmp_path: Any) -> None:
    """Closing the client connection drops pending prompts and never records their keys."""
    started = asyncio.Event()
    cancelled = asyncio.Event()
    turns = 0

    async def slow(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal turns
        turns += 1
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        yield "done"

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'close.db'}"
    storage = StorageConfig(providers=[SQLStorageConfig(url=db_url)])
    async with AgentPool(AgentsManifest(storage=storage)) as pool:
        agent = Agent(name="a", model=FunctionModel(stream_function=slow), agent_pool=pool)
        pool.register("a", agent)
        to_agent_send, to_agent_recv = anyio.create_memory_object_stream[bytes](100)
        to_client_send, to_client_recv = anyio.create_memory_object_stream[bytes](100)
        agent_conn = AgentSideConnection(
            lambda c: AgentPoolACPAgent(c, default_agent=agent, load_skills=False),
            _Writer(to_client_send),
            _Reader(to_agent_recv),
        )
        client_conn = ClientSideConnection(
            _DeliveryClient(), _Writer(to_agent_send), _Reader(to_client_recv)
        )
        sid = await _new_session(client_conn, str(tmp_path))
        await client_conn.prompt(_prompt(sid, "first", idempotency_key="k1"))
        await asyncio.wait_for(started.wait(), TIMEOUT)

        steer_task = asyncio.create_task(
            client_conn.prompt(
                _prompt(sid, "dropped steer", delivery="steer", idempotency_key="k2")
            )
        )
        queue_task = asyncio.create_task(
            client_conn.prompt(
                _prompt(sid, "dropped queue", delivery="queue", idempotency_key="k3")
            )
        )
        await asyncio.sleep(0.05)

        # Client disconnects before either pending prompt is inserted
        await to_agent_send.aclose()
        await to_client_recv.aclose()
        await asyncio.wait_for(cancelled.wait(), TIMEOUT)
        await asyncio.sleep(0.05)

        with pytest.raises((ConnectionError, RequestError, asyncio.CancelledError)):
            await asyncio.wait_for(steer_task, TIMEOUT)
        with pytest.raises((ConnectionError, RequestError, asyncio.CancelledError)):
            await asyncio.wait_for(queue_task, TIMEOUT)

        await client_conn.close()
        await agent_conn.close()

        # Only turn 1 ever ran; dropped prompts' idempotency keys were never recorded
        assert turns == 1
        stored = await pool.storage.load_session(sid)
        assert stored is not None
        recorded = stored.metadata.get("acp_idempotency_keys", {}).get(sid, {})
        assert "k1" in recorded
        assert "k2" not in recorded
        assert "k3" not in recorded


# --- requires_action ---------------------------------------------------------------


async def test_requires_action_accepts_prompts_and_steers_after_resume(tmp_path: Any) -> None:
    """While requires_action, prompts do not answer the permission; steers apply after resume."""
    perm_gate = asyncio.Event()
    requests: list[list[ModelMessage]] = []

    async def gated_tool() -> str:
        """Tool needing user approval."""
        return "approved result"

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        requests.append(list(messages))
        if len(requests) == 1:
            yield {0: DeltaToolCall(name="gated_tool", json_args="{}", tool_call_id="c1")}
        else:
            yield "finished"

    async with _serve(
        FunctionModel(stream_function=model),
        tools=[gated_tool],
        tool_confirmation_mode="always",
        hold_permission=perm_gate,
    ) as (conn, client, _):
        sid = await _new_session(conn, str(tmp_path))
        await conn.prompt(_prompt(sid, "run tool"))
        await asyncio.wait_for(client.requires_action.wait(), TIMEOUT)

        # Send a steer, a withdrawable steer, and a queued prompt during requires_action
        steer_task = asyncio.create_task(
            conn.prompt(_prompt(sid, "hint after approval", delivery="steer"))
        )
        await asyncio.sleep(0)
        drop_id, drop_task = await _send_prompt_with_id(
            conn,
            {
                "sessionId": sid,
                "delivery": "steer",
                "prompt": [{"type": "text", "text": "never mind"}],
            },
        )
        queue_task = asyncio.create_task(conn.prompt(_prompt(sid, "after turn", delivery="queue")))
        await asyncio.sleep(0.05)

        # Permission is STILL open and neither prompt inserted yet
        assert len(client.permission_requests) == 1
        assert not steer_task.done()
        assert not queue_task.done()

        # Withdrawing while requires_action succeeds cleanly
        await conn.connection.cancel_request(drop_id)
        with pytest.raises(RequestError) as err:
            await asyncio.wait_for(drop_task, TIMEOUT)
        assert err.value.code == REQUEST_CANCELLED

        # Approve permission -> work resumes -> steer enters at safe point -> queue runs next
        perm_gate.set()
        steer_resp = await asyncio.wait_for(steer_task, TIMEOUT)
        idle1 = await client.next_idle()
        queue_resp = await asyncio.wait_for(queue_task, TIMEOUT)
        idle2 = await client.next_idle()

    assert idle1.stop_reason == "end_turn"
    assert idle2.stop_reason == "end_turn"
    assert steer_resp.message_id != queue_resp.message_id
    # Hint entered turn 1's second model request (not as a separate turn)
    assert len(requests) == 3  # turn 1 step 1, turn 1 step 2 (with hint), turn 2 (after turn)
    step2_texts = _user_texts([requests[1][-1]])
    assert any("hint after approval" in t for t in step2_texts)
    assert all("never mind" not in t for t in step2_texts)
    assert _user_texts([requests[2][-1]]) == ["after turn"]


# --- Idempotency retry of a pending prompt ----------------------------------------


async def test_idempotency_retry_of_pending_prompt_deduplicates_and_cancelled_key_reusable(
    tmp_path: Any,
) -> None:
    """Retrying a pending prompt's idempotencyKey returns the same messageId once inserted."""
    started = asyncio.Event()
    release = asyncio.Event()
    turns: list[list[str]] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        turns.append(_user_texts([messages[-1]]))
        if len(turns) == 1:
            started.set()
            await release.wait()
        yield "ok"

    async with _serve(FunctionModel(stream_function=model)) as (conn, client, _):
        sid = await _new_session(conn, str(tmp_path))
        await conn.prompt(_prompt(sid, "first"))
        await asyncio.wait_for(started.wait(), TIMEOUT)

        # First submission and a concurrent retry with the same key while pending
        attempt1 = asyncio.create_task(
            conn.prompt(_prompt(sid, "dedup me", delivery="queue", idempotency_key="k-pending"))
        )
        await asyncio.sleep(0.03)
        attempt2 = asyncio.create_task(
            conn.prompt(_prompt(sid, "dedup me", delivery="queue", idempotency_key="k-pending"))
        )

        # Also test that cancelling a pending prompt does NOT burn its idempotencyKey
        await asyncio.sleep(0)
        cancelled_id, cancelled_req = await _send_prompt_with_id(
            conn,
            {
                "sessionId": sid,
                "delivery": "queue",
                "idempotencyKey": "k-reusable",
                "prompt": [{"type": "text", "text": "try 1"}],
            },
        )
        await asyncio.sleep(0.05)
        await conn.connection.cancel_request(cancelled_id)
        with pytest.raises(RequestError) as err:
            await asyncio.wait_for(cancelled_req, TIMEOUT)
        assert err.value.code == REQUEST_CANCELLED

        release.set()
        r1, r2 = await asyncio.wait_for(asyncio.gather(attempt1, attempt2), TIMEOUT)
        await client.next_idle()  # Turn 1
        await client.next_idle()  # Turn 2 ("dedup me" once)

        # Now reuse k-reusable after the earlier attempt was withdrawn before insertion
        reused = await conn.prompt(_prompt(sid, "try 2", idempotency_key="k-reusable"))
        await client.next_idle()

    assert r1.message_id == r2.message_id
    assert reused.message_id != r1.message_id
    assert turns == [["first"], ["dedup me"], ["try 2"]]
    assert [_user_msg_text(m) for m in client.of(v2.UserMessage)] == [
        "first",
        "dedup me",
        "try 2",
    ]


# --- Multimodal steer & slash command steer ---------------------------------------


async def test_multimodal_and_slash_command_steers_wait_for_next_turn(tmp_path: Any) -> None:
    """Multimodal prompts and local slash commands with delivery='steer' run after idle."""
    tool_started = asyncio.Event()
    release = asyncio.Event()
    step = 0

    async def work() -> str:
        """Tool during turn 1."""
        tool_started.set()
        await release.wait()
        return "done"

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        nonlocal step
        step += 1
        if step == 1:
            yield {0: DeltaToolCall(name="work", json_args="{}", tool_call_id="c1")}
        else:
            yield f"step {step}"

    async with _serve(FunctionModel(stream_function=model), tools=[work]) as (conn, client, _):
        sid = await _new_session(conn, str(tmp_path))
        await conn.prompt(_prompt(sid, "turn 1"))
        await asyncio.wait_for(tool_started.wait(), TIMEOUT)

        mm_task = asyncio.create_task(
            conn.prompt(
                v2.PromptRequest(
                    session_id=sid,
                    delivery="steer",
                    prompt=[
                        v2.TextContent(text="look at this"),
                        v2.ImageContent(data="iVBORw0KGgo=", mime_type="image/png"),
                    ],
                )
            )
        )
        cmd_task = asyncio.create_task(conn.prompt(_prompt(sid, "/help", delivery="steer")))
        await asyncio.sleep(0.05)

        release.set()
        idle1 = await client.next_idle()
        mm_resp, cmd_resp = await asyncio.wait_for(asyncio.gather(mm_task, cmd_task), TIMEOUT)
        idle2 = await client.next_idle()

    assert idle1.stop_reason == "end_turn"
    assert idle2.stop_reason == "end_turn"
    # Neither inserted mid-turn: both waited until after turn 1's idle
    idle1_idx = next(
        i for i, u in enumerate(client.updates) if isinstance(u, v2.IdleStateSessionUpdate)
    )
    mm_idx = next(
        i
        for i, u in enumerate(client.updates)
        if isinstance(u, v2.UserMessage) and u.message_id == mm_resp.message_id
    )
    cmd_idx = next(
        i
        for i, u in enumerate(client.updates)
        if isinstance(u, v2.UserMessage) and u.message_id == cmd_resp.message_id
    )
    assert idle1_idx < mm_idx < cmd_idx


# --- Child session refuses prompt with delivery -----------------------------------


async def test_child_session_refuses_prompt_with_delivery(tmp_path: Any) -> None:
    """Child subagent sessions continue to refuse session/prompt (-32602) even with delivery."""
    child_seen = asyncio.Event()
    release = asyncio.Event()
    child_id_box: list[str] = []

    class _ChildTrackingClient(_DeliveryClient):
        async def session_update(self, params: v2.UpdateSessionNotification) -> None:
            await super().session_update(params)
            if isinstance(params.update, v2.SubagentUpdate):
                child_id_box.append(params.update.session_id)
                child_seen.set()

    async def run_subagent(ctx: AgentContext) -> str:
        """Run a child subagent."""
        await ctx.events.emit_event(
            SubAgentEvent(
                source_name="helper",
                source_type="agent",
                event=RunStartedEvent(session_id="sub-1", run_id="r1", agent_name="helper"),
                parent_tool_call_id=ctx.tool_call_id,
            )
        )
        await release.wait()
        return "done"

    step = 0

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        nonlocal step
        step += 1
        if step == 1:
            yield {0: DeltaToolCall(name="run_subagent", json_args="{}", tool_call_id="c1")}
        else:
            yield "all done"

    storage = StorageConfig(providers=[SQLStorageConfig(url="sqlite+aiosqlite:///:memory:")])
    async with AgentPool(AgentsManifest(storage=storage)) as pool:
        agent = Agent(
            name="a",
            model=FunctionModel(stream_function=model),
            tools=[run_subagent],
            agent_pool=pool,
        )
        pool.register("a", agent)
        to_agent_send, to_agent_recv = anyio.create_memory_object_stream[bytes](100)
        to_client_send, to_client_recv = anyio.create_memory_object_stream[bytes](100)
        agent_conn = AgentSideConnection(
            lambda c: AgentPoolACPAgent(c, default_agent=agent, load_skills=False),
            _Writer(to_client_send),
            _Reader(to_agent_recv),
        )
        client = _ChildTrackingClient()
        client_conn = ClientSideConnection(client, _Writer(to_agent_send), _Reader(to_client_recv))
        try:
            sid = await _new_session(client_conn, str(tmp_path))
            await client_conn.prompt(_prompt(sid, "delegate"))
            await asyncio.wait_for(child_seen.wait(), TIMEOUT)
            with pytest.raises(RequestError) as err:
                await client_conn.prompt(_prompt(child_id_box[0], "hi child", delivery="steer"))
            assert err.value.code == INVALID_PARAMS
            release.set()
            await client.next_idle()
        finally:
            await client_conn.close()
            await agent_conn.close()
