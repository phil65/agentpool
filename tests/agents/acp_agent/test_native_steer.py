"""Tests for native ACP v2 prompt delivery (``delivery: "steer"``) in ``ACPAgent``."""

import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
import json
from typing import TYPE_CHECKING, Any

from aclientp import RequestError
from aclientp.schema import v2
from aclientp.v2.agent import Agent as V2Agent, AgentSideConnection as V2AgentSideConnection
from aclientp.v2.client import Client as V2Client, ClientSideConnection as V2ClientSideConnection
import anyio
from anyio.abc import ByteReceiveStream, ByteSendStream
from pydantic import MISSING
from pydantic_ai import ModelRequest, PartDeltaEvent, TextPartDelta, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
import pytest

from agentpool import Agent, AgentPool, AgentsManifest
from agentpool.agents.acp_agent import ACPAgent
from agentpool.agents.events import (
    RunErrorEvent,
    SteerInsertedEvent,
    StreamCompleteEvent,
    ToolCallCompleteEvent,
)
from agentpool.agents.staged_content import is_injected
from agentpool_config.storage import SQLStorageConfig, StorageConfig
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence

    from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
    from pydantic_ai import ModelMessage


TIMEOUT = 5.0
REQUEST_CANCELLED = -32800


class _MemByteWriter(ByteSendStream):
    def __init__(self, send_stream: MemoryObjectSendStream[bytes]) -> None:
        self._send = send_stream

    async def send(self, item: bytes) -> None:
        await self._send.send(item)

    async def aclose(self) -> None:
        await self._send.aclose()


class _MemByteReader(ByteReceiveStream):
    def __init__(self, recv_stream: MemoryObjectReceiveStream[bytes]) -> None:
        self._recv = recv_stream
        self._buf = bytearray()

    async def receive(self, max_bytes: int = 65536) -> bytes:
        if not self._buf:
            try:
                chunk = await self._recv.receive()
            except anyio.ClosedResourceError as exc:
                raise anyio.EndOfStream from exc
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


@dataclass
class _HeldSteer:
    """One pending steer held on the fake v2 agent until safe point, turn end, or cancel."""

    text: str
    message_id: str
    blocks: list[v2.ContentBlock]
    resolved: asyncio.Event = field(default_factory=asyncio.Event)
    committing: bool = False
    cancelled: bool = False


class _DeliveryFakeV2Agent(V2Agent):
    """Configurable ACP v2 test agent implementing RFD #1261 ``delivery: "steer"``."""

    def __init__(
        self,
        conn: V2AgentSideConnection,
        *,
        advertise_steer: bool = True,
        advertise_queue: bool = True,
        response_before_user_message: bool = False,
        ignore_cancel_on_steer: bool = False,
        hold_turn_end_delay: float = 0.0,
        turn1_error: bool = False,
        has_safe_point: bool = True,
    ) -> None:
        self.conn = conn
        self.advertise_steer = advertise_steer
        self.advertise_queue = advertise_queue
        self.response_before_user_message = response_before_user_message
        self.ignore_cancel_on_steer = ignore_cancel_on_steer
        self.hold_turn_end_delay = hold_turn_end_delay
        self.turn1_error = turn1_error
        self.has_safe_point = has_safe_point

        self.received_prompts: list[tuple[str, str | None]] = []
        self.inserted_steers: list[str] = []
        self.turn2_prompts: list[list[str]] = []
        self.cancelled_sessions: list[str] = []

        self.turn_started = asyncio.Event()
        self.release_turn = asyncio.Event()
        self.steer_received = asyncio.Event()
        self.steer_count = 0

        self._turn_running = False
        self._cancel_requested = asyncio.Event()
        self._waiting_steers: list[_HeldSteer] = []
        self._msg_seq = 0
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def _next_msg_id(self) -> str:
        self._msg_seq += 1
        return f"msg-{self._msg_seq}"

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def initialize(self, params: v2.InitializeRequest) -> v2.InitializeResponse:
        delivery: v2.PromptDeliveryCapabilities | Any = MISSING
        if self.advertise_steer or self.advertise_queue:
            delivery = v2.PromptDeliveryCapabilities(
                steer=v2.PromptDeliverySteerCapabilities() if self.advertise_steer else MISSING,
                queue=v2.PromptDeliveryQueueCapabilities() if self.advertise_queue else MISSING,
            )
        return v2.InitializeResponse(
            protocol_version=2,
            info=v2.Implementation(name="delivery-fake-v2", version="2.0.0"),
            capabilities=v2.AgentCapabilities(
                session=v2.SessionCapabilities(
                    prompt=v2.PromptCapabilities(delivery=delivery),
                )
            ),
        )

    async def new_session(self, params: v2.NewSessionRequest) -> v2.NewSessionResponse:
        return v2.NewSessionResponse(session_id="s-1")

    async def cancel(self, params: v2.CancelSessionNotification) -> None:
        self.cancelled_sessions.append(params.session_id)
        self._cancel_requested.set()
        self.release_turn.set()

    async def prompt(self, params: v2.PromptRequest) -> v2.PromptResponse:
        text = "".join(b.text for b in params.prompt if isinstance(b, v2.TextContent))
        delivery = params.delivery if v2.is_set(params.delivery) else None
        self.received_prompts.append((text, delivery))
        msg_id = self._next_msg_id()

        if not self._turn_running:
            self._turn_running = True
            self._cancel_requested.clear()
            await self.conn.session_update(
                v2.UpdateSessionNotification(
                    session_id=params.session_id,
                    update=v2.UserMessage(message_id=msg_id, content=params.prompt),
                )
            )
            self._spawn(self._run_turn(params.session_id, text))
            return v2.PromptResponse(message_id=msg_id)

        if delivery != "steer" or not self.advertise_steer:
            raise RequestError.invalid_params({"details": f"Unsupported delivery: {delivery!r}"})

        held = _HeldSteer(text=text, message_id=msg_id, blocks=list(params.prompt))
        self._waiting_steers.append(held)
        self.steer_count += 1
        self.steer_received.set()

        try:
            await held.resolved.wait()
        except asyncio.CancelledError:
            if not held.committing and not self.ignore_cancel_on_steer:
                held.cancelled = True
                if held in self._waiting_steers:
                    self._waiting_steers.remove(held)
                raise
            # Lost the cancel race: already committing (or configured to lose race)
            await asyncio.shield(held.resolved.wait())
            if (task := asyncio.current_task()) is not None:
                task.uncancel()
        return v2.PromptResponse(message_id=held.message_id)

    async def _commit_steer(self, session_id: str, held: _HeldSteer) -> None:
        held.committing = True
        self.inserted_steers.append(held.text)
        if self.response_before_user_message:
            held.resolved.set()
            await asyncio.sleep(0)
            await self.conn.session_update(
                v2.UpdateSessionNotification(
                    session_id=session_id,
                    update=v2.UserMessage(message_id=held.message_id, content=held.blocks),
                )
            )
        else:
            await self.conn.session_update(
                v2.UpdateSessionNotification(
                    session_id=session_id,
                    update=v2.UserMessage(message_id=held.message_id, content=held.blocks),
                )
            )
            held.resolved.set()

    async def _run_turn(self, session_id: str, initial_text: str) -> None:
        try:
            await self.conn.session_update(
                v2.UpdateSessionNotification(
                    session_id=session_id, update=v2.RunningStateSessionUpdate()
                )
            )
            if self.has_safe_point:
                await self.conn.session_update(
                    v2.UpdateSessionNotification(
                        session_id=session_id,
                        update=v2.ToolCallSessionUpdate(
                            tool_call_id="tc-1",
                            name="work",
                            title="Working",
                            status="in_progress",
                        ),
                    )
                )
                self.turn_started.set()
                await self.release_turn.wait()
                if self._cancel_requested.is_set():
                    await self.conn.session_update(
                        v2.UpdateSessionNotification(
                            session_id=session_id,
                            update=v2.ToolCallSessionUpdate(
                                tool_call_id="tc-1", status="cancelled"
                            ),
                        )
                    )
                    await self.conn.session_update(
                        v2.UpdateSessionNotification(
                            session_id=session_id,
                            update=v2.IdleStateSessionUpdate(stop_reason="cancelled"),
                        )
                    )
                else:
                    await self.conn.session_update(
                        v2.UpdateSessionNotification(
                            session_id=session_id,
                            update=v2.ToolCallSessionUpdate(
                                tool_call_id="tc-1", status="completed", raw_output="tool-done"
                            ),
                        )
                    )
                    # Safe point: insert all waiting steers in arrival order
                    steers = [s for s in self._waiting_steers if not s.cancelled]
                    self._waiting_steers.clear()
                    for steer in steers:
                        await self._commit_steer(session_id, steer)
                    reply = (
                        f"steered:{','.join(s.text for s in steers)}"
                        if steers
                        else f"reply:{initial_text}"
                    )
                    await self.conn.session_update(
                        v2.UpdateSessionNotification(
                            session_id=session_id,
                            update=v2.AgentMessageChunk(
                                message_id=self._next_msg_id(),
                                content=v2.TextContent(text=reply),
                            ),
                        )
                    )
                    await self.conn.session_update(
                        v2.UpdateSessionNotification(
                            session_id=session_id,
                            update=v2.IdleStateSessionUpdate(
                                stop_reason="end_turn",
                                usage=v2.Usage(total_tokens=15, input_tokens=10, output_tokens=5),
                            ),
                        )
                    )
            else:
                # No safe point in Turn 1: emits Turn 1 text and goes idle directly
                self.turn_started.set()
                await self.release_turn.wait()
                if not self.turn1_error:
                    await self.conn.session_update(
                        v2.UpdateSessionNotification(
                            session_id=session_id,
                            update=v2.AgentMessageChunk(
                                message_id=self._next_msg_id(),
                                content=v2.TextContent(text=f"turn1:{initial_text}"),
                            ),
                        )
                    )
                    await self.conn.session_update(
                        v2.UpdateSessionNotification(
                            session_id=session_id,
                            update=v2.IdleStateSessionUpdate(
                                stop_reason="end_turn",
                                usage=v2.Usage(total_tokens=15, input_tokens=10, output_tokens=5),
                            ),
                        )
                    )
                else:
                    await self.conn.session_update(
                        v2.UpdateSessionNotification(
                            session_id=session_id,
                            update=v2.IdleStateSessionUpdate(
                                stop_reason="error",
                                error=v2.Error(code=-32000, message="turn1 failed"),
                                usage=v2.Usage(total_tokens=12, input_tokens=10, output_tokens=2),
                            ),
                        )
                    )

            # Optional delay before promoting waiting steers to Turn 2 (lets $/cancel_request win)
            if self.hold_turn_end_delay > 0:
                await asyncio.sleep(self.hold_turn_end_delay)

            # RFD #1261 "Turn ends first": remaining steers start Turn 2 together
            next_steers = [s for s in self._waiting_steers if not s.cancelled]
            self._waiting_steers.clear()
            if next_steers:
                self.turn2_prompts.append([s.text for s in next_steers])
                for steer in next_steers:
                    await self._commit_steer(session_id, steer)
                await self.conn.session_update(
                    v2.UpdateSessionNotification(
                        session_id=session_id, update=v2.RunningStateSessionUpdate()
                    )
                )
                await self.conn.session_update(
                    v2.UpdateSessionNotification(
                        session_id=session_id,
                        update=v2.AgentMessageChunk(
                            message_id=self._next_msg_id(),
                            content=v2.TextContent(
                                text=f"turn2:{','.join(s.text for s in next_steers)}"
                            ),
                        ),
                    )
                )
                await self.conn.session_update(
                    v2.UpdateSessionNotification(
                        session_id=session_id,
                        update=v2.IdleStateSessionUpdate(
                            stop_reason="end_turn",
                            usage=v2.Usage(total_tokens=28, input_tokens=20, output_tokens=8),
                        ),
                    )
                )
        finally:
            self._turn_running = False


@asynccontextmanager
async def _connected_acp_agent(
    **fake_kwargs: Any,
) -> AsyncGenerator[tuple[ACPAgent[None], _DeliveryFakeV2Agent]]:
    (c_reader, c_writer), (s_reader, s_writer) = _pipe_pair()
    server_agent: _DeliveryFakeV2Agent | None = None

    def make_server(conn: V2AgentSideConnection) -> _DeliveryFakeV2Agent:
        nonlocal server_agent
        server_agent = _DeliveryFakeV2Agent(conn, **fake_kwargs)
        return server_agent

    server_conn = V2AgentSideConnection(make_server, s_writer, s_reader)
    agent = ACPAgent(command="true", name="acp-steer-test", cwd="/tmp", enable_logging=False)
    try:
        assert agent.capabilities.native_steer is False  # Before initialize
        await agent._initialize(c_reader, c_writer)
        await agent._create_session()
        assert server_agent is not None
        yield agent, server_agent
    finally:
        await agent._cleanup()
        await server_conn.close()


# --- Capability detection ---------------------------------------------------------


async def test_capabilities_native_steer_reflects_remote_delivery_steer() -> None:
    """``capabilities.native_steer`` is True only when remote advertises ``delivery.steer``."""
    async with _connected_acp_agent(advertise_steer=True, advertise_queue=False) as (agent, _):
        assert agent.capabilities.native_steer is True

    async with _connected_acp_agent(advertise_steer=False, advertise_queue=True) as (agent, fake):
        assert agent.capabilities.native_steer is False
        events: list[Any] = []

        async def run() -> None:
            events.extend([e async for e in agent.run_stream("initial")])

        task = asyncio.create_task(run())
        await asyncio.wait_for(fake.turn_started.wait(), TIMEOUT)
        handle = await agent.steer("no native steer", fallback_to_queue=False)
        assert handle.outcome == "not_inserted"
        # Queue-only remote receives no steer prompt
        assert fake.received_prompts == [("initial", None)]
        fake.release_turn.set()
        await asyncio.wait_for(task, TIMEOUT)


# --- Insertion & event ordering ---------------------------------------------------


@pytest.mark.parametrize("response_before_user_message", [False, True])
async def test_native_steer_at_safe_point_preserves_event_order(
    response_before_user_message: bool,
) -> None:
    """Multiple steers enter in order between tool completion and the adjusted reply."""
    async with _connected_acp_agent(response_before_user_message=response_before_user_message) as (
        agent,
        fake,
    ):
        events: list[Any] = []

        async def run() -> None:
            events.extend([e async for e in agent.run_stream("start")])

        task = asyncio.create_task(run())
        await asyncio.wait_for(fake.turn_started.wait(), TIMEOUT)

        h1 = await agent.steer("first steer", fallback_to_queue=False)
        h2 = await agent.steer("second steer", fallback_to_queue=False)
        assert not h1.done
        assert not h2.done

        fake.release_turn.set()
        await asyncio.wait_for(task, TIMEOUT)

        assert await h1.wait() == "inserted"
        assert await h2.wait() == "inserted"
        assert await h1.withdraw() is False

        # Only delivery="steer" is ever sent (never "queue")
        assert fake.received_prompts == [
            ("start", None),
            ("first steer", "steer"),
            ("second steer", "steer"),
        ]

        steer_events = [e for e in events if isinstance(e, SteerInsertedEvent)]
        assert [(e.steer_id, e.text) for e in steer_events] == [
            (h1.steer_id, "first steer"),
            (h2.steer_id, "second steer"),
        ]

        tool_done_idx = next(
            i for i, e in enumerate(events) if isinstance(e, ToolCallCompleteEvent)
        )
        s1_idx = next(
            i
            for i, e in enumerate(events)
            if isinstance(e, SteerInsertedEvent) and e.text == "first steer"
        )
        s2_idx = next(
            i
            for i, e in enumerate(events)
            if isinstance(e, SteerInsertedEvent) and e.text == "second steer"
        )
        reply_idx = next(
            i
            for i, e in enumerate(events)
            if isinstance(e, PartDeltaEvent) and isinstance(e.delta, TextPartDelta)
        )
        assert tool_done_idx < s1_idx < s2_idx < reply_idx

        complete = next(e for e in events if isinstance(e, StreamCompleteEvent))
        assert complete.message.content == "steered:first steer,second steer"
        user_prompts = [
            part.content
            for msg in complete.message.messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, UserPromptPart)
        ]
        assert "first steer" in user_prompts
        assert "second steer" in user_prompts


# --- Withdrawal before / after insertion -----------------------------------------


async def test_withdraw_before_insertion_cancels_with_32800() -> None:
    """``withdraw()`` sends ``$/cancel_request`` and returns True when remote answers -32800."""
    async with _connected_acp_agent() as (agent, fake):
        events: list[Any] = []

        async def run() -> None:
            events.extend([e async for e in agent.run_stream("start")])

        task = asyncio.create_task(run())
        await asyncio.wait_for(fake.turn_started.wait(), TIMEOUT)

        h_drop = await agent.steer("drop me", fallback_to_queue=False)
        h_keep = await agent.steer("keep me", fallback_to_queue=False)

        assert await h_drop.withdraw() is True
        assert h_drop.outcome == "withdrawn"

        fake.release_turn.set()
        await asyncio.wait_for(task, TIMEOUT)

        assert await h_keep.wait() == "inserted"
        steer_events = [e for e in events if isinstance(e, SteerInsertedEvent)]
        assert [(e.steer_id, e.text) for e in steer_events] == [(h_keep.steer_id, "keep me")]
        assert fake.inserted_steers == ["keep me"]


async def test_withdraw_returns_false_when_remote_already_inserted() -> None:
    """When ``$/cancel_request`` loses the race and remote answers messageId, withdraw is False."""
    async with _connected_acp_agent(ignore_cancel_on_steer=True) as (agent, fake):
        events: list[Any] = []

        async def run() -> None:
            events.extend([e async for e in agent.run_stream("start")])

        task = asyncio.create_task(run())
        await asyncio.wait_for(fake.turn_started.wait(), TIMEOUT)

        handle = await agent.steer("too late to withdraw", fallback_to_queue=False)
        withdraw_task = asyncio.create_task(handle.withdraw())
        await asyncio.sleep(0.02)
        fake.release_turn.set()

        assert await asyncio.wait_for(withdraw_task, TIMEOUT) is False
        await asyncio.wait_for(task, TIMEOUT)

        assert handle.outcome == "inserted"
        steer_events = [e for e in events if isinstance(e, SteerInsertedEvent)]
        assert [(e.steer_id, e.text) for e in steer_events] == [
            (handle.steer_id, "too late to withdraw")
        ]


# --- Turn-end edge case -----------------------------------------------------------


async def test_turn_end_withdraw_wins_race_resolves_not_inserted() -> None:
    """When ``$/cancel_request`` on ``idle_1`` wins (-32800), turn ends cleanly without Turn 2."""
    async with _connected_acp_agent(has_safe_point=False, hold_turn_end_delay=0.1) as (agent, fake):
        events: list[Any] = []

        async def run() -> None:
            events.extend([e async for e in agent.run_stream("start")])

        task = asyncio.create_task(run())
        await asyncio.wait_for(fake.turn_started.wait(), TIMEOUT)

        handle = await agent.steer("late steer", fallback_to_queue=False)
        fake.release_turn.set()
        await asyncio.wait_for(task, TIMEOUT)

        assert handle.outcome == "not_inserted"
        assert fake.turn2_prompts == []
        assert [e for e in events if isinstance(e, SteerInsertedEvent)] == []
        complete = next(e for e in events if isinstance(e, StreamCompleteEvent))
        assert complete.message.content == "turn1:start"
        assert complete.message.usage.input_tokens == 10
        assert complete.message.usage.output_tokens == 5


async def test_turn_end_withdraw_loses_race_absorbs_turn2_and_accumulates_usage() -> None:
    """When remote already promoted steer to Turn 2 after ``idle_1``, ACPAgent absorbs Turn 2."""
    async with _connected_acp_agent(has_safe_point=False, hold_turn_end_delay=0.0) as (agent, fake):
        events: list[Any] = []

        async def run() -> None:
            events.extend([e async for e in agent.run_stream("start")])

        task = asyncio.create_task(run())
        await asyncio.wait_for(fake.turn_started.wait(), TIMEOUT)

        handle = await agent.steer("follow up", fallback_to_queue=False)
        fake.release_turn.set()
        await asyncio.wait_for(task, TIMEOUT)

        assert handle.outcome == "inserted"
        assert fake.turn2_prompts == [["follow up"]]

        steer_events = [e for e in events if isinstance(e, SteerInsertedEvent)]
        assert [(e.steer_id, e.text) for e in steer_events] == [(handle.steer_id, "follow up")]

        # Ordering: Turn 1 text -> SteerInsertedEvent -> Turn 2 text -> StreamCompleteEvent
        t1_idx = next(
            i
            for i, e in enumerate(events)
            if isinstance(e, PartDeltaEvent)
            and isinstance(e.delta, TextPartDelta)
            and "turn1:start" in e.delta.content_delta
        )
        steer_idx = next(i for i, e in enumerate(events) if isinstance(e, SteerInsertedEvent))
        t2_idx = next(
            i
            for i, e in enumerate(events)
            if isinstance(e, PartDeltaEvent)
            and isinstance(e.delta, TextPartDelta)
            and "turn2:follow up" in e.delta.content_delta
        )
        assert t1_idx < steer_idx < t2_idx

        complete = next(e for e in events if isinstance(e, StreamCompleteEvent))
        assert complete.message.content == "turn1:startturn2:follow up"
        # Summed usage from idle_1 (10 in / 5 out) + idle_2 (20 in / 8 out)
        assert complete.message.usage.input_tokens == 30
        assert complete.message.usage.output_tokens == 13


async def test_turn_end_error_on_idle1_emits_run_error_and_idle2_decides_outcome() -> None:
    """Error on ``idle_1`` emits inline ``RunErrorEvent`` while ``idle_2`` sets finish_reason."""
    async with _connected_acp_agent(
        has_safe_point=False, turn1_error=True, hold_turn_end_delay=0.0
    ) as (agent, fake):
        events: list[Any] = []

        async def run() -> None:
            events.extend([e async for e in agent.run_stream("boom")])

        task = asyncio.create_task(run())
        await asyncio.wait_for(fake.turn_started.wait(), TIMEOUT)

        handle = await agent.steer("recover", fallback_to_queue=False)
        fake.release_turn.set()
        await asyncio.wait_for(task, TIMEOUT)

        assert handle.outcome == "inserted"
        run_errors = [e for e in events if isinstance(e, RunErrorEvent)]
        assert len(run_errors) == 1
        assert run_errors[0].message == "turn1 failed"
        err_idx = next(i for i, e in enumerate(events) if isinstance(e, RunErrorEvent))
        t2_idx = next(
            i
            for i, e in enumerate(events)
            if isinstance(e, PartDeltaEvent)
            and isinstance(e.delta, TextPartDelta)
            and "turn2:recover" in e.delta.content_delta
        )
        assert err_idx < t2_idx
        complete = next(e for e in events if isinstance(e, StreamCompleteEvent))
        assert complete.message.finish_reason == "stop"
        assert complete.message.usage.input_tokens == 30
        assert complete.message.usage.output_tokens == 10


async def test_interrupt_withdraws_pending_steers_before_session_cancel() -> None:
    """``interrupt()`` withdraws pending steers via ``$/cancel_request`` before cancel."""
    async with _connected_acp_agent(has_safe_point=True) as (agent, fake):
        events: list[Any] = []

        async def run() -> None:
            events.extend([e async for e in agent.run_stream("long")])

        task = asyncio.create_task(run())
        await asyncio.wait_for(fake.turn_started.wait(), TIMEOUT)

        handle = await agent.steer("do not auto-start", fallback_to_queue=False)
        await agent.interrupt()
        await asyncio.wait_for(task, TIMEOUT)

        assert handle.outcome == "not_inserted"
        assert fake.cancelled_sessions == ["s-1"]
        assert fake.turn2_prompts == []
        assert [e for e in events if isinstance(e, SteerInsertedEvent)] == []


def _burst_frames(steer_req_id: int) -> list[dict[str, Any]]:
    """Build Turn 1 + idle_1 + Turn 2 + idle_2 JSON-RPC frames to send in a single chunk."""

    def _upd(update: dict[str, Any]) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": "s-burst", "update": update},
        }

    return [
        _upd({
            "sessionUpdate": "agent_message_chunk",
            "messageId": "a-1",
            "content": {"type": "text", "text": "part1|"},
        }),
        _upd({
            "sessionUpdate": "state_update",
            "state": "idle",
            "stopReason": "end_turn",
            "usage": {"totalTokens": 10, "inputTokens": 6, "outputTokens": 4},
        }),
        _upd({
            "sessionUpdate": "user_message",
            "messageId": "m-steer",
            "content": [{"type": "text", "text": "burst-steer"}],
        }),
        {"jsonrpc": "2.0", "id": steer_req_id, "result": {"messageId": "m-steer"}},
        _upd({"sessionUpdate": "state_update", "state": "running"}),
        _upd({
            "sessionUpdate": "agent_message_chunk",
            "messageId": "a-2",
            "content": {"type": "text", "text": "part2"},
        }),
        _upd({
            "sessionUpdate": "state_update",
            "state": "idle",
            "stopReason": "end_turn",
            "usage": {"totalTokens": 20, "inputTokens": 12, "outputTokens": 8},
        }),
    ]


async def _run_burst_raw_server(
    s_reader: ByteReceiveStream,
    s_writer: ByteSendStream,
    prompt_started: asyncio.Event,
    steer_req_id: asyncio.Future[int],
    send_burst: asyncio.Event,
) -> None:
    """Minimal raw JSON-RPC server emitting Turn 1 + idle_1 + Turn 2 + idle_2 in one chunk."""
    buf = bytearray()

    async def read_msg() -> dict[str, Any]:
        while b"\n" not in buf:
            buf.extend(await s_reader.receive())
        line, rest = buf.split(b"\n", 1)
        buf[:] = rest
        return json.loads(line.decode())

    async def write_msgs(*msgs: dict[str, Any]) -> None:
        await s_writer.send(b"".join(json.dumps(m).encode() + b"\n" for m in msgs))

    init_req = await read_msg()
    await write_msgs({
        "jsonrpc": "2.0",
        "id": init_req["id"],
        "result": {
            "protocolVersion": 2,
            "info": {"name": "burst-raw", "version": "2.0"},
            "capabilities": {"session": {"prompt": {"delivery": {"steer": {}}}}},
        },
    })
    new_req = await read_msg()
    await write_msgs({
        "jsonrpc": "2.0",
        "id": new_req["id"],
        "result": {"sessionId": "s-burst"},
    })
    p1 = await read_msg()
    await write_msgs(
        {"jsonrpc": "2.0", "id": p1["id"], "result": {"messageId": "m-init"}},
        {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "s-burst",
                "update": {"sessionUpdate": "state_update", "state": "running"},
            },
        },
    )
    prompt_started.set()
    p2 = await read_msg()
    steer_req_id.set_result(p2["id"])
    await send_burst.wait()
    await write_msgs(*_burst_frames(p2["id"]))


async def test_two_idles_in_same_read_burst_are_not_dropped() -> None:
    """Two ``state_update: idle`` frames arriving in one byte chunk both stay in FIFO order."""
    (c_reader, c_writer), (s_reader, s_writer) = _pipe_pair()
    steer_req_id: asyncio.Future[int] = asyncio.get_running_loop().create_future()
    prompt_started = asyncio.Event()
    send_burst = asyncio.Event()

    server_task = asyncio.create_task(
        _run_burst_raw_server(s_reader, s_writer, prompt_started, steer_req_id, send_burst)
    )
    agent = ACPAgent(command="true", name="burst-test", cwd="/tmp", enable_logging=False)
    try:
        await agent._initialize(c_reader, c_writer)
        await agent._create_session()
        events: list[Any] = []

        async def run() -> None:
            events.extend([e async for e in agent.run_stream("go")])

        run_task = asyncio.create_task(run())
        await asyncio.wait_for(prompt_started.wait(), TIMEOUT)
        handle = await agent.steer("burst-steer", fallback_to_queue=False)
        await asyncio.wait_for(steer_req_id, TIMEOUT)
        send_burst.set()
        await asyncio.wait_for(run_task, TIMEOUT)

        assert handle.outcome == "inserted"
        steer_events = [e for e in events if isinstance(e, SteerInsertedEvent)]
        assert [(e.steer_id, e.text) for e in steer_events] == [(handle.steer_id, "burst-steer")]
        complete = next(e for e in events if isinstance(e, StreamCompleteEvent))
        assert complete.message.content == "part1|part2"
        assert complete.message.usage.input_tokens == 18
        assert complete.message.usage.output_tokens == 12
    finally:
        await agent._cleanup()
        server_task.cancel()
        with suppress(asyncio.CancelledError):
            await server_task


# --- End-to-end nested: serve-acp -> ACPAgent -> serve-acp -> native agent -------


class _OuterTestClient(V2Client):
    """Records updates from the outer ``AgentPoolACPAgent``."""

    def __init__(self) -> None:
        self.updates: list[v2.SessionUpdate] = []
        self.idle_queue: asyncio.Queue[v2.IdleStateSessionUpdate] = asyncio.Queue()

    async def session_update(self, params: v2.UpdateSessionNotification) -> None:
        self.updates.append(params.update)
        if isinstance(params.update, v2.IdleStateSessionUpdate):
            self.idle_queue.put_nowait(params.update)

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
async def _nested_acp_stack(
    model: FunctionModel,
    tools: Sequence[Callable[..., Any]] = (),
    *,
    cwd: str = "/tmp",
) -> AsyncGenerator[tuple[V2ClientSideConnection, _OuterTestClient, str]]:
    """Wire: OuterClient -> outer serve-acp -> ACPAgent -> inner serve-acp -> native Agent."""
    inner_storage = StorageConfig(providers=[SQLStorageConfig(url="sqlite+aiosqlite:///:memory:")])
    outer_storage = StorageConfig(providers=[SQLStorageConfig(url="sqlite+aiosqlite:///:memory:")])
    async with (
        AgentPool(AgentsManifest(storage=inner_storage)) as inner_pool,
        AgentPool(AgentsManifest(storage=outer_storage)) as outer_pool,
    ):
        inner_native = Agent(
            name="inner-native",
            model=model,
            tools=list(tools),
            agent_pool=inner_pool,
        )
        inner_pool.register("inner-native", inner_native)

        (acp_c_reader, acp_c_writer), (inner_s_reader, inner_s_writer) = _pipe_pair()
        inner_server_conn = V2AgentSideConnection(
            lambda conn: AgentPoolACPAgent(conn, default_agent=inner_native, load_skills=False),
            inner_s_writer,
            inner_s_reader,
        )

        nested_acp = ACPAgent(
            command="true",
            name="nested-acp",
            cwd=cwd,
            agent_pool=outer_pool,
            enable_logging=False,
        )
        await nested_acp._initialize(acp_c_reader, acp_c_writer)
        await nested_acp._create_session()
        assert nested_acp.capabilities.native_steer is True
        outer_pool.register("nested-acp", nested_acp)

        (outer_c_reader, outer_c_writer), (outer_s_reader, outer_s_writer) = _pipe_pair()
        outer_server_conn = V2AgentSideConnection(
            lambda conn: AgentPoolACPAgent(conn, default_agent=nested_acp, load_skills=False),
            outer_s_writer,
            outer_s_reader,
        )
        outer_client = _OuterTestClient()
        outer_client_conn = V2ClientSideConnection(outer_client, outer_c_writer, outer_c_reader)
        try:
            await outer_client_conn.initialize(
                v2.InitializeRequest(
                    protocol_version=2,
                    info=v2.Implementation(name="outer-test-client", version="0.1"),
                )
            )
            sess = await outer_client_conn.new_session(v2.NewSessionRequest(cwd=cwd))
            yield outer_client_conn, outer_client, sess.session_id
        finally:
            await outer_client_conn.close()
            await outer_server_conn.close()
            await nested_acp._cleanup()
            await inner_server_conn.close()


async def test_e2e_nested_serve_acp_mid_turn_steer_and_withdrawal(tmp_path: Any) -> None:
    """E2E: outer serve-acp -> ACPAgent -> inner serve-acp steers mid-turn and withdraws cleanly."""
    tool_started = asyncio.Event()
    release = asyncio.Event()
    seen_steps: list[list[str]] = []

    async def slow_tool() -> str:
        """Blocks until released."""
        tool_started.set()
        await release.wait()
        return "tool-ok"

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        seen_steps.append(_user_texts([messages[-1]]))
        if len(seen_steps) == 1:
            yield {0: DeltaToolCall(name="slow_tool", json_args="{}", tool_call_id="c1")}
        else:
            yield "nested adjusted reply"

    async with _nested_acp_stack(
        FunctionModel(stream_function=model), tools=[slow_tool], cwd=str(tmp_path)
    ) as (conn, client, sid):
        p1 = await conn.prompt(
            v2.PromptRequest(session_id=sid, prompt=[v2.TextContent(text="initial")])
        )
        await asyncio.wait_for(tool_started.wait(), TIMEOUT)

        # Send two steers: withdraw the first via $/cancel_request, keep the second
        drop_req_id = conn.connection._next_request_id
        drop_task = asyncio.create_task(
            conn.connection.send_request(
                "session/prompt",
                {
                    "sessionId": sid,
                    "delivery": "steer",
                    "prompt": [{"type": "text", "text": "withdraw me"}],
                },
            )
        )
        while conn.connection._next_request_id == drop_req_id:
            await asyncio.sleep(0)
        keep_task = asyncio.create_task(
            conn.prompt(
                v2.PromptRequest(
                    session_id=sid,
                    prompt=[v2.TextContent(text="keep nested steer")],
                    delivery="steer",
                )
            )
        )
        await asyncio.sleep(0.05)

        await conn.connection.cancel_request(drop_req_id)
        with pytest.raises(RequestError) as exc_info:
            await asyncio.wait_for(drop_task, TIMEOUT)
        assert exc_info.value.code == REQUEST_CANCELLED

        release.set()
        kept_resp = await asyncio.wait_for(keep_task, TIMEOUT)
        idle = await client.next_idle()

        assert idle.stop_reason == "end_turn"
        assert kept_resp.message_id != p1.message_id
        # Exactly one idle on the outer wire (steer folded into running turn)
        assert len(client.of(v2.IdleStateSessionUpdate)) == 1
        assert [_user_msg_text(m) for m in client.of(v2.UserMessage)] == [
            "initial",
            "keep nested steer",
        ]
        # Inner native model saw initial in step 1 and only the kept steer in step 2
        assert len(seen_steps) == 2
        assert seen_steps[0] == ["initial"]
        assert any("keep nested steer" in t for t in seen_steps[1])
        assert all("withdraw me" not in t for t in seen_steps[1])


async def test_e2e_nested_serve_acp_turn_end_race_no_double_insertion(tmp_path: Any) -> None:
    """E2E: steer missing Turn 1's safe point on inner serve-acp is never inserted twice."""
    turn1_started = asyncio.Event()
    release = asyncio.Event()
    calls: list[list[str]] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        texts = _user_texts([messages[-1]])
        calls.append(texts)
        if len(calls) == 1:
            turn1_started.set()
            await release.wait()
            yield "first answer"
        else:
            yield f"second answer for {texts}"

    async with _nested_acp_stack(FunctionModel(stream_function=model), cwd=str(tmp_path)) as (
        conn,
        client,
        sid,
    ):
        await conn.prompt(v2.PromptRequest(session_id=sid, prompt=[v2.TextContent(text="first")]))
        await asyncio.wait_for(turn1_started.wait(), TIMEOUT)

        steer_task = asyncio.create_task(
            conn.prompt(
                v2.PromptRequest(
                    session_id=sid,
                    prompt=[v2.TextContent(text="late nested steer")],
                    delivery="steer",
                )
            )
        )
        await asyncio.sleep(0.05)
        release.set()

        steer_resp = await asyncio.wait_for(steer_task, TIMEOUT)
        idle = await client.next_idle()
        # Wait briefly to confirm no stray third turn or duplicate insertion occurs
        await asyncio.sleep(0.05)

        assert steer_resp.message_id
        assert idle.stop_reason == "end_turn"
        # Inner model saw "first" once and "late nested steer" EXACTLY ONCE (no double insertion!)
        assert calls == [["first"], ["late nested steer"]]
        assert [_user_msg_text(m) for m in client.of(v2.UserMessage)] == [
            "first",
            "late nested steer",
        ]
        all_text = "".join(
            u.content.text
            for u in client.of(v2.AgentMessageChunk)
            if isinstance(u.content, v2.TextContent)
        )
        assert "first answer" in all_text
        assert "second answer" in all_text
