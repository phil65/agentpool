"""Turns an agent's backend starts itself, and voice calls, as an ACP client sees them."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from aclientp import RequestError
from aclientp.schema import v2
from aclientp.v2.agent import AgentSideConnection
from aclientp.v2.client import ClientSideConnection
import anyio
from pydantic_ai import PartDeltaEvent, RunUsage, TextPartDelta
from pydantic_ai.models.function import AgentInfo, FunctionModel
import pytest

from agentpool import Agent, AgentPool, AgentsManifest
from agentpool.agents.base_agent import BaseAgent
from agentpool.agents.events import RunStartedEvent, StreamCompleteEvent
from agentpool.agents.realtime import RealtimeClosed, RealtimeTranscript
from agentpool.messaging import ChatMessage
from agentpool.turns import Turn, TurnCompleted
from agentpool.utils.time_utils import get_now
from agentpool_config.storage import SQLStorageConfig, StorageConfig
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent
from agentpool_server.acp_server.realtime import EVENT, START, STOP
from agentpool_server.acp_server.session import ACPSession
from agentpool_server.acp_server.v2_output import V2TurnOutput
from tests.servers.acp_server.test_v2_delivery import (
    TIMEOUT,
    _DeliveryClient,
    _init,
    _new_session,
    _prompt,
    _Reader,
    _user_msg_text,
    _Writer,
)


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator

    from pydantic_ai import ModelMessage

    from agentpool.agents.realtime import RealtimeEvent


class _Call:
    answer = "answer"

    def __init__(self, **options: Any) -> None:
        self.options = options
        self.queue: asyncio.Queue[RealtimeEvent] = asyncio.Queue()
        self.stopped = asyncio.Event()

    async def events(self) -> AsyncIterator[RealtimeEvent]:
        while True:
            event = await self.queue.get()
            yield event
            if isinstance(event, RealtimeClosed):
                return

    async def stop(self) -> None:
        self.stopped.set()
        self.queue.put_nowait(RealtimeClosed(reason="requested"))


class _VoiceAgent(Agent[None, str]):
    """An agent that can talk."""

    CAPABILITIES = replace(Agent.CAPABILITIES, realtime=True)
    calls: list[_Call]

    async def start_realtime(self, offer: str, **kwargs: Any) -> _Call:
        if offer == "refused":
            raise ValueError("no such codec")
        self.calls.append(call := _Call(offer=offer, **kwargs))
        return call


class _VoiceClient(_DeliveryClient):
    server_side: AgentSideConnection

    def __init__(self) -> None:
        super().__init__()
        self.realtime: asyncio.Queue[Any] = asyncio.Queue()

    async def ext_notification(self, method: str, params: Any) -> None:
        assert method == EVENT
        self.realtime.put_nowait(params)

    async def next_event(self) -> Any:
        return await asyncio.wait_for(self.realtime.get(), TIMEOUT)


async def _reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield "ok"


@asynccontextmanager
async def _serve(
    agent_type: type[Agent[None, str]] = _VoiceAgent,
) -> AsyncGenerator[tuple[ClientSideConnection, _VoiceClient, Any]]:
    storage = StorageConfig(providers=[SQLStorageConfig(url="sqlite+aiosqlite:///:memory:")])
    async with AgentPool(AgentsManifest(storage=storage)) as pool:
        model = FunctionModel(stream_function=_reply)
        agent: Any = agent_type(name="a", model=model, agent_pool=pool)
        agent.calls = []
        pool.register("a", agent)
        to_agent_send, to_agent_recv = anyio.create_memory_object_stream[bytes](200)
        to_client_send, to_client_recv = anyio.create_memory_object_stream[bytes](200)
        agent_conn = AgentSideConnection(
            lambda conn: AgentPoolACPAgent(conn, default_agent=agent, load_skills=False),
            _Writer(to_client_send),
            _Reader(to_agent_recv),
        )
        client = _VoiceClient()
        client.server_side = agent_conn
        conn = ClientSideConnection(client, _Writer(to_agent_send), _Reader(to_client_recv))
        try:
            yield conn, client, agent
        finally:
            await conn.close()
            await agent_conn.close()


async def _emit(agent: Any, session_id: str, event: Any) -> None:
    background = BaseAgent.BackgroundEvent(
        agent_name=agent.name, session_id=session_id, event=event, own_turn=True
    )
    await asyncio.wait_for(agent.background_event.emit(background), TIMEOUT)


async def _begin(agent: Any, session_id: str) -> None:
    await _emit(agent, session_id, RunStartedEvent(session_id=session_id, run_id="own"))
    delta = PartDeltaEvent(index=0, delta=TextPartDelta(content_delta="on it"))
    await _emit(agent, session_id, delta)


async def _end(agent: Any, session_id: str) -> None:
    message = ChatMessage[str](content="on it", role="assistant")
    turn = Turn[str](
        turn_id="own",
        session_id=session_id,
        node=agent.name,
        prompt=ChatMessage[str](content="", role="user"),
        outcome=TurnCompleted(),
        result=message,
        usage=RunUsage(),
        started_at=get_now(),
        duration=0.1,
    )
    await _emit(agent, session_id, StreamCompleteEvent(message=message, turn=turn))


async def _states(client: _VoiceClient) -> list[str]:
    await asyncio.sleep(0.05)
    states = (v2.RunningStateSessionUpdate, v2.IdleStateSessionUpdate)
    return [u.state for u in client.updates if isinstance(u, states)]


def _said(client: _VoiceClient) -> list[str]:
    return [_user_msg_text(message) for message in client.of(v2.UserMessage)]


async def test_it_is_the_sessions_turn(tmp_path: Any) -> None:
    async with _serve() as (conn, client, agent):
        sid = await _new_session(conn, str(tmp_path))
        await _begin(agent, sid)
        assert await _states(client) == ["running"]
        assert not client.idle_queue.qsize()
        await _end(agent, sid)
        idle = await client.next_idle()
        assert idle.stop_reason == "end_turn"
        # The next prompt has its own turn
        await conn.prompt(_prompt(sid, "hello"))
        await client.next_idle()
        assert await _states(client) == ["running", "idle", "running", "idle"]


async def test_a_queued_prompt_waits_for_its_end(tmp_path: Any) -> None:
    async with _serve() as (conn, client, agent):
        sid = await _new_session(conn, str(tmp_path))
        await _begin(agent, sid)
        prompt = asyncio.create_task(conn.prompt(_prompt(sid, "next", delivery="queue")))
        assert await _states(client) == ["running"]
        assert _said(client) == []
        await _end(agent, sid)
        await client.next_idle()
        await asyncio.wait_for(prompt, TIMEOUT)
        await client.next_idle()
        assert _said(client) == ["next"]


async def test_a_prompt_steers_it(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    steered: list[str] = []
    async with _serve() as (conn, client, agent):
        original = agent.steer

        async def steer(text: str, **kwargs: Any) -> Any:
            steered.append(text)
            return await original(text, **kwargs)

        monkeypatch.setattr(agent, "steer", steer)
        sid = await _new_session(conn, str(tmp_path))
        await _begin(agent, sid)
        prompt = asyncio.create_task(conn.prompt(_prompt(sid, "faster", delivery="steer")))
        await _states(client)
        assert steered == ["faster"]
        await _end(agent, sid)  # It didn't get there in time: the next turn takes it
        await asyncio.wait_for(prompt, TIMEOUT)


async def test_a_cancel_interrupts_it(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    interrupted = asyncio.Event()
    async with _serve() as (conn, client, agent):

        async def interrupt(**kwargs: Any) -> None:
            interrupted.set()

        monkeypatch.setattr(agent, "interrupt", interrupt)
        sid = await _new_session(conn, str(tmp_path))
        await _begin(agent, sid)
        await conn.cancel(v2.CancelSessionNotification(session_id=sid))
        await asyncio.wait_for(interrupted.wait(), TIMEOUT)
        await _end(agent, sid)
        await client.next_idle()
        await conn.prompt(_prompt(sid, "hello"))  # The cancel was for that turn only
        assert (await client.next_idle()).stop_reason == "end_turn"


async def test_one_that_was_cut_off(tmp_path: Any) -> None:
    async with _serve() as (conn, client, agent):
        sid = await _new_session(conn, str(tmp_path))
        await _begin(agent, sid)
        message = ChatMessage[str](content="", role="assistant")
        await _emit(agent, sid, StreamCompleteEvent(message=message))
        assert (await client.next_idle()).stop_reason == "cancelled"


async def test_one_that_cannot_be_shown_frees_the_session(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def start(self: V2TurnOutput) -> None:
        raise OSError("storage is gone")

    async with _serve() as (conn, client, agent):
        sid = await _new_session(conn, str(tmp_path))
        with monkeypatch.context() as patch:
            patch.setattr(V2TurnOutput, "start", start)
            await _begin(agent, sid)
        assert (await client.next_idle()).stop_reason == "error"
        await _end(agent, sid)
        await conn.prompt(_prompt(sid, "hello"))
        assert (await client.next_idle()).stop_reason == "end_turn"


async def test_one_beside_a_prompts_turn_keeps_its_message(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex goes on just as the prompt's turn starts: it waits for that turn's end."""
    claimed, go_on = asyncio.Event(), asyncio.Event()
    original = ACPSession._run_turns

    async def run_turns(self: ACPSession, *args: Any, **kwargs: Any) -> None:
        claimed.set()
        await go_on.wait()
        await original(self, *args, **kwargs)

    monkeypatch.setattr(ACPSession, "_run_turns", run_turns)
    async with _serve() as (conn, client, agent):
        sid = await _new_session(conn, str(tmp_path))
        await conn.prompt(_prompt(sid, "hello"))
        await asyncio.wait_for(claimed.wait(), TIMEOUT)
        await _begin(agent, sid)
        go_on.set()
        await client.next_idle()
        delta = PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=" still"))
        await _emit(agent, sid, delta)
        await _end(agent, sid)
        await _states(client)
        chunks = client.of(v2.AgentMessageChunk)
        texts = {c.content.text: c.message_id for c in chunks if c.content.type == "text"}
        assert texts["on it"] == texts[" still"]


async def test_closing_starts_no_queued_prompt(tmp_path: Any) -> None:
    """Also while hanging up takes its time."""
    async with _serve() as (conn, client, agent):
        sid = await _new_session(conn, str(tmp_path))
        await conn.connection.send_request(START, {"sessionId": sid, "sdp": "offer"})
        await _begin(agent, sid)
        prompt = asyncio.create_task(conn.prompt(_prompt(sid, "next", delivery="queue")))
        await _states(client)
        stop = agent.calls[0].stop

        async def slow_stop() -> None:
            await _end(agent, sid)
            await stop()

        agent.calls[0].stop = slow_stop
        await conn.close_session(v2.CloseSessionRequest(session_id=sid))
        with pytest.raises(RequestError):
            await asyncio.wait_for(prompt, TIMEOUT)
        assert _said(client) == []


async def test_no_client_sees_another_agents_turn_as_its_own(tmp_path: Any) -> None:
    async with _serve() as (conn, client, agent):
        sid = await _new_session(conn, str(tmp_path))
        started = RunStartedEvent(session_id=sid, run_id="own")
        background = BaseAgent.BackgroundEvent(
            agent_name="other", session_id=sid, event=started, own_turn=True
        )
        await agent.background_event.emit(background)
        assert await _states(client) == []


# --- voice calls ---------------------------------------------------------------------------


async def test_a_call(tmp_path: Any) -> None:
    async with _serve() as (conn, client, agent):
        sid = await _new_session(conn, str(tmp_path))
        start = {"sessionId": sid, "sdp": "offer"}
        assert await conn.connection.send_request(START, start) == {"sdp": "answer"}
        [call] = agent.calls
        assert call.options["offer"] == "offer"
        assert call.options["input_provider"] is not None
        call.queue.put_nowait(RealtimeTranscript(role="user", text="Hi", final=True))
        event = {"type": "transcript", "role": "user", "text": "Hi", "final": True}
        assert await client.next_event() == {"sessionId": sid, "event": event}

        with pytest.raises(RequestError, match="Invalid request"):  # One at a time
            await conn.connection.send_request(START, start)
        assert await conn.connection.send_request(STOP, {"sessionId": sid}) == {}
        assert call.stopped.is_set()
        closed = {"type": "closed", "reason": "requested"}
        assert await client.next_event() == {"sessionId": sid, "event": closed}
        await conn.connection.send_request(START, start)  # The next one
        assert len(agent.calls) == 2


async def test_a_call_that_ends_by_itself(tmp_path: Any) -> None:
    async with _serve() as (conn, client, agent):
        sid = await _new_session(conn, str(tmp_path))
        start = {"sessionId": sid, "sdp": "offer"}
        await conn.connection.send_request(START, start)
        agent.calls[0].queue.put_nowait(RealtimeClosed(reason="limit"))
        assert (await client.next_event())["event"]["reason"] == "limit"
        assert agent.calls[0].stopped.is_set()  # Cleaned up
        await conn.connection.send_request(START, start)


async def test_a_call_that_cannot_be_stopped(tmp_path: Any) -> None:
    async with _serve() as (conn, client, agent):
        sid = await _new_session(conn, str(tmp_path))
        start = {"sessionId": sid, "sdp": "offer"}
        await conn.connection.send_request(START, start)

        async def stop() -> None:
            raise OSError("gone")

        agent.calls[0].stop = stop
        async with asyncio.timeout(TIMEOUT):
            await conn.connection.send_request(STOP, {"sessionId": sid})
            assert (await client.next_event())["event"]["type"] == "closed"
            await conn.connection.send_request(START, start)


async def test_a_call_ends_with_its_connection(tmp_path: Any) -> None:
    async with _serve() as (conn, client, agent):
        sid = await _new_session(conn, str(tmp_path))
        await conn.connection.send_request(START, {"sessionId": sid, "sdp": "offer"})
        await conn.close()
        await client.server_side.close()
        await asyncio.wait_for(agent.calls[0].stopped.wait(), TIMEOUT)


@pytest.mark.parametrize(
    "params", [{"sdp": "offer"}, {"sessionId": "SID", "sdp": ""}, {"sessionId": "SID"}, None]
)
async def test_invalid_params(tmp_path: Any, params: Any) -> None:
    async with _serve() as (conn, _, _):
        sid = await _new_session(conn, str(tmp_path))
        if params and "sessionId" in params:
            params = {**params, "sessionId": sid}
        with pytest.raises(RequestError) as exc:
            await conn.connection.send_request(START, params)
        assert exc.value.code == -32602


async def test_a_call_the_agent_refuses(tmp_path: Any) -> None:
    async with _serve() as (conn, _, agent):
        sid = await _new_session(conn, str(tmp_path))
        with pytest.raises(RequestError) as exc:
            await conn.connection.send_request(START, {"sessionId": sid, "sdp": "refused"})
        assert "no such codec" in str(exc.value.data)
        await conn.connection.send_request(START, {"sessionId": sid, "sdp": "offer"})
        assert len(agent.calls) == 1


async def test_only_agents_that_can_talk_offer_it(tmp_path: Any) -> None:
    async with _serve() as (conn, _, _):
        capabilities = (await _init(conn)).capabilities
        assert capabilities is not None
        assert capabilities.field_meta == {"agentpool": {"realtime": {"transports": ["webrtc"]}}}
    async with _serve(Agent) as (conn, _, _):
        capabilities = (await _init(conn)).capabilities
        assert capabilities is not None
        assert not v2.is_set(capabilities.field_meta)
        sid = (await conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
        with pytest.raises(RequestError) as exc:
            await conn.connection.send_request(START, {"sessionId": sid, "sdp": "offer"})
        assert exc.value.code == -32601
