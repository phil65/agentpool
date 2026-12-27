"""Prompts another client of the OpenCode server sends to a session of ours (#151)."""

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

from aclientp.schema import v2
import httpx2
from pydantic_ai import TextPart, TextPartDelta, UserPromptPart

from agentpool import AgentPool
from agentpool.agents.events import (
    PartDeltaEvent,
    PartStartEvent,
    StreamCompleteEvent,
    UserMessageEvent,
)
from agentpool.agents.opencode_v2_agent import OpenCodeV2Agent
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent
from agentpool_server.opencode_v2_server.run_converter import RunEventConverter
from opencode_v2_sdk.client import OpenCodeV2Client
from opencode_v2_sdk.models import (
    ModelRef,
    SessionInboxDelivered,
    SessionInboxEnqueued,
    SessionInboxEnqueuedData,
    SessionStepStarted,
    SessionTextEnded,
    SessionTextEndedData,
)
from tests.agents.opencode_v2_agent.test_opencode_v2_agent import _FakeV2Server


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from pydantic import BaseModel

    from agentpool.agents.base_agent import BaseAgent


@asynccontextmanager
async def _agent(server: _FakeV2Server) -> AsyncIterator[OpenCodeV2Agent]:
    transport = httpx2.MockTransport(server.handle)
    async with httpx2.AsyncClient(base_url="http://v2.test", transport=transport) as http:
        client = OpenCodeV2Client("http://v2.test", http_client=http)
        pool = AgentPool()
        agent = OpenCodeV2Agent(name="oc", client=client, agent_pool=pool)
        pool.register("oc", agent)
        async with pool, agent:
            yield agent


def _push(server: _FakeV2Server, *events: tuple[str, dict[str, Any]]) -> None:
    for number, (kind, data) in enumerate(events):
        durable = kind != "text.delta"  # Deltas have no sequence number
        origin: dict[str, Any] = {"durable": {"aggregateID": "ses_1", "seq": 10 + number}}
        server.push_event({
            "id": f"evt_{number}",
            "created": 1000,
            "type": f"session.{kind}",
            "data": {"sessionID": "ses_1", **data},
            **(origin if durable else {"location": {"directory": "/work"}}),
        })


def _enqueued(inbox_id: str, text: str) -> tuple[str, dict[str, Any]]:
    item = {"type": "user", "payload": {"text": text}, "delivery": "queue"}
    return "inbox.enqueued", {"inboxID": inbox_id, "item": item}


def _delivered(inbox_id: str) -> tuple[str, dict[str, Any]]:
    return "inbox.delivered", {"inboxID": inbox_id}


def _text(text: str) -> tuple[str, dict[str, Any]]:
    return "text.delta", {"assistantMessageID": "msg_a", "ordinal": 0, "delta": text}


STARTED: tuple[str, dict[str, Any]] = ("execution.started", {})
SUCCEEDED: tuple[str, dict[str, Any]] = ("execution.succeeded", {})


def _script(events: list[Any]) -> list[str]:
    """User messages and the agent's text, in order."""
    script: list[str] = []
    for event in events:
        match event:
            case UserMessageEvent(text=text):
                script.append(f"user: {text}")
            case PartStartEvent(part=part):
                script.append(f"agent: {part.content}" if part.part_kind == "text" else "?")
            case PartDeltaEvent(delta=delta) if delta.part_delta_kind == "text":
                script.append(f"agent: {delta.content_delta}")
    return script


async def _idle_events(server: _FakeV2Server, *events: tuple[str, dict[str, Any]]) -> list[Any]:
    """What the agent emits for ``events`` of a turn another client runs."""
    seen: list[Any] = []
    done = asyncio.Event()

    async def watch(background: BaseAgent.BackgroundEvent) -> None:
        seen.append(background.event)
        if isinstance(background.event, StreamCompleteEvent):
            done.set()

    async with _agent(server) as agent:
        assert await agent.load_session("ses_1") is not None
        agent.background_event.connect(watch)
        _push(server, *events)
        async with asyncio.timeout(5):
            await done.wait()
    return seen


async def test_prompts_of_an_external_turn_come_before_their_answers() -> None:
    events = await _idle_events(
        _FakeV2Server(),
        _enqueued("msg_1", "first"),
        STARTED,
        _delivered("msg_1"),
        _enqueued("msg_2", "second"),
        _text("one"),
        _delivered("msg_2"),
        _text("two"),
        SUCCEEDED,
    )
    assert _script(events) == ["user: first", "agent: one", "user: second", "agent: two"]
    [complete] = [e for e in events if isinstance(e, StreamCompleteEvent)]
    prompts = [
        part.content
        for message in complete.message.messages
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]
    assert prompts == ["first", "second"]


async def test_prompt_sent_before_we_listened_is_looked_up() -> None:
    """``msg_u1`` is a stored message of the server's session."""
    events = await _idle_events(_FakeV2Server(), STARTED, _delivered("msg_u1"), SUCCEEDED)
    assert _script(events) == ["user: Earlier question"]


async def test_withdrawn_prompt_is_not_shown() -> None:
    events = await _idle_events(
        _FakeV2Server(),
        _enqueued("msg_1", "first"),
        ("inbox.cancelled", {"inboxID": "msg_1"}),
        STARTED,
        SUCCEEDED,
    )
    assert _script(events) == []


async def test_compactions_are_no_prompts_to_look_up() -> None:
    server = _FakeV2Server()
    item = {"type": "compaction", "payload": {}, "delivery": "queue"}
    compaction = ("inbox.enqueued", {"inboxID": "msg_c", "item": item})
    seen = await _idle_events(
        server, compaction, STARTED, _delivered("msg_c"), _text("answer"), SUCCEEDED
    )
    assert _script(seen) == ["agent: answer"]
    assert [path for _, path, _ in server.calls].count("/api/session/ses_1/message") == 1  # Loaded


async def test_own_turn_shows_only_the_prompts_of_others() -> None:
    """Our own prompt isn't repeated; one another client queues into our turn is shown."""
    server = _FakeV2Server()

    async def drive() -> None:
        async with asyncio.timeout(10):
            while not (sent := [b for _, p, b in server.calls if p.endswith("/prompt")]):
                await asyncio.sleep(0.01)
        ours = sent[0]["id"]
        _push(
            server,
            _enqueued(ours, "ours"),
            STARTED,
            _delivered(ours),
            _text("one"),
            _enqueued("msg_2", "theirs"),
            _delivered("msg_2"),
            _text("two"),
            SUCCEEDED,
        )

    async with _agent(server) as agent, asyncio.timeout(10):
        driver = asyncio.create_task(drive())
        events = [event async for event in agent.run_stream("ours")]
        await driver
    assert _script(events) == ["agent: one", "user: theirs", "agent: two"]


async def test_prompt_reaches_the_acp_client_live() -> None:
    server = _FakeV2Server()
    async with _agent(server) as agent:
        conn = AsyncMock()
        acp = AgentPoolACPAgent(conn=conn, default_agent=agent)
        info = v2.Implementation(name="t", version="1")
        await acp.initialize(v2.InitializeRequest(protocol_version=2, info=info))
        await acp.resume_session(v2.ResumeSessionRequest(session_id="ses_1", cwd="/work"))
        conn.reset_mock()
        _push(
            server,
            _enqueued("msg_1", "typed in the TUI"),
            STARTED,
            _delivered("msg_1"),
            _text("answer"),
            SUCCEEDED,
        )
        async with asyncio.timeout(5):
            while "answer" not in str(conn.mock_calls):
                await asyncio.sleep(0.01)
        updates = [
            value.update
            for call in conn.mock_calls
            for value in (*call.args, *call.kwargs.values())
            if isinstance(value, v2.UpdateSessionNotification)
        ]
    messages = [u for u in updates if isinstance(u, v2.UserMessage | v2.AgentMessageChunk)]
    assert messages[0] == v2.UserMessage(
        message_id="msg_1", content=[v2.TextContent(text="typed in the TUI")]
    )
    assert isinstance(messages[1], v2.AgentMessageChunk)


def test_prompt_reaches_the_opencode_client() -> None:
    """Behind ``serve-opencode`` it goes through the served session's inbox."""
    emitted: list[tuple[type[BaseModel], BaseModel]] = []
    converter = RunEventConverter(
        session_id="ses_served",
        agent_id="oc",
        model_ref=ModelRef(id="m", provider_id="p"),
        emit=lambda event_cls, data: emitted.append((event_cls, data)),
    )
    converter.handle(UserMessageEvent(message_id="msg_1", text="typed in the TUI"))
    assert [event_cls for event_cls, _ in emitted] == [SessionInboxEnqueued, SessionInboxDelivered]
    enqueued = emitted[0][1]
    assert isinstance(enqueued, SessionInboxEnqueuedData)
    assert (enqueued.session_id, enqueued.inbox_id) == ("ses_served", "msg_1")
    assert enqueued.item.payload.text == "typed in the TUI"


def test_a_prompt_mid_turn_starts_a_new_message_of_the_model() -> None:
    """Also from an agent without explicit steps, whose message IDs aren't OpenCode's."""
    emitted: list[tuple[type[BaseModel], BaseModel]] = []
    converter = RunEventConverter(
        session_id="ses_served",
        agent_id="oc",
        model_ref=ModelRef(id="m", provider_id="p"),
        emit=lambda event_cls, data: emitted.append((event_cls, data)),
    )
    converter.handle(PartStartEvent(index=0, part=TextPart("one")))
    converter.handle(UserMessageEvent(message_id="0f8fad5b", text="and this"))
    converter.handle(PartDeltaEvent(index=0, delta=TextPartDelta("two")))
    converter.finish()
    script = [
        data.text if isinstance(data, SessionTextEndedData) else event_cls
        for event_cls, data in emitted
        if event_cls in (SessionStepStarted, SessionTextEnded, SessionInboxDelivered)
    ]
    step = SessionStepStarted
    assert script == [step, "one", SessionInboxDelivered, step, "two"]
