"""OpenCode's own ``subagent`` tool: its sessions within the one that called it (#149)."""

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import httpx2
from pydantic import TypeAdapter

from agentpool.agents.events import (
    NoticeEvent,
    PartDeltaEvent,
    PartStartEvent,
    StreamCompleteEvent,
    SubAgentEvent,
    TaskFinishedEvent,
    TaskStartedEvent,
    UserMessageEvent,
)
from agentpool.agents.opencode_v2_agent.events import V2EventTracker
from agentpool.agents.opencode_v2_agent.inbox import V2Inbox
from agentpool.agents.opencode_v2_agent.subagents import V2Subagents
from agentpool_server.opencode_v2_server.event_store import EventStore
from agentpool_server.opencode_v2_server.server import create_app
from opencode_v2_sdk.models import V2Event
from tests.agents.opencode_v2_agent.test_external_prompts import _agent
from tests.agents.opencode_v2_agent.test_opencode_v2_agent import _FakeV2Server


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    import pytest

    from agentpool.agents.base_agent import BaseAgent
    from agentpool.agents.opencode_v2_agent import OpenCodeV2Agent


def _raw_event(number: int, session_id: str, kind: str, data: dict[str, Any]) -> dict[str, Any]:
    event: dict[str, Any] = {
        "id": f"evt_{number}",
        "created": 1000,
        "type": f"session.{kind}",
        "data": {"sessionID": session_id, **data},
    }
    if kind not in ("text.delta", "tool.progress"):  # Those have no sequence number
        event["durable"] = {"aggregateID": session_id, "seq": number}
    return event


def _event(session_id: str, kind: str, **data: Any) -> Any:
    return TypeAdapter[Any](V2Event).validate_python(_raw_event(1, session_id, kind, data))


class _Server(_FakeV2Server):
    """Pushes events of ``ses_1`` and of the sessions of its subagents."""

    def __init__(self) -> None:
        super().__init__()
        self.sequence = 0

    def push(self, session_id: str, kind: str, **data: Any) -> None:
        self.sequence += 1
        self.push_event(_raw_event(self.sequence, session_id, kind, data))

    def text(self, session_id: str, text: str) -> None:
        self.push(session_id, "text.delta", assistantMessageID="msg_a", ordinal=0, delta=text)

    def call_subagent(self, session_id: str, call_id: str, child_id: str, prompt: str) -> None:
        """What the server sends as ``session_id`` gives a subagent work."""
        call = {"assistantMessageID": "msg_a", "id": call_id}
        tool_input = {"agent": "explore", "description": "Look around", "prompt": prompt}
        metadata = {"sessionID": child_id, "status": "running"}
        self.push(session_id, "tool.input.started", **call, name="subagent")
        self.push(session_id, "tool.called", **call, input=tool_input, executed=False)
        self.push(
            child_id,
            "created",
            projectID="proj_1",
            location={"directory": "/work"},
            parentID=session_id,
            slug="s",
            version="2",
        )
        self.push(session_id, "tool.progress", **call, metadata=metadata)
        text = f"You are a subagent spawned by another session.\n{prompt}"
        item = {"type": "user", "payload": {"text": text}, "delivery": "steer"}
        self.push(child_id, "inbox.enqueued", inboxID=f"msg_{call_id}", item=item)
        self.push(
            session_id,
            "tool.success",
            **call,
            content=[{"type": "text", "text": "The subagent is working"}],
            metadata=metadata,
            executed=True,
        )

    def begin(self, session_id: str, inbox_id: str | None = None) -> None:
        self.push(session_id, "execution.started")
        if inbox_id is not None:
            self.push(session_id, "inbox.delivered", inboxID=inbox_id)

    def end(self, session_id: str, outcome: str = "succeeded", **data: Any) -> None:
        self.push(session_id, f"execution.{outcome}", **data)


def _outline(events: list[Any]) -> list[str]:
    """The subagents' part of ``events``, one line each."""
    lines: list[str] = []
    for event in events:
        match event:
            case SubAgentEvent(event=inner, depth=depth, parent_tool_call_id=call_id):
                lines += [f"{depth} {call_id} {line}" for line in _outline([inner]) or ["other"]]
            case TaskStartedEvent(task_id=task_id, background=True):
                lines.append(f"start {task_id}")
            case TaskFinishedEvent(task_id=task_id, status=status, summary=summary):
                lines.append(f"finish {task_id} {status}: {summary}")
            case PartStartEvent(part=part) if part.part_kind == "text":
                lines.append(part.content)
            case PartDeltaEvent(delta=delta) if delta.part_delta_kind == "text":
                lines.append(delta.content_delta)
            case StreamCompleteEvent(message=message):
                lines.append(f"complete: {message.content}")
            case _:
                pass
    return [line for line in lines if not line.endswith("other")]


async def _run(
    script: Callable[[_Server], None],
    *,
    after: Callable[[_Server], None] | None = None,
    until: str = "",
) -> tuple[list[str], list[str]]:
    """Outline of a turn in which ``script`` happens, and of the time ``after`` it."""
    server = _Server()
    background: list[Any] = []

    async def watch(event: BaseAgent.BackgroundEvent) -> None:
        background.append(event.event)

    async def drive() -> None:
        while not any(p.endswith("/prompt") for _, p, _ in server.calls):
            await asyncio.sleep(0.01)
        server.begin("ses_1")
        script(server)
        server.end("ses_1")

    async with _agent(server) as agent, asyncio.timeout(10):
        agent.background_event.connect(watch)
        driver = asyncio.create_task(drive())
        turn = [event async for event in agent.run_stream("go")]
        await driver
        if after is not None:
            after(server)
            while until not in _outline(background):
                await asyncio.sleep(0.01)
    return _outline(turn), _outline(background)


async def test_subagent_works_within_the_turn() -> None:
    def script(server: _Server) -> None:
        server.call_subagent("ses_1", "call_1", "ses_child", "look")
        server.begin("ses_child", "msg_call_1")
        server.text("ses_child", "found it")
        server.end("ses_child")

    turn, _ = await _run(script)
    assert turn == [
        "start ses_child",
        "1 call_1 found it",
        "1 call_1 complete: found it",
        "finish ses_child completed: found it",
        "complete: ",
    ]


async def test_subagent_works_on_after_the_turn_and_goes_on_by_itself() -> None:
    def script(server: _Server) -> None:
        server.call_subagent("ses_1", "call_1", "ses_child", "look")

    def after(server: _Server) -> None:
        server.begin("ses_child", "msg_call_1")
        server.text("ses_child", "one")
        server.end("ses_child")
        server.begin("ses_child")
        server.text("ses_child", "two")
        error = {"type": "unknown", "message": "broke"}
        server.end("ses_child", "failed", error=error)

    turn, background = await _run(script, after=after, until="finish ses_child failed: broke")
    assert turn == ["start ses_child", "complete: "]
    assert background == [
        "1 call_1 one",
        "1 call_1 complete: one",
        "finish ses_child completed: one",
        "start ses_child",
        "1 call_1 two",
        "finish ses_child failed: broke",
    ]


async def test_subagents_of_subagents() -> None:
    def script(server: _Server) -> None:
        server.call_subagent("ses_1", "call_1", "ses_child", "look")
        server.begin("ses_child", "msg_call_1")
        server.call_subagent("ses_child", "call_2", "ses_grandchild", "look deeper")
        server.begin("ses_grandchild", "msg_call_2")
        server.text("ses_grandchild", "deep")
        server.end("ses_child", "interrupted", reason="user")
        server.end("ses_grandchild")

    turn, _ = await _run(script)
    assert turn == [
        "start ses_child",
        "1 call_1 start ses_grandchild",
        "2 call_2 deep",
        "finish ses_child cancelled: None",
        "2 call_2 complete: deep",
        "finish ses_grandchild completed: deep",
        "complete: ",
    ]


async def test_follow_up_joins_a_running_subagent() -> None:
    def script(server: _Server) -> None:
        server.call_subagent("ses_1", "call_1", "ses_child", "look")
        server.begin("ses_child", "msg_call_1")
        server.call_subagent("ses_1", "call_2", "ses_child", "also there")
        server.text("ses_child", "both")
        server.end("ses_child")

    turn, _ = await _run(script)
    assert turn == [
        "start ses_child",
        "start ses_child",
        "1 call_2 both",
        "1 call_2 complete: both",
        "finish ses_child completed: both",
        "complete: ",
    ]


async def test_result_ends_a_subagent_whose_end_we_missed() -> None:
    def script(server: _Server) -> None:
        server.call_subagent("ses_1", "call_1", "ses_child", "look")
        metadata = {"source": "subagent", "childID": "ses_child", "state": "completed"}
        payload = {"text": "<background-result>", "metadata": metadata}
        item = {"type": "synthetic", "payload": payload, "delivery": "steer"}
        server.push("ses_1", "inbox.enqueued", inboxID="msg_r", item=item)
        server.push("ses_1", "inbox.delivered", inboxID="msg_r")

    turn, _ = await _run(script)
    assert "finish ses_child completed: None" in turn


async def _paused_run(
    script: Callable[[_Server], None], *, stop: bool = False, until: str
) -> list[str]:
    """Outline after a turn whose consumer is busy while ``script`` happens.

    Args:
        script: What the server does, from the end of the turn on
        stop: Leave the turn then, before its end was read
        until: The last line to wait for
    """
    server = _Server()
    background: list[Any] = []

    async def watch(event: BaseAgent.BackgroundEvent) -> None:
        background.append(event.event)
        await asyncio.sleep(0)  # A slow one: what comes meanwhile must not overtake

    async def drive() -> None:
        while not any(p.endswith("/prompt") for _, p, _ in server.calls):
            await asyncio.sleep(0.01)
        server.begin("ses_1")
        server.call_subagent("ses_1", "call_1", "ses_child", "look")
        server.begin("ses_child", "msg_call_1")
        server.text("ses_1", "waiting")

    async with _agent(server) as agent, asyncio.timeout(10):
        agent.background_event.connect(watch)
        driver = asyncio.create_task(drive())
        stream = agent.run_stream("go")
        async for event in stream:
            if isinstance(event, PartStartEvent | PartDeltaEvent):
                script(server)
                await asyncio.sleep(0.1)  # Until the agent has got it all
                if stop:
                    break
        await stream.aclose()
        await driver
        while until not in _outline(background):
            await asyncio.sleep(0.01)
    return _outline(background)


async def test_a_turn_starting_right_after_ours_is_shown() -> None:
    """E.g. as the server passes on a background job's result."""

    def script(server: _Server) -> None:
        server.end("ses_1")
        server.text("ses_child", "found it")
        server.begin("ses_1")
        server.text("ses_1", "woken")
        server.end("ses_1")

    background = await _paused_run(script, until="complete: woken")
    assert background == ["1 call_1 found it", "woken", "complete: woken"]


async def test_a_subagents_end_is_not_lost_with_the_turn() -> None:
    def script(server: _Server) -> None:
        server.text("ses_child", "found it")
        server.end("ses_child")

    end = "finish ses_child completed: found it"
    background = await _paused_run(script, stop=True, until=end)
    assert background == ["1 call_1 found it", "1 call_1 complete: found it", end]


async def test_a_turn_right_after_one_cut_short_is_shown() -> None:
    def script(server: _Server) -> None:
        server.call_subagent("ses_1", "call_2", "ses_late", "look there")
        server.end("ses_1")
        server.begin("ses_1")
        server.text("ses_1", "woken")
        server.end("ses_1")

    background = await _paused_run(script, stop=True, until="complete: woken")
    assert background == ["start ses_late", "woken", "complete: woken"]


async def test_nested_subagents_go_on_after_a_turn_cut_short() -> None:
    def script(server: _Server) -> None:
        server.call_subagent("ses_child", "call_2", "ses_nested", "look closer")
        server.begin("ses_nested", "msg_call_2")
        server.text("ses_nested", "deep")
        server.end("ses_nested")

    end = "finish ses_nested completed: deep"
    background = await _paused_run(script, stop=True, until=end)
    assert background == [
        "1 call_1 start ses_nested",
        "2 call_2 deep",
        "2 call_2 complete: deep",
        end,
    ]


async def test_messages_to_a_subagent_of_another_clients_turn() -> None:
    server = _Server()
    background: list[Any] = []

    async def watch(event: BaseAgent.BackgroundEvent) -> None:
        background.append(event.event)

    async with _agent(server) as agent, asyncio.timeout(10):
        assert await agent.load_session("ses_1") is not None
        agent.background_event.connect(watch)
        server.begin("ses_1")
        server.call_subagent("ses_1", "call_1", "ses_child", "look")
        server.begin("ses_child", "msg_call_1")
        item = {"type": "user", "payload": {"text": "also there"}, "delivery": "steer"}
        server.push("ses_child", "inbox.enqueued", inboxID="msg_more", item=item)
        server.push("ses_child", "inbox.delivered", inboxID="msg_more")
        server.end("ses_child")
        while "finish ses_child completed: None" not in _outline(background):
            await asyncio.sleep(0.01)
    sent = [
        event.event.text
        for event in background
        if isinstance(event, SubAgentEvent) and isinstance(event.event, UserMessageEvent)
    ]
    assert sent[-1] == "also there"


async def test_events_keep_their_order_after_a_sessions_last_task() -> None:
    """Its runtime stays until what the run left is out: what comes meanwhile follows."""
    async with _agent(_Server()) as agent, asyncio.timeout(10):
        assert agent.agent_pool is not None
        session = agent.agent_pool.sessions.create("oc")
        seen: list[Any] = []

        async def watch(background: BaseAgent.BackgroundEvent) -> None:
            seen.append(background.event)
            if isinstance(background.event, TaskFinishedEvent):
                with agent.use_session(session):
                    await agent.emit_event(NoticeEvent(title="newer"))

        agent.background_event.connect(watch)
        runtime = agent.runtime(session)
        started = TaskStartedEvent(task_id="t", kind="agent", description="", background=True)
        runtime.track_task(started)
        runtime.events.put_nowait(TaskFinishedEvent(task_id="t", status="completed"))
        runtime.events.put_nowait(NoticeEvent(title="older"))
        async with runtime._turn_lock:  # As at the end of a run
            await runtime._emit_late_events(session.session_id, completed=True)
        titles = [event.title for event in seen if isinstance(event, NoticeEvent)]
        assert titles == ["older", "newer"]


def test_call_ids_are_only_unique_per_session() -> None:
    def tracker(session_id: str) -> V2EventTracker:
        return V2EventTracker(
            session_id=session_id, agent_name="oc", message_id="m", directory="/", inbox=V2Inbox()
        )

    ours, others = tracker("ses_1"), tracker("ses_2")
    subagents = V2Subagents()
    call = {"assistantMessageID": "msg_a", "id": "call_1"}
    events = [
        _event(session_id, kind, **call, **data)
        for session_id in ("ses_1", "ses_2")
        for kind, data in (
            ("tool.input.started", {"name": "subagent"}),
            ("tool.called", {"input": {"agent": "explore"}, "executed": False}),
        )
    ]
    events.append(_event("ses_2", "tool.progress", **call, metadata={"sessionID": "ses_other"}))
    for event in events:
        list(subagents.handle(event, ours))
    assert subagents.children == {}
    for event in events:
        list(subagents.handle(event, others))
    assert list(subagents.children) == ["ses_other"]


@asynccontextmanager
async def _served(
    agent: OpenCodeV2Agent[Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[tuple[httpx2.AsyncClient, str]]:
    """A client of ``serve-opencode`` for ``agent``, and the URL of a session there."""
    monkeypatch.delenv("OPENCODE_PASSWORD", raising=False)
    monkeypatch.delenv("OPENCODE_SERVER_PASSWORD", raising=False)
    assert agent.agent_pool is not None
    store = EventStore(tmp_path / "events")
    app = create_app(agent.agent_pool, working_dir=str(tmp_path), store=store)
    transport = httpx2.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://test") as client,
    ):
        created = await client.post("/api/session", json={})
        yield client, f"/api/session/{created.json()['data']['id']}"


async def test_a_served_session_shows_the_turn_right_after_ours(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _Server()

    async def ending(turn: Any) -> None:
        await asyncio.sleep(0.1)  # The next one starts before ours is through

    async with (
        _agent(server) as agent,
        _served(agent, tmp_path, monkeypatch) as (client, url),
        asyncio.timeout(10),
    ):
        agent.turn_completed.connect(ending)
        await client.post(f"{url}/prompt", json={"text": "go"})
        while not any(p.endswith("/prompt") for _, p, _ in server.calls):
            await asyncio.sleep(0.01)
        for text in ("ours", "woken"):
            server.begin("ses_1")
            server.text("ses_1", text)
            server.end("ses_1")
        answers: list[str] = []
        while answers != ["ours", "woken"]:
            await asyncio.sleep(0.01)
            messages = (await client.get(f"{url}/message")).json()["data"]
            answers = [
                part["text"]
                for message in reversed(messages)
                if message["type"] == "assistant"
                for part in message["content"]
            ]


async def test_served_session_has_the_subagents_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The card links the child from the start; the child has the prompt and the answers."""
    server = _Server()
    async with (
        _agent(server) as agent,
        _served(agent, tmp_path, monkeypatch) as (client, url),
        asyncio.timeout(20),
    ):

        async def data(path: str) -> Any:
            response = await client.get(path)
            assert response.is_success, response.text
            return response.json()["data"]

        session_id = url.rsplit("/", 1)[-1]
        await client.post(f"{url}/prompt", json={"text": "go"})
        while not any(p.endswith("/prompt") for _, p, _ in server.calls):
            await asyncio.sleep(0.01)
        server.begin("ses_1")
        server.call_subagent("ses_1", "call_1", "ses_child", "look")
        server.end("ses_1")
        await client.post(f"/api/experimental/session/{session_id}/wait")

        [tool] = [
            part
            for message in await data(f"{url}/message")
            if message["type"] == "assistant"
            for part in message["content"]
            if part["type"] == "tool"
        ]
        assert tool["state"]["status"] == "completed"
        assert tool["state"]["metadata"]["sessionID"] == "ses_child"
        assert (await data("/api/session/ses_child"))["parentID"] == session_id

        server.begin("ses_child", "msg_call_1")  # After the turn of its parent
        server.text("ses_child", "one")
        server.end("ses_child")
        server.begin("ses_child")
        server.text("ses_child", "two")
        server.end("ses_child")

        async def transcript() -> list[str]:
            return [
                message["text"]
                if message["type"] == "user"
                else "".join(part["text"] for part in message["content"])
                for message in reversed(await data("/api/session/ses_child/message"))
                if message["type"] != "idle"
            ]

        while (await transcript())[-1] != "two":
            await asyncio.sleep(0.01)
        assert await transcript() == ["look", "one", "two"]

        response = await client.post(f"{url}/background")
        assert response.status_code == 503  # The fake server has no such route
        assert ("POST", "/api/session/ses_1/background", None) in server.calls
