"""Subagent runs as OpenCode child sessions (like OpenCode's ``subagent`` tool)."""

import asyncio
import inspect
import json
from typing import TYPE_CHECKING, Any

from httpx2 import ASGITransport, AsyncClient
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
import pytest

from agentpool import Agent, AgentPool
from agentpool.models.manifest import AgentsManifest
from agentpool_server.opencode_v2_server.event_store import EventStore
from agentpool_server.opencode_v2_server.server import create_app

from .conftest import create_session, messages, prompt_and_wait, wait_for


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from pathlib import Path

    from fastapi import FastAPI

    from agentpool_server.opencode_v2_server.state import ServerState


MANIFEST: dict[str, Any] = {
    "agents": {
        "lead": {"type": "native", "model": "test", "tools": [{"type": "subagent"}]},
        "worker": {"type": "native", "model": "test", "description": "Counts"},
    },
    "storage": {"providers": [{"type": "memory"}]},
}

TASK_ARGS = {"agent_or_team": "worker", "prompt": "count to three", "description": "Count"}


SLOW: dict[str, asyncio.Event] = {}
"""When ``started`` is set here, ``add`` signals it and then blocks (to cancel mid-run)."""


async def add(a: int, b: int) -> int:
    """Add two numbers."""
    if (started := SLOW.get("started")) is not None:
        started.set()
        await asyncio.sleep(30)
    return a + b


async def lead_stream(messages: list[Any], info: AgentInfo) -> AsyncIterator[Any]:
    if len(messages) == 1:
        args = json.dumps(TASK_ARGS)
        yield {0: DeltaToolCall(name="task", json_args=args, tool_call_id="task1")}
    else:
        yield "delegated"


async def worker_stream(messages: list[Any], info: AgentInfo) -> AsyncIterator[Any]:
    if len(messages) == 1:  # The same call ID as the lead's (IDs are only unique per agent)
        yield {0: DeltaToolCall(name="add", json_args='{"a": 1, "b": 2}', tool_call_id="task1")}
    else:
        yield "three"


def _native(pool: AgentPool[Any], name: str) -> Agent[Any, Any]:
    agent = pool.all_agents[name]
    assert isinstance(agent, Agent)
    return agent


@pytest.fixture
async def pool() -> AsyncIterator[AgentPool[Any]]:
    async with AgentPool(AgentsManifest.model_validate(MANIFEST)) as agent_pool:
        _native(agent_pool, "lead")._model = FunctionModel(stream_function=lead_stream)
        worker = _native(agent_pool, "worker")
        worker.tools.register_tool(add)
        worker._model = FunctionModel(stream_function=worker_stream)
        yield agent_pool


@pytest.fixture
async def app(
    pool: AgentPool[Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[FastAPI]:
    monkeypatch.delenv("OPENCODE_PASSWORD", raising=False)
    monkeypatch.delenv("OPENCODE_SERVER_PASSWORD", raising=False)
    application = create_app(pool, working_dir=str(tmp_path), store=EventStore(tmp_path / "events"))
    async with application.router.lifespan_context(application):
        yield application


@pytest.fixture
def state(app: FastAPI) -> ServerState:
    server_state: ServerState = app.state.v2_state
    return server_state


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


def _published(state: ServerState) -> list[tuple[str, Any]]:
    """Record every event the server publishes (the SSE stream's content)."""
    seen: list[tuple[str, Any]] = []
    publish = state.bus.publish

    def record(event: Any, event_type: str) -> None:
        seen.append((event_type, event))
        publish(event, event_type)

    state.bus.publish = record  # type: ignore[method-assign]
    return seen


async def _children(client: AsyncClient, parent_id: str) -> list[dict[str, Any]]:
    response = await client.get("/api/session", params={"parentID": parent_id})
    assert response.status_code == 200, response.text
    data: list[dict[str, Any]] = response.json()["data"]
    return data


def _tool_parts(items: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    return [
        part
        for item in items
        if item["type"] == "assistant"
        for part in item["content"]
        if part["type"] == "tool" and part["name"] == name
    ]


async def test_a_subagent_run_is_a_child_session(client: AsyncClient, state: ServerState) -> None:
    published = _published(state)
    sid = await create_session(client, agent="lead")
    await prompt_and_wait(client, sid, "delegate")

    (child,) = await _children(client, sid)
    assert child["parentID"] == sid
    assert (child["title"], child["agent"]) == ("Count", "worker")
    assert child["outcome"] == "succeeded"

    # The delegating call links the child, as OpenCode's subagent tool does
    (task,) = _tool_parts(await messages(client, sid), "subagent")
    assert task["state"]["status"] == "completed"
    assert task["state"]["metadata"]["sessionID"] == child["id"]
    assert task["state"]["metadata"]["status"] == "completed"
    assert task["state"]["input"]["description"] == "Count"
    assert task["state"]["input"]["agent"] == "worker"

    # The child has its own transcript: the prompt, the worker's tool call and answer
    items = await messages(client, child["id"])
    (user,) = [item for item in items if item["type"] == "user"]
    assert user["text"] == "count to three"
    (call,) = _tool_parts(items, "add")
    assert call["state"]["status"] == "completed"
    texts = [
        part["text"]
        for item in items
        if item["type"] == "assistant"
        for part in item["content"]
        if part["type"] == "text"
    ]
    assert texts == ["three"]
    assert items[-1]["type"] == "idle"
    assert items[-1]["outcome"] == "succeeded"
    # None of the subagent's parts leak into the parent's transcript
    assert not _tool_parts(await messages(client, sid), "add")

    # Streamed live: the child is announced before its own events, which carry its ID
    types: list[tuple[str, Any]] = [(t, e.data) for t, e in published if hasattr(e, "data")]
    created = [
        i
        for i, (t, d) in enumerate(types)
        if t == "session.created" and d.session_id == child["id"]
    ]
    tool_called = [
        i
        for i, (t, d) in enumerate(types)
        if t == "session.tool.called" and d.session_id == child["id"]
    ]
    assert created
    assert tool_called
    assert created[0] < tool_called[0]
    assert any(t == "session.execution.started" and d.session_id == child["id"] for t, d in types)


async def test_child_sessions_are_listed_and_loaded_like_upstream(
    client: AsyncClient, state: ServerState
) -> None:
    sid = await create_session(client, agent="lead")
    await prompt_and_wait(client, sid, "delegate")
    (child,) = await _children(client, sid)

    # parentID=null lists root sessions only; no filter lists all (as OpenCode does)
    roots = (await client.get("/api/session", params={"parentID": "null"})).json()["data"]
    assert [s["id"] for s in roots] == [sid]
    everything = (await client.get("/api/session")).json()["data"]
    assert {s["id"] for s in everything} == {sid, child["id"]}
    response = await client.get(f"/api/session/{child['id']}")
    assert response.json()["data"]["parentID"] == sid

    # Persisted: reloaded from its event log, the transcript is the same
    before = await messages(client, child["id"])
    await state.sessions[child["id"]].flush()
    del state.sessions[child["id"]]
    after = await messages(client, child["id"])
    assert after == before
    assert (await client.get(f"/api/session/{child['id']}")).json()["data"]["parentID"] == sid


def _user_texts(items: list[dict[str, Any]]) -> list[str]:
    return [item["text"] for item in items if item["type"] == "user"]


def _open_children_late(state: ServerState) -> list[int]:
    """Let each subagent run store its turn before the server opens its child session.

    To be called before the session's first prompt (its runner keeps the function). Returns
    how many turns storage had at each opening: one per run so far.
    """
    open_child = state.open_child_session
    turns: list[int] = []

    async def late(*args: Any, **kwargs: Any) -> Any:
        stored: list[Any] = []
        for _ in range(500):
            stored = await state.storage.get_session_messages(kwargs["session_id"])
            if len(stored) > len(turns):
                break
            await asyncio.sleep(0.01)
        turns.append(len(stored))
        return await open_child(*args, **kwargs)

    state.open_child_session = late  # type: ignore[method-assign]
    return turns


async def test_a_server_behind_its_subagent_shows_the_prompt_once(
    client: AsyncClient, state: ServerState
) -> None:
    """The child opens when its run is over and stored already: that is no history."""
    turns = _open_children_late(state)
    sid = await create_session(client, agent="lead")
    await prompt_and_wait(client, sid, "delegate")
    assert turns == [1]
    (child,) = await _children(client, sid)
    items = await messages(client, child["id"])
    assert _user_texts(items) == ["count to three"]
    assert len(_tool_parts(items, "add")) == 1


@pytest.mark.parametrize("has_log", [True, False])
async def test_a_continued_task_goes_on_in_its_child_session(
    client: AsyncClient, state: ServerState, pool: AgentPool[Any], has_log: bool
) -> None:
    """Also when the child's earlier run is only known from the conversation storage."""
    earlier: list[str] = []

    async def lead(messages: list[Any], info: AgentInfo) -> AsyncIterator[Any]:
        if isinstance(messages[-1].parts[-1], ToolReturnPart):
            yield "delegated"
        else:
            args = {**TASK_ARGS, **({"session_id": earlier[0]} if earlier else {})}
            call_id = f"task{len(messages)}"
            yield {0: DeltaToolCall(name="task", json_args=json.dumps(args), tool_call_id=call_id)}

    _native(pool, "lead")._model = FunctionModel(stream_function=lead)
    turns = _open_children_late(state)
    sid = await create_session(client, agent="lead")
    await prompt_and_wait(client, sid, "delegate")
    (child,) = await _children(client, sid)
    earlier.append(child["id"])
    if not has_log:
        await state.sessions.pop(child["id"]).flush()
        await state.store.delete(child["id"])
    await prompt_and_wait(client, sid, "again")
    assert turns == [1, 2]
    (same,) = await _children(client, sid)
    assert same["id"] == child["id"]
    items = await messages(client, child["id"])
    assert _user_texts(items) == ["count to three", "count to three"]
    assert len(_tool_parts(items, "add")) == 1  # The second run answers from its history


async def test_the_subagent_job_names_the_child_session(
    client: AsyncClient, state: ServerState
) -> None:
    published = _published(state)
    sid = await create_session(client, agent="lead")
    await prompt_and_wait(client, sid, "delegate")
    (child,) = await _children(client, sid)
    jobs = [e.data.info for t, e in published if t == "experimental.job.updated"]
    assert jobs
    assert {job.child_session_id for job in jobs} == {child["id"]}


@pytest.fixture
def slow_add() -> Iterator[asyncio.Event]:
    SLOW["started"] = started = asyncio.Event()
    yield started
    SLOW.clear()


def _child_started(state: ServerState) -> asyncio.Event:
    """Set once a child session's execution started (its run is registered and active).

    Waiting on it instead of polling: the server may open the child well after the
    subagent itself got going (the child's model lookup runs on the parent's event path).
    """
    started = asyncio.Event()
    publish = state.bus.publish

    def record(event: Any, event_type: str) -> None:
        publish(event, event_type)
        session_id = getattr(getattr(event, "data", None), "session_id", None)
        session = state.sessions.get(session_id) if isinstance(session_id, str) else None
        if event_type == "session.execution.started" and session and session.info.parent_id:
            started.set()

    state.bus.publish = record  # type: ignore[method-assign]
    return started


async def test_cancelling_the_parent_interrupts_the_child(
    client: AsyncClient, state: ServerState, slow_add: asyncio.Event
) -> None:
    child_started = _child_started(state)
    sid = await create_session(client, agent="lead")
    response = await client.post(f"/api/session/{sid}/prompt", json={"text": "delegate"})
    assert response.status_code == 200, response.text
    # The worker blocks in its tool and the server has opened its child: cancel mid-run
    await slow_add.wait()
    await child_started.wait()
    (child,) = await _children(client, sid)
    assert child["id"] in (await client.get("/api/session/active")).json()["data"]

    # Interrupting waits for the turn to end, and the child ends with it
    assert (await client.post(f"/api/session/{sid}/interrupt")).status_code == 200
    info = (await client.get(f"/api/session/{child['id']}")).json()["data"]
    assert info["outcome"] == "interrupted"
    items = await messages(client, child["id"])
    assert items[-1]["type"] == "idle"
    assert items[-1]["outcome"] == "interrupted"
    (call,) = _tool_parts(items, "add")
    assert call["state"]["status"] == "error"
    active = (await client.get("/api/session/active")).json()["data"]
    assert child["id"] not in active
    (task,) = _tool_parts(await messages(client, sid), "subagent")
    assert task["state"]["metadata"]["sessionID"] == child["id"]
    assert task["state"]["metadata"]["status"] == "cancelled"
    # As OpenCode's: aborted, naming the child (the TUI shows this error on click)
    assert task["state"]["error"]["type"] == "aborted"
    assert child["id"] in task["state"]["error"]["message"]


async def test_cancelling_while_a_child_opens_closes_the_turn_in_its_task(
    client: AsyncClient, state: ServerState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn cancelled between two events closes its stream in the runner's task.

    Here the runner is opening a child session when the cancel comes. Left open, the
    stream was closed later by the garbage collector in another task, where pydantic-ai's
    context variables and anyio's cancel scopes fail ("created in a different Context")
    and the run can't clean up.
    """
    from agentpool_server.opencode_v2_server.runner import SessionRunner

    streams: list[Any] = []
    stream = SessionRunner._stream

    def recording(self: SessionRunner, *args: Any, **kwargs: Any) -> Any:
        streams.append(result := stream(self, *args, **kwargs))
        return result

    monkeypatch.setattr(SessionRunner, "_stream", recording)
    opening = asyncio.Event()

    async def never_opens(*args: Any, **kwargs: Any) -> Any:
        opening.set()
        await asyncio.Event().wait()

    state.open_child_session = never_opens  # type: ignore[method-assign]
    sid = await create_session(client, agent="lead")
    await client.post(f"/api/session/{sid}/prompt", json={"text": "delegate"})
    await opening.wait()  # The runner is outside the stream, opening the child

    assert (await client.post(f"/api/session/{sid}/interrupt")).status_code == 200
    (turn,) = streams
    assert inspect.getasyncgenstate(turn) == inspect.AGEN_CLOSED


async def test_nested_runs_without_an_end_of_their_own(
    client: AsyncClient, state: ServerState
) -> None:
    """Claude Code style: no stream end; the run ends with its delegating call. Nested."""
    from agentpool.agents.events import (
        PartStartEvent,
        SubAgentEvent,
        TaskStartedEvent,
        ToolCallCompleteEvent,
        ToolCallStartEvent,
    )
    from agentpool_server.opencode_v2_server.children import SubagentSessions
    from agentpool_server.opencode_v2_server.run_converter import RunEventConverter

    sid = await create_session(client, agent="lead")
    parent = await state.get_session(sid)
    assert parent.info.model is not None
    converter = RunEventConverter(
        session_id=sid, agent_id="lead", model_ref=parent.info.model, emit=parent.emit_sink
    )
    children = SubagentSessions(
        root=parent, catalog=state.catalog, open_child=state.open_child_session
    )

    async def feed(event: Any) -> None:
        if not await children.observe(event, converter):
            converter.handle(event)

    def sub(event: Any, call_id: str, source: str = "Explore", depth: int = 1) -> SubAgentEvent:
        return SubAgentEvent(
            source_name=source,
            source_type="agent",
            event=event,
            depth=depth,
            parent_tool_call_id=call_id,
        )

    task_input = {"subagent_type": "Explore", "description": "Scan", "prompt": "look around"}
    await feed(
        ToolCallStartEvent(tool_call_id="t1", tool_name="Task", title="Task", raw_input=task_input)
    )
    await feed(
        TaskStartedEvent(
            task_id="k1", kind="agent", description="Scan", tool_call_id="t1", agent_type="Explore"
        )
    )
    read = {"file_path": "/tmp/x"}
    await feed(
        sub(
            ToolCallStartEvent(tool_call_id="r1", tool_name="Read", title="Read", raw_input=read),
            "t1",
        )
    )
    done = ToolCallCompleteEvent(
        tool_name="Read",
        tool_call_id="r1",
        tool_input=read,
        tool_result="x",
        agent_name="Explore",
        message_id="",
    )
    await feed(sub(done, "t1"))
    # The subagent delegates again: a grandchild, child of the child
    inner_task = {"subagent_type": "deep", "description": "Dig", "prompt": "dig"}
    await feed(
        sub(
            ToolCallStartEvent(
                tool_call_id="t2", tool_name="Task", title="Task", raw_input=inner_task
            ),
            "t1",
        )
    )
    await feed(sub(PartStartEvent.text(index=0, content="digging"), "t2", source="deep", depth=2))

    (child,) = await _children(client, sid)
    (grandchild,) = await _children(client, child["id"])
    assert (child["title"], child["agent"]) == ("Scan", "lead")  # Not a pool node: the parent's
    assert grandchild["title"] == "Dig"
    active = set(children.active_ids())
    assert active == {child["id"], grandchild["id"]}

    # The delegating call returns: the run and its own runs are over
    complete = ToolCallCompleteEvent(
        tool_name="Task",
        tool_call_id="t1",
        tool_input=task_input,
        tool_result="ok",
        agent_name="lead",
        message_id="",
    )
    await feed(complete)
    assert children.active_ids() == []
    for session_id in (child["id"], grandchild["id"]):
        info = (await client.get(f"/api/session/{session_id}")).json()["data"]
        assert info["outcome"] == "succeeded"
    (task,) = _tool_parts(await messages(client, sid), "subagent")
    assert task["state"]["metadata"] == task["state"]["metadata"] | {
        "sessionID": child["id"],
        "status": "completed",
    }
    # Running metadata is ephemeral (as in OpenCode); the call's end carries the link
    (inner_call,) = _tool_parts(await messages(client, child["id"]), "subagent")
    assert inner_call["state"]["metadata"]["sessionID"] == grandchild["id"]
    (read_part,) = _tool_parts(await messages(client, child["id"]), "read")
    assert read_part["state"]["status"] == "completed"


async def test_a_background_task_child_ends_with_its_task(
    client: AsyncClient, pool: AgentPool[Any]
) -> None:
    async def lead(messages: list[Any], info: AgentInfo) -> AsyncIterator[Any]:
        if len(messages) == 1:
            args = json.dumps(TASK_ARGS | {"async_mode": True})
            yield {0: DeltaToolCall(name="task", json_args=args, tool_call_id="bg1")}
        else:
            yield "started it"

    _native(pool, "lead")._model = FunctionModel(stream_function=lead)
    sid = await create_session(client, agent="lead")
    await prompt_and_wait(client, sid, "delegate")

    async def child_done() -> bool:
        children = await _children(client, sid)
        return len(children) == 1 and children[0].get("outcome") == "succeeded"

    await wait_for(child_done)
    (child,) = await _children(client, sid)
    assert child["title"] == "Count"
    items = await messages(client, child["id"])
    assert [item["type"] for item in items] == ["user", "assistant", "idle"]
    (text,) = [p["text"] for p in items[1]["content"] if p["type"] == "text"]
    assert text == "three"  # The task's result (its run was not streamed)
    # Launched in the background: the call links it, still "running" (like OpenCode's)
    (task,) = _tool_parts(await messages(client, sid), "subagent")
    assert task["state"]["metadata"]["sessionID"] == child["id"]
    assert task["state"]["metadata"]["status"] == "running"


async def test_a_task_that_ends_while_its_child_opens(
    client: AsyncClient, state: ServerState
) -> None:
    """Its events come through the turn and as background events at once."""
    from agentpool.agents.events import TaskFinishedEvent, TaskStartedEvent
    from agentpool_server.opencode_v2_server.children import SubagentSessions

    opening = asyncio.Event()

    async def slow_open(*args: Any, **kwargs: Any) -> Any:
        opening.set()
        await asyncio.sleep(0.05)
        return await state.open_child_session(*args, **kwargs)

    sid = await create_session(client, agent="lead")
    root = await state.get_session(sid)
    children = SubagentSessions(root=root, catalog=state.catalog, open_child=slow_open)
    started = TaskStartedEvent(
        task_id="k1", kind="agent", description="Scan", tool_call_id="t1", background=True
    )
    start = asyncio.create_task(children.observe(started, None))
    await opening.wait()
    await children.observe(TaskFinishedEvent(task_id="k1", status="completed"), None)
    await start
    [child] = children.children.values()
    assert child.background
    assert children.active_ids() == []
