"""Codex's own subagents: their threads' activity within the turn that started them.

Replays the notifications of a live turn (codex-cli 0.174) in which Codex started a
subagent, waited for it, and reported what it said.
"""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from codexed.models import ThreadItemCollabAgentToolCall, ThreadItemSubAgentActivity
from codexed.models.events import codex_event_adapter
import pytest

from agentpool.agents.codex_agent import CodexAgent
from agentpool.agents.codex_agent.subagents import thread_of
from agentpool.agents.events import (
    PartDeltaEvent,
    StreamCompleteEvent,
    SubAgentEvent,
    TaskFinishedEvent,
    TaskStartedEvent,
    TaskUsage,
    ToolCallCompleteEvent,
    ToolCallStartEvent,
)
from agentpool.sessions import Session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from codexed.models import CodexEvent

SPAWN_CALL = "call_06feac4f5e544c9fb1200deef7d76b62"


def _recorded() -> list[CodexEvent]:
    lines = (Path(__file__).parent / "fixtures/subagent_turn.jsonl").read_text().splitlines()
    return [codex_event_adapter.validate_python(json.loads(line)) for line in lines]


class _ReplayThread:
    """A Codex thread replaying the turn; other threads' events go to the listeners."""

    thread_id = "root"
    response = SimpleNamespace(
        model="gpt-6-luna",
        cwd="/work",
        thread=SimpleNamespace(ephemeral=False),
        collaboration_mode=None,
    )

    def __init__(self, agent: CodexAgent[Any, Any], *, child_first: bool) -> None:
        self.agent = agent
        self.child_first = child_first

    async def turn_stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[CodexEvent]:
        events = _recorded()
        if self.child_first:  # The worst case: the turn's stream is read late
            events.sort(key=lambda event: thread_of(event) != "child")
        for event in events:
            if thread_of(event) == "child":
                await self.agent._on_codex_event(event)
            else:
                yield event

    async def turn_interrupt(self, turn_id: str) -> None: ...


async def _run(agent: CodexAgent[Any, Any], session: Session | None, **kwargs: Any) -> list[Any]:
    thread = _ReplayThread(agent, **kwargs)
    agent._client = SimpleNamespace()  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
    with agent.use_session(session):
        agent._open_thread(thread, {})  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
    worker = agent._thread_events_task = asyncio.create_task(agent._handle_thread_events())
    try:
        return [event async for event in agent.run_stream("go", session=session)]
    finally:
        worker.cancel()
        agent._thread_events_task = None
        agent._client = None


@pytest.mark.parametrize("child_first", [False, True])
@pytest.mark.parametrize("own_session", [False, True])
async def test_a_subagents_activity_is_part_of_the_turn(
    child_first: bool, own_session: bool
) -> None:
    agent = CodexAgent(name="cx", enable_logging=False)
    session = Session.create("cx") if own_session else None
    events = await _run(agent, session, child_first=child_first)

    [started] = [e for e in events if isinstance(e, TaskStartedEvent)]
    assert (started.task_id, started.agent_type, started.tool_call_id) == (
        "child",
        "write_file",
        SPAWN_CALL,
    )
    assert started.stoppable
    [finished] = [e for e in events if isinstance(e, TaskFinishedEvent)]
    assert (finished.task_id, finished.status, finished.summary) == ("child", "completed", "done")
    assert finished.usage is not None
    assert (finished.usage.total_tokens, finished.usage.tool_uses) == (33828, 1)

    inner = [e for e in events if isinstance(e, SubAgentEvent)]
    assert {(e.source_name, e.depth, e.parent_tool_call_id) for e in inner} == {
        ("write_file", 1, SPAWN_CALL)
    }
    commands = [e.event for e in inner if isinstance(e.event, ToolCallCompleteEvent)]
    assert [c.tool_input["command"] for c in commands] == ["/bin/bash -lc 'echo hi > sub.txt'"]
    text = [e.event.delta.content_delta for e in inner if isinstance(e.event, PartDeltaEvent)]
    assert text == ["done"]
    assert events.index(started) < events.index(inner[0])
    assert events.index(inner[-1]) < events.index(finished)

    # The subagent's end is no tool call of its own, and its text is not the answer
    calls = [e.tool_call_id for e in events if isinstance(e, ToolCallStartEvent)]
    assert calls == [SPAWN_CALL, "call_f399bb9ff6224493b628711281da42fe"]
    complete = events[-1]
    assert isinstance(complete, StreamCompleteEvent)
    assert complete.message.content == "The subagent said: “done”."
    assert agent.running_tasks() == []


async def test_a_subagent_still_running_after_the_turn() -> None:
    """Its end arrives between turns, and it can be stopped until then."""
    agent = CodexAgent(name="cx", enable_logging=False)
    events = [e for e in _recorded() if thread_of(e) == "child"]
    agent._thread_routes["root"] = ""
    item = ThreadItemCollabAgentToolCall(
        id="c",
        tool="spawnAgent",
        status="completed",
        sender_thread_id="root",
        receiver_thread_ids=["child"],
        prompt="Write\n the file",
    )
    agent._on_subagent(item, "root")
    interrupted: list[tuple[str, str]] = []

    async def turn_interrupt(thread_id: str, turn_id: str) -> None:
        interrupted.append((thread_id, turn_id))

    client = SimpleNamespace(turn_interrupt=turn_interrupt)
    agent._client = client  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
    seen: list[Any] = []

    async def collect(event: Any) -> None:
        seen.append(event.event)

    agent.background_event.connect(collect)
    await agent._handle_thread_event("child")
    for event in events[:-1]:
        await agent._handle_thread_event(event)
    [task] = agent.running_tasks()
    assert (task.task_id, task.description) == ("child", "Write the file")
    await agent.stop_task("child")
    assert interrupted == [("child", "turn-child")]
    await agent._handle_thread_event(events[-1])
    assert agent.running_tasks() == []
    assert isinstance(seen[-1], TaskFinishedEvent)
    assert seen[-1].usage == TaskUsage(total_tokens=33828, tool_uses=1, duration_ms=4970)
    agent._client = None


async def test_a_subagent_that_fails() -> None:
    """Its task ends with the error, with or without a ``turn/completed`` after it."""
    agent = CodexAgent(name="cx", enable_logging=False)
    agent._thread_routes["root"] = ""
    item = ThreadItemSubAgentActivity(
        id="c", agent_path="/root/x", agent_thread_id="child", kind="started"
    )
    agent._on_subagent(item, "root")
    seen: list[Any] = []

    async def collect(event: Any) -> None:
        seen.append(event.event)

    agent.background_event.connect(collect)
    started, *_, completed = [e for e in _recorded() if thread_of(e) == "child"]
    params = {
        "threadId": "child",
        "turnId": "turn-child",
        "error": {"message": "Usage limit"},
        "willRetry": False,
    }
    error = codex_event_adapter.validate_python({"method": "error", "params": params})
    for event in (started, error, completed):
        await agent._handle_thread_event(event)
    [finished] = [e for e in seen if isinstance(e, TaskFinishedEvent)]
    assert (finished.status, finished.summary) == ("failed", "Usage limit")
    assert agent.running_tasks() == []


async def test_a_subagent_that_messages_its_parent() -> None:
    """Its item names the parent as an agent: that one is still nobody's subagent."""
    agent = CodexAgent(name="cx", enable_logging=False)

    def activity(thread_id: str, kind: str) -> ThreadItemSubAgentActivity:
        raw = {"id": thread_id, "agentPath": "/root", "agentThreadId": thread_id, "kind": kind}
        return ThreadItemSubAgentActivity.model_validate(raw)

    agent._on_subagent(activity("child", "started"), "root")
    agent._on_subagent(activity("grandchild", "started"), "child")
    agent._on_subagent(activity("root", "interacted"), "grandchild")
    agent._on_subagent(activity("child", "interacted"), "grandchild")
    assert agent._subagents.get("root") is None
    assert agent._subagents.root("grandchild") == "root"


async def test_callbacks_of_a_subagent_get_its_parents_context() -> None:
    """Its approvals are asked in the turn it works for, known yet or not."""
    agent = CodexAgent(name="cx", enable_logging=False)
    session = Session.create("cx")
    agent._thread_routes["root"] = session.session_id
    parents = {"child": "root", "grandchild": "child"}

    async def thread_read(thread_id: str) -> Any:
        parent = parents.get(thread_id)
        return SimpleNamespace(thread=SimpleNamespace(parent_thread_id=parent))

    client = SimpleNamespace(thread_read=thread_read)
    agent._client = client  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
    context = agent.get_context()
    async with agent._tool_bridge.set_run_context(context, route=session.session_id):
        assert await agent._thread_context("root") is context
        assert await agent._thread_context("grandchild") is context
        # Nobody's we know: must not be decided by whoever runs right now
        assert await agent._thread_context("stranger") is None
    agent._client = None
