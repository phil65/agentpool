"""Turns of the Codex agent: how they end, and what joins their stream."""

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from codexed.exceptions import TransportClosedError, TurnFailedError
from codexed.models.events import codex_event_adapter
from pydantic import BaseModel
import pytest

from agentpool.agents.codex_agent import CodexAgent
from agentpool.agents.events import NoticeEvent, RunErrorEvent, StreamCompleteEvent
from agentpool_config.mcp_server import StdioMCPServerConfig


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def _event(method: str, **params: Any) -> Any:
    raw = {"method": method, "params": {"threadId": "t", "turnId": "u", **params}}
    return codex_event_adapter.validate_python(raw)


def _message(text: str) -> list[Any]:
    item = {"type": "agentMessage", "id": text, "text": text}
    return [
        _event("item/started", item=item | {"text": ""}, startedAtMs=1),
        _event("item/agentMessage/delta", itemId=text, delta=text),
        _event("item/completed", item=item, completedAtMs=2),
    ]


class _Thread:
    thread_id = "t"
    response = SimpleNamespace(model="gpt-6-luna")

    def __init__(self, *events: Any, agent: CodexAgent[Any, Any] | None = None) -> None:
        self.events = events
        self.agent = agent
        self.options: dict[str, Any] = {}

    async def turn_interrupt(self, turn_id: str) -> None: ...

    async def turn_stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        self.options = kwargs
        for event in self.events:
            if isinstance(event, Exception):
                raise event
            if isinstance(event, NoticeEvent):  # As a tool of ours on the bridge does
                assert self.agent is not None
                await self.agent.emit_event(event)
            else:
                yield event


async def _run(agent: CodexAgent[Any, Any], thread: _Thread) -> list[Any]:
    agent._client = SimpleNamespace()  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
    agent._open_thread(thread)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
    try:
        return [event async for event in agent.run_stream("go")]
    finally:
        agent._client = None


async def test_a_failed_turn_ends_with_its_error() -> None:
    error = {"message": "You've hit your usage limit.", "codexErrorInfo": "usageLimitExceeded"}
    thread = _Thread(
        *_message("Let me"),
        _event("error", error=error, willRetry=False),
        TurnFailedError("You've hit your usage limit.", turn_id="u"),
    )
    events = await _run(CodexAgent(name="cx", enable_logging=False), thread)
    run_error, complete = events[-2:]
    assert isinstance(run_error, RunErrorEvent)
    assert run_error.code == "usageLimitExceeded"
    assert run_error.quota_exceeded is not None
    assert isinstance(complete, StreamCompleteEvent)
    assert complete.message.finish_reason == "error"
    assert complete.message.content == "Let me"


async def test_a_lost_connection_is_reported_and_raised() -> None:
    agent = CodexAgent(name="cx", enable_logging=False)
    seen: list[Any] = []

    async def collect(_: Any, event: Any) -> None:
        seen.append(event)

    agent.event_handler.add_handler(collect)
    with pytest.raises(TransportClosedError):
        await _run(agent, _Thread(TransportClosedError("gone")))
    assert isinstance(seen[-1], RunErrorEvent)


async def test_events_of_our_tools_join_the_stream_at_once() -> None:
    agent = CodexAgent(name="cx", enable_logging=False)
    notice = NoticeEvent(title="from a tool")
    thread = _Thread(*_message("a"), notice, *_message("b"), agent=agent)
    events = await _run(agent, thread)
    assert notice in events
    assert events.index(notice) < len(events) - 1


async def test_the_turns_settings() -> None:
    agent = CodexAgent(name="cx", reasoning_effort="high", enable_logging=False)
    thread = _Thread(*_message("a"))
    complete = (await _run(agent, thread))[-1]
    assert thread.options["summary"] == "auto"  # Else Codex shares no thinking
    assert thread.options["effort"] == "high"
    assert complete.message.model_name == "gpt-6-luna"  # Codex's choice: none was made here


async def test_structured_output_comes_from_the_last_message() -> None:
    class Answer(BaseModel):
        a: int

    agent = CodexAgent(name="cx", output_type=Answer, enable_logging=False)
    events = await _run(agent, _Thread(*_message("Let me look."), *_message('{"a": 1}')))
    assert events[-1].message.content == Answer(a=1)


def _server(name: str, status: str) -> Any:
    raw = {"method": "mcpServer/startupStatus/updated"}
    params = {"threadId": "t", "name": name, "status": status}
    return codex_event_adapter.validate_python(raw | {"params": params})


async def test_the_first_turn_waits_for_our_mcp_servers() -> None:
    """Codex would start the turn without the tools of servers not ready yet."""
    servers = [StdioMCPServerConfig(name="codes", command="x")]
    agent = CodexAgent(name="cx", mcp_servers=servers, enable_logging=False)
    thread = _Thread(*_message("a"))
    run = asyncio.create_task(_run(agent, thread))
    await asyncio.sleep(0.02)
    assert not thread.options  # Not reported yet, which can take a moment
    for name in ("codes", "the_users_own"):  # Theirs isn't ours to wait for
        await agent._on_codex_event(_server(name, "starting"))
    await asyncio.sleep(0.02)
    assert not thread.options  # No turn yet
    await agent._on_codex_event(_server("codes", "ready"))
    events = await asyncio.wait_for(run, 5)
    assert thread.options
    assert not [e for e in events if isinstance(e, NoticeEvent)]


async def test_a_server_that_takes_too_long_is_named() -> None:
    servers = [StdioMCPServerConfig(name="slow", command="x", init_timeout=0.01)]
    agent = CodexAgent(name="cx", mcp_servers=servers, enable_logging=False)
    await agent._on_codex_event(_server("slow", "starting"))
    events = await _run(agent, _Thread(*_message("a")))
    [notice] = [e for e in events if isinstance(e, NoticeEvent)]
    assert notice.title == "MCP servers still starting: slow"
    assert events[-1].message.content == "a"


async def test_an_interrupt_ends_the_wait_for_mcp_servers() -> None:
    servers = [StdioMCPServerConfig(name="slow", command="x")]
    agent = CodexAgent(name="cx", mcp_servers=servers, enable_logging=False)
    await agent._on_codex_event(_server("slow", "starting"))
    run = asyncio.create_task(_run(agent, _Thread()))
    await asyncio.sleep(0.02)
    await agent.interrupt()
    await asyncio.wait_for(run, 5)


async def test_servers_codex_does_not_report_cost_the_first_turn_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agentpool.agents.codex_agent.codex_agent.MCP_REPORT_TIMEOUT", 0.01)
    servers = [
        StdioMCPServerConfig(name="codes", command="x"),
        StdioMCPServerConfig(name="off", command="x", enabled=False),
    ]
    agent = CodexAgent(name="cx", mcp_servers=servers, enable_logging=False)
    await _run(agent, _Thread(*_message("a")))
    assert agent._mcp_status["t"] == {"codes": "cancelled"}
