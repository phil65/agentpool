"""Tests for ACP v2 session lifecycle features (delete, title, status, system prompt, notices)."""

from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

from aclientp.exceptions import RequestError
from aclientp.schema import v2
import pytest

from agentpool.agents.events import (
    CompactionEvent,
    NoticeEvent,
    PromptSuggestionEvent,
    RunErrorEvent,
    TaskFinishedEvent,
    TaskStartedEvent,
    ToolCallStartEvent,
)
from agentpool_server.acp_server.event_converter import ACPEventConverter


if TYPE_CHECKING:
    from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent


async def _collect(converter: ACPEventConverter, event: Any) -> list[Any]:
    return [u async for u in converter.convert(event)]


async def test_tool_call_start_carries_tool_name() -> None:
    event = ToolCallStartEvent(tool_call_id="t1", tool_name="bash", title="bash")
    updates = await _collect(ACPEventConverter(), event)
    assert isinstance(updates[0], v2.ToolCallSessionUpdate)
    assert updates[0].name == "bash"


async def test_compaction_updates_are_emitted_in_v2() -> None:
    starting = CompactionEvent(session_id="s", phase="starting")
    completed = CompactionEvent(session_id="s", phase="completed")

    converter = ACPEventConverter()
    first, second = [*await _collect(converter, starting), *await _collect(converter, completed)]
    assert isinstance(first, v2.CompactionUpdate)
    assert isinstance(second, v2.CompactionUpdate)
    assert (first.status, second.status) == ("in_progress", "completed")
    assert first.compaction_id == second.compaction_id


async def test_failed_compaction_carries_error() -> None:
    event = CompactionEvent(session_id="s", phase="failed", error="too large")
    [update] = await _collect(ACPEventConverter(), event)
    assert isinstance(update, v2.CompactionUpdate)
    assert (update.status, update.error) == ("failed", "too large")


async def test_notice_events_become_v2_notices() -> None:
    event = NoticeEvent(severity="warning", title="Low quota", description="10% left")
    [notice] = await _collect(ACPEventConverter(), event)
    assert notice == v2.Notice(severity="warning", title="Low quota", description="10% left")


async def test_run_errors_become_v2_notices() -> None:
    event = RunErrorEvent(message="boom", agent_name="a")
    updates = await _collect(ACPEventConverter(), event)
    assert isinstance(updates[0], v2.Notice)
    assert updates[0].severity == "error"
    assert updates[0].description == "boom"


async def test_prompt_suggestions_only_when_supported() -> None:
    event = PromptSuggestionEvent(suggestions=["run the tests"])
    assert await _collect(ACPEventConverter(), event) == []

    [update] = await _collect(ACPEventConverter(use_prompt_suggestions=True), event)
    assert isinstance(update, v2.PromptSuggestionsUpdate)
    [suggestion] = update.suggestions
    assert suggestion.prompt == [v2.TextContent(text="run the tests")]


@pytest.fixture
async def initialized_agent(acp_agent: AgentPoolACPAgent) -> AgentPoolACPAgent:
    conn: Any = acp_agent.conn
    conn.session_update = AsyncMock()
    caps = v2.ClientCapabilities(
        session=v2.ClientSessionCapabilities(prompt_suggestions=v2.PromptSuggestionsCapabilities())
    )
    await acp_agent.initialize(
        v2.InitializeRequest(
            protocol_version=2,
            info=v2.Implementation(name="test", version="1"),
            capabilities=caps,
        )
    )
    return acp_agent


async def test_initialize_advertises_session_capabilities(acp_agent: AgentPoolACPAgent) -> None:
    response = await acp_agent.initialize(
        v2.InitializeRequest(protocol_version=2, info=v2.Implementation(name="test", version="1"))
    )
    assert isinstance(response.capabilities, v2.AgentCapabilities)
    caps = response.capabilities.session
    assert isinstance(caps, v2.SessionCapabilities)
    assert v2.is_set(caps.delete)
    assert isinstance(caps.system_prompt, v2.SessionSystemPromptCapabilities)
    assert not v2.is_set(caps.system_prompt.mode)  # only `append`
    assert v2.is_set(caps.additional_directories)
    assert v2.is_set(caps.title)
    assert v2.is_set(caps.status)
    assert isinstance(response.capabilities.auth, v2.AgentAuthCapabilities)
    assert v2.is_set(response.capabilities.auth.status)


async def test_auth_status_reports_default_agent(acp_agent: AgentPoolACPAgent) -> None:
    response = await acp_agent.auth_status(v2.AuthStatusRequest())
    assert response.state == "not_required"
    assert response.accounts == []


async def test_session_lifecycle(initialized_agent: AgentPoolACPAgent) -> None:
    agent = initialized_agent
    system_prompt = v2.SystemPrompt(mode="append", content=[v2.TextContent(text="Be terse.")])
    request = v2.NewSessionRequest(
        cwd="/tmp/project",
        additional_directories=["/tmp/shared"],
        system_prompt=system_prompt,
    )
    session_id = (await agent.new_session(request)).session_id
    session = agent.session_manager.get_session(session_id)
    assert session
    assert session.supports_prompt_suggestions
    context = session.get_cwd_context()
    assert "/tmp/shared" in context
    assert "Be terse." in context

    status = await agent.session_status(v2.SessionStatusRequest(session_id=session_id))
    assert status.status == "open"

    titled = await agent.set_session_title(
        v2.SetSessionTitleRequest(session_id=session_id, title="X")
    )
    assert titled.title == "X"
    conn: Any = agent.conn
    sent = [c.args[0].update for c in conn.session_update.call_args_list]
    assert any(isinstance(u, v2.SessionInfoUpdate) and u.title == "X" for u in sent)

    await agent.delete_session(v2.DeleteSessionRequest(session_id=session_id))
    assert agent.session_manager.get_session(session_id) is None
    with pytest.raises(RequestError):
        await agent.session_status(v2.SessionStatusRequest(session_id=session_id))


async def test_background_task_completion_in_a_later_turn_is_a_notice() -> None:
    registry: dict[str, str] = {}
    started = TaskStartedEvent(task_id="t1", kind="agent", description="Scan", background=True)
    foreground = TaskStartedEvent(task_id="t2", kind="agent", description="Count")
    first_turn = ACPEventConverter(background_tasks=registry)
    assert await _collect(first_turn, started) == []
    assert await _collect(first_turn, foreground) == []
    second_turn = ACPEventConverter(background_tasks=registry)
    finished = TaskFinishedEvent(task_id="t1", status="completed", summary="3 issues")
    [notice] = await _collect(second_turn, finished)
    assert notice == v2.Notice(
        severity="info", title="Background task completed: Scan", description="3 issues"
    )
    assert await _collect(second_turn, TaskFinishedEvent(task_id="t2", status="completed")) == []
    assert registry == {}
