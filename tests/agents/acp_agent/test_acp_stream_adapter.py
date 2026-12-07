"""Tests for converting ACP v2 session updates in the ACP agent stream adapter."""

import asyncio
from typing import TYPE_CHECKING

from aclientp.schema.v2 import (
    AgentMessageChunk,
    CompactionUpdate,
    IdleStateSessionUpdate,
    ImageContent,
    Notice,
    PromptSuggestion,
    PromptSuggestionsUpdate,
    RequiresActionStateSessionUpdate,
    ResourceLink,
    RunningStateSessionUpdate,
    TextContent,
    UpdateSessionNotification,
    is_set,
)

from agentpool.agents.acp_agent.acp_agent import ACPAgent, default_init_request
from agentpool.agents.acp_agent.client_handler import ACPClientHandler
from agentpool.agents.acp_agent.session_state import ACPSessionState, TimeoutableEvent
from agentpool.agents.acp_agent.stream_adapter import AcpAgentStreamedResponse
from agentpool.agents.events import (
    CompactionEvent,
    NoticeEvent,
    PartDeltaEvent,
    PromptSuggestionEvent,
)


if TYPE_CHECKING:
    from aclientp.schema.v2 import SessionUpdate

    from agentpool.agents.events import RichAgentStreamEvent


async def _stream(*updates: SessionUpdate) -> list[RichAgentStreamEvent[str]]:
    state = ACPSessionState(session_id="remote")
    for update in updates:
        state.add_update(update)
    turn_done: asyncio.Future[IdleStateSessionUpdate] = asyncio.get_running_loop().create_future()
    turn_done.set_result(IdleStateSessionUpdate(stop_reason="end_turn"))
    response = AcpAgentStreamedResponse(
        provider_name="acp",
        state=state,
        update_event=TimeoutableEvent(),
        turn_done=turn_done,
        agent_name="agent",
        session_id="local",
    )
    return [event async for event in response._get_event_iterator()]


async def test_prompt_suggestions_inline_resource_links() -> None:
    link = ResourceLink(uri="file:///a.py", name="a.py")
    image = ImageContent(data="", mime_type="image/png")
    update = PromptSuggestionsUpdate(
        suggestions=[
            PromptSuggestion(prompt=[TextContent(text="fix "), link]),
            PromptSuggestion(prompt=[image]),
        ]
    )
    assert await _stream(update) == [
        PromptSuggestionEvent(suggestions=["fix [a.py](file:///a.py)"])
    ]


async def test_compaction_updates_start_once_per_id() -> None:
    events = await _stream(
        CompactionUpdate(compaction_id="c1", status="in_progress"),
        CompactionUpdate(compaction_id="c1", status="in_progress"),
        CompactionUpdate(compaction_id="c1", status="completed"),
        CompactionUpdate(compaction_id="c2", status="failed", error="too large"),
        CompactionUpdate(compaction_id="c3", status="cancelled"),
    )
    assert events == [
        CompactionEvent(session_id="local", phase="starting"),
        CompactionEvent(session_id="local", phase="completed"),
        CompactionEvent(session_id="local", phase="failed", error="too large"),
        CompactionEvent(session_id="local", phase="failed"),
    ]


async def test_notices_map_unknown_severity_to_info() -> None:
    events = await _stream(
        Notice(severity="warning", title="Low quota", description="10% left"),
        Notice(severity="critical", title="Custom"),
    )
    assert events == [
        NoticeEvent(severity="warning", title="Low quota", description="10% left"),
        NoticeEvent(severity="info", title="Custom"),
    ]


async def test_requires_action_does_not_end_turn_until_idle() -> None:
    """Turn ends on state_update idle, not on running or requires_action."""
    agent = ACPAgent(command="true", name="agent")
    state = agent._open_state("remote")
    handler = ACPClientHandler(agent)
    turn_done: asyncio.Future[IdleStateSessionUpdate] = asyncio.get_running_loop().create_future()
    state.turn_done = turn_done

    response = AcpAgentStreamedResponse(
        provider_name="acp",
        state=state,
        update_event=state.update_event,
        turn_done=turn_done,
        agent_name="agent",
        session_id="local",
    )

    async def feed() -> None:
        await handler.session_update(
            UpdateSessionNotification(session_id="remote", update=RunningStateSessionUpdate())
        )
        await handler.session_update(
            UpdateSessionNotification(
                session_id="remote",
                update=AgentMessageChunk(message_id="m1", content=TextContent(text="before ")),
            )
        )
        await handler.session_update(
            UpdateSessionNotification(
                session_id="remote", update=RequiresActionStateSessionUpdate()
            )
        )
        assert not turn_done.done()
        await asyncio.sleep(0.01)
        await handler.session_update(
            UpdateSessionNotification(
                session_id="remote",
                update=AgentMessageChunk(message_id="m1", content=TextContent(text="after")),
            )
        )
        await handler.session_update(
            UpdateSessionNotification(
                session_id="remote", update=IdleStateSessionUpdate(stop_reason="end_turn")
            )
        )

    feeder = asyncio.create_task(feed())
    events = [event async for event in response._get_event_iterator()]
    await feeder

    assert turn_done.done()
    assert turn_done.result().stop_reason == "end_turn"
    assert events == [
        PartDeltaEvent.text(index=0, content="before "),
        PartDeltaEvent.text(index=0, content="after"),
    ]


def test_initialize_request_advertises_v2_session_capabilities() -> None:
    request = default_init_request()
    assert request.protocol_version == 2
    assert request.info.name == "agentpool"
    assert is_set(request.capabilities)
    assert is_set(request.capabilities.session)
    assert request.capabilities.session is not None
    assert is_set(request.capabilities.session.prompt_suggestions)
    assert request.capabilities.session.prompt_suggestions is not None
