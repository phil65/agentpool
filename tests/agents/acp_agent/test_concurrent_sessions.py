"""Sessions of one ACP v2 agent: an ACP session each, over one connection."""

from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

from aclientp.schema.v2 import (
    AgentMessageChunk,
    CancelledPermissionOutcome,
    CommandPermissionSubject,
    ConfigOptionUpdate,
    Cost,
    NewSessionResponse,
    PermissionOption,
    ReplayComplete,
    RequestPermissionRequest,
    RequestPermissionResponse,
    SelectedPermissionOutcome,
    SessionInfoUpdate,
    TextContent,
    ToolCallPermissionSubject,
    ToolCallUpdate,
    UpdateSessionNotification,
    UsageUpdate,
)
from exxec import LocalExecutionEnvironment
import pytest

from agentpool.agents.acp_agent import ACPAgent
from agentpool.agents.acp_agent.client_handler import ACPClientHandler
from agentpool.agents.modes import ConfigOptionChanged
from agentpool.sessions import Session
from agentpool.sessions.environment import SessionEnvironment, use_session_environment
from agentpool.tools.decisions import Approve, Deny
from agentpool.ui.mock_provider import MockInputProvider
from agentpool_server.opencode_v2_server.session_environment import SessionEnvironments


if TYPE_CHECKING:
    from pathlib import Path

    from agentpool.tools.decisions import ToolDecision


def _agent_with_two_sessions() -> tuple[ACPAgent[None], Session, Session]:
    agent = ACPAgent(command="true", name="nested")
    first, second = Session.create("nested"), Session.create("nested")
    for session, acp_id in ((first, "acp-1"), (second, "acp-2")):
        with agent.use_session(session):
            agent._open_state(acp_id)
    return agent, first, second


def _chunk(acp_id: str, text: str) -> UpdateSessionNotification:
    update = AgentMessageChunk(message_id="m1", content=TextContent(text=text))
    return UpdateSessionNotification(session_id=acp_id, update=update)


async def test_updates_go_to_the_state_of_their_session() -> None:
    agent, first, second = _agent_with_two_sessions()
    handler = ACPClientHandler(agent)
    await handler.session_update(_chunk("acp-2", "for second"))
    await handler.session_update(_chunk("acp-unknown", "dropped"))
    assert not agent._states["acp-1"].has_pending_updates()
    assert agent._states["acp-2"].update_event.is_set()
    assert len(agent._states["acp-2"].updates) == 1
    with agent.use_session(second):
        assert agent._sdk_session_id == "acp-2"
    assert (first.sdk_session_id, second.sdk_session_id) == ("acp-1", "acp-2")


async def test_config_changes_carry_their_session() -> None:
    agent, first, _second = _agent_with_two_sessions()
    changes: list[Any] = []
    agent.state_updated.connect(changes.append)
    handler = ACPClientHandler(agent)
    option = {
        "type": "select",
        "configId": "model",
        "name": "Model",
        "currentValue": "b",
        "options": [{"value": "a", "name": "A"}, {"value": "b", "name": "B"}],
    }
    update = ConfigOptionUpdate.model_validate({"configOptions": [option]})
    await handler.session_update(UpdateSessionNotification(session_id="acp-1", update=update))
    assert changes == [ConfigOptionChanged("model", "b", session_id=first.session_id)]


async def test_session_info_usage_and_replay_complete_updates() -> None:
    agent, _first, _second = _agent_with_two_sessions()
    handler = ACPClientHandler(agent)
    state = agent._states["acp-1"]

    await handler.session_update(
        UpdateSessionNotification(
            session_id="acp-1",
            update=SessionInfoUpdate(title="My Session", updated_at="2026-01-01T00:00:00Z"),
        )
    )
    assert state.title == "My Session"
    assert state.updated_at == "2026-01-01T00:00:00Z"

    # Patch semantics: None clears title, omitted updated_at stays unchanged
    await handler.session_update(
        UpdateSessionNotification(session_id="acp-1", update=SessionInfoUpdate(title=None))
    )
    assert state.title is None
    assert state.updated_at == "2026-01-01T00:00:00Z"

    await handler.session_update(
        UpdateSessionNotification(
            session_id="acp-1",
            update=UsageUpdate(used=500, size=10000, cost=Cost(amount=0.05, currency="USD")),
        )
    )
    assert (state.context_used, state.context_size) == (500, 10000)
    assert state.session_cost == Cost(amount=0.05, currency="USD")

    # Usage is a patch too: omitted fields stay, None clears
    await handler.session_update(
        UpdateSessionNotification(session_id="acp-1", update=UsageUpdate(used=800))
    )
    assert (state.context_used, state.context_size) == (800, 10000)
    await handler.session_update(
        UpdateSessionNotification(session_id="acp-1", update=UsageUpdate(size=None, cost=None))
    )
    assert (state.context_used, state.context_size, state.session_cost) == (800, None, None)

    state.start_load()
    await handler.session_update(_chunk("acp-1", "replayed"))
    await handler.session_update(
        UpdateSessionNotification(session_id="acp-1", update=ReplayComplete())
    )
    await handler.session_update(_chunk("acp-1", "live"))
    assert state.replay_complete is True
    assert state.is_loading is False
    replayed = state.finish_load()
    assert len(replayed) == 1


def _permission(acp_id: str) -> RequestPermissionRequest:
    return RequestPermissionRequest(
        session_id=acp_id,
        title="Allow write?",
        subject=ToolCallPermissionSubject(
            tool_call=ToolCallUpdate(tool_call_id="t1", name="write", title="Write file")
        ),
        options=[PermissionOption(option_id="ok", name="Allow", kind="allow_once")],
    )


async def test_permission_requests_go_to_their_sessions_callback() -> None:
    agent, first, second = _agent_with_two_sessions()
    denied = RequestPermissionResponse(outcome=CancelledPermissionOutcome())
    forwarded = {
        first.session_id: AsyncMock(return_value=denied),
        second.session_id: AsyncMock(return_value=denied),
    }
    for session_id, callback in forwarded.items():
        agent.set_permission_callback(callback, session_id=session_id)
    await ACPClientHandler(agent).request_permission(_permission("acp-2"))
    forwarded[first.session_id].assert_not_awaited()
    forwarded[second.session_id].assert_awaited_once()


async def test_permission_requests_use_their_turns_input_provider() -> None:
    agent, _first, _second = _agent_with_two_sessions()
    allowing, denying = MockInputProvider(), MockInputProvider(tool_confirmation=Deny())
    agent._states["acp-1"].input_provider = denying
    agent._states["acp-2"].input_provider = allowing
    response = await ACPClientHandler(agent).request_permission(_permission("acp-2"))
    assert response.outcome.outcome == "selected"
    assert [c.method for c in allowing.calls] == ["get_tool_confirmation"]
    assert denying.calls == []


async def test_command_permission_subject() -> None:
    agent, _first, _second = _agent_with_two_sessions()
    provider = MockInputProvider(tool_confirmation=Approve())
    agent._states["acp-2"].input_provider = provider
    request = RequestPermissionRequest(
        session_id="acp-2",
        title="Run shell command",
        subject=CommandPermissionSubject(command="rm -rf /tmp/x", cwd="/tmp", tool_call_id="c1"),
        options=[PermissionOption(option_id="ok", name="Allow", kind="allow_once")],
    )
    response = await ACPClientHandler(agent).request_permission(request)
    assert isinstance(response.outcome, SelectedPermissionOutcome)
    assert response.outcome.option_id == "ok"
    assert len(provider.calls) == 1
    assert provider.calls[0].args[0].tool_name == "Run shell command"
    assert provider.calls[0].args[0].tool_input == {"command": "rm -rf /tmp/x", "cwd": "/tmp"}


_OPTIONS = [
    PermissionOption(option_id=kind, name=kind, kind=kind)
    for kind in ("allow_once", "allow_always", "reject_once", "reject_always")
]


@pytest.mark.parametrize(
    ("decision", "option_id"),
    [
        (Approve(), "allow_once"),
        (Approve(scope="session"), "allow_always"),
        (Deny(), "reject_once"),  # A denial, not a cancelled turn
        (Deny(scope="session"), "reject_always"),
        (Deny(stop=True), None),  # Cancelled
    ],
)
async def test_decisions_pick_the_agents_option_of_their_kind(
    decision: ToolDecision, option_id: str | None
) -> None:
    agent, _first, _second = _agent_with_two_sessions()
    agent._states["acp-2"].input_provider = MockInputProvider(tool_confirmation=decision)
    request = RequestPermissionRequest(
        session_id="acp-2",
        title="write",
        subject=ToolCallPermissionSubject(
            tool_call=ToolCallUpdate(tool_call_id="t1", title="write")
        ),
        options=_OPTIONS,
    )
    response = await ACPClientHandler(agent).request_permission(request)
    match response.outcome:
        case SelectedPermissionOutcome(option_id=selected):
            assert selected == option_id
        case _:
            assert option_id is None


async def test_sessions_work_in_their_own_directory(tmp_path: Path) -> None:
    """Each ACP session is made in the working directory of the session it is for (#150)."""
    agent = ACPAgent(command="true", name="nested", cwd=str(tmp_path / "configured"))
    connection = AsyncMock()
    connection.new_session.side_effect = [
        NewSessionResponse(session_id="acp-1"),
        NewSessionResponse(session_id="acp-2"),
    ]
    agent._connection = connection
    env = LocalExecutionEnvironment(cwd=str(tmp_path / "project"))
    project = SessionEnvironment(env)
    with agent.use_session(Session.create("nested")), use_session_environment(project):
        await agent._create_session()
    with agent.use_session(Session.create("nested")):
        await agent._create_session()
    directories = [call.args[0].cwd for call in connection.new_session.call_args_list]
    assert directories == [str(tmp_path / "project"), str(tmp_path / "configured")]


async def test_serve_opencode_works_in_the_sessions_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also when that is the process's own, not the agent's configured one."""
    monkeypatch.chdir(tmp_path)
    agent = ACPAgent(command="true", name="nested", cwd="../configured")
    env = await SessionEnvironments().get(agent, str(tmp_path), {})
    with use_session_environment(SessionEnvironment(env)):
        assert agent._resolve_cwd() == str(tmp_path)
    assert agent._resolve_cwd() == str(tmp_path.parent / "configured")
