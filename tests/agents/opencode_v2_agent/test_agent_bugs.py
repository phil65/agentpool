"""Permissions, metadata, steering, variants and startup of the OpenCode V2 agent (#73)."""

import asyncio
from contextvars import copy_context
import sys
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import httpx2
import pytest

from agentpool.agents.events import ToolCallProgressEvent
from agentpool.agents.opencode_v2_agent.config_options import (
    PermissionModeOption,
    VariantOption,
)
from agentpool.agents.opencode_v2_agent.events import V2EventTracker, tool_metadata_events
from agentpool.agents.opencode_v2_agent.opencode_v2_agent import OpenCodeV2Agent
from agentpool.agents.opencode_v2_agent.session_state import V2Turn
from agentpool.models.opencode_v2_agents import OpenCodePermissionRuleConfig
from agentpool.sessions import Session
from agentpool.tools.decisions import Deny
from agentpool.ui.mock_provider import MockInputProvider
from opencode_v2_sdk.models import PermissionAskedData


if TYPE_CHECKING:
    from pathlib import Path


def _agent(**kwargs: Any) -> tuple[OpenCodeV2Agent, AsyncMock]:
    client = AsyncMock()
    agent = OpenCodeV2Agent(name="oc", client=client, enable_logging=False, **kwargs)
    return agent, client


def _turn(session_id: str) -> V2Turn:
    tracker = V2EventTracker(session_id=session_id, agent_name="oc", message_id="m1")
    return V2Turn(session_id, tracker, None, copy_context())


async def test_explicit_ask_rules_go_to_the_input_provider() -> None:
    """#73.1: with explicit rules, an ``ask`` isn't approved by the default mode."""
    rule = OpenCodePermissionRuleConfig(action="bash", resource="*", effect="ask")
    agent, client = _agent(permissions=[rule])
    provider = MockInputProvider(tool_confirmation=Deny())
    request = PermissionAskedData(
        id="per_1", session_id="ses_1", action="bash", resources=["rm -rf /"]
    )

    await agent._handle_permission(client, request, provider)

    client.reply_permission.assert_awaited_once_with("ses_1", "per_1", "reject", message=None)
    assert provider.calls
    assert PermissionModeOption().current(agent) == "ask"


async def test_choosing_a_permission_mode_replaces_explicit_rules() -> None:
    rule = OpenCodePermissionRuleConfig(action="bash", resource="*", effect="ask")
    agent, client = _agent(permissions=[rule])
    agent._own_sdk_session_id = "ses_1"

    await PermissionModeOption()._apply(agent, "deny")

    [call] = client.update_session.await_args_list
    rules = call.args[1].permissions
    assert [(r.action, r.resource, r.effect) for r in rules] == [("*", "*", "deny")]


def test_results_without_filediffs_are_no_diffs() -> None:
    """#73.2: another tool's ``results`` metadata doesn't raise KeyError."""
    events = tool_metadata_events("c1", "grep", {}, {"results": [{"file": "a.py", "line": 1}]})
    assert not any(isinstance(e, ToolCallProgressEvent) and e.items for e in events)


async def test_steering_an_explicit_sessions_turn_reaches_its_v2_session() -> None:
    """#73.3: steering targets the running turn's V2 session, not the default one."""
    agent, client = _agent()
    agent._own_sdk_session_id = "ses_default"
    session = Session.create(agent.name)
    session.set_sdk_session_id("ses_explicit")
    agent.runtime(session)
    agent._turns["ses_explicit"] = _turn("ses_explicit")

    await agent.steer("pivot", session_id=session.session_id)

    [call] = client.send_prompt.await_args_list
    assert call.args[0] == "ses_explicit"
    assert call.args[1].text == "pivot"


async def test_steering_another_session_waits_for_its_turn() -> None:
    agent, client = _agent()
    other = Session.create(agent.name)
    other.set_sdk_session_id("ses_other")
    agent.runtime(other)
    agent._turns["ses_running"] = _turn("ses_running")

    await agent.steer("later", session_id=other.session_id)

    client.send_prompt.assert_not_awaited()


async def test_a_variant_applies_to_the_servers_default_model() -> None:
    """#73.4: without a configured model, the active one gets the variant."""
    agent, client = _agent()
    client.list_models.return_value = []
    agent._own_sdk_session_id = "ses_1"
    agent._active_model_name = "anthropic/claude-sonnet-4-5"

    await VariantOption()._apply(agent, "high")

    [call] = client.switch_model.await_args_list
    ref = call.args[1]
    assert (ref.provider_id, ref.id, ref.variant) == ("anthropic", "claude-sonnet-4-5", "high")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell script as fake server")
async def test_a_cancelled_start_stops_the_server_process(tmp_path: Path) -> None:
    """#73.5: a cancellation while waiting for the server doesn't leak its process."""
    fake = tmp_path / "opencode"
    fake.write_text("#!/bin/sh\nexec sleep 60\n")
    fake.chmod(0o755)
    agent = OpenCodeV2Agent(name="oc", command=str(fake), enable_logging=False)
    started: list[Any] = []

    async def never_ready(*args: Any) -> None:
        started.append(agent._process)
        raise asyncio.CancelledError

    agent._wait_for_server = never_ready  # type: ignore[method-assign]  # ty:ignore[invalid-assignment]

    with pytest.raises(asyncio.CancelledError):
        await agent._spawn_server()

    [process] = started
    assert process.returncode is not None
    assert agent._process is None


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell script as fake server")
async def test_a_failed_start_stops_what_it_started(tmp_path: Path) -> None:
    """#73.5: a failure after spawning the server stops it (no __aexit__ otherwise)."""
    fake = tmp_path / "opencode"
    fake.write_text("#!/bin/sh\nexec sleep 60\n")
    fake.chmod(0o755)
    agent = OpenCodeV2Agent(name="oc", command=str(fake), enable_logging=False)
    started: list[Any] = []

    async def ready(*args: Any) -> None:
        started.append(agent._process)

    agent._wait_for_server = ready  # type: ignore[method-assign]  # ty:ignore[invalid-assignment]

    with pytest.raises(httpx2.ConnectError):  # The fake server listens nowhere
        await agent.__aenter__()

    [process] = started
    assert process.returncode is not None
    assert agent._process is None
    assert agent._client is None
