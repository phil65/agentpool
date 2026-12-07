"""ACP agents: boolean/mode config options and a failed start (issue #50.3)."""

import sys
from unittest.mock import AsyncMock

from aclientp.schema.v2 import (
    BooleanSessionConfigOption,
    SelectSessionConfigOption,
    SessionConfigSelectOption,
    SetConfigOptionBooleanRequest,
    SetConfigOptionIdRequest,
)
import pytest

from agentpool.agents.acp_agent import ACPAgent


pytestmark = pytest.mark.timeout(60)


def _agent_with_boolean_option() -> tuple[ACPAgent, AsyncMock]:
    agent = ACPAgent(command="true")
    conn = AsyncMock()
    conn.set_session_config_option.return_value = None
    agent._connection = conn
    state = agent._open_state("remote")
    state.config_options = [
        BooleanSessionConfigOption(
            config_id="auto_approve", name="Auto approve", current_value=False
        )
    ]
    return agent, conn


async def test_boolean_option_is_offered_as_a_mode_category() -> None:
    agent, _ = _agent_with_boolean_option()
    [category] = await agent.get_modes()
    assert category.id == "auto_approve"
    assert [m.value for m in category.available_modes] == ["true", "false"]
    assert category.current_mode_id == "false"


@pytest.mark.parametrize("value", [True, "true"])
async def test_boolean_option_is_set_as_a_boolean(value: str | bool) -> None:
    agent, conn = _agent_with_boolean_option()
    await agent.set_mode(value, category_id="auto_approve")
    conn.set_session_config_option.assert_awaited_once_with(
        SetConfigOptionBooleanRequest(session_id="remote", config_id="auto_approve", value=True)
    )


async def test_set_mode_by_semantic_category_sets_underlying_config_option() -> None:
    agent = ACPAgent(command="true")
    conn = AsyncMock()
    conn.set_session_config_option.return_value = None
    agent._connection = conn
    state = agent._open_state("remote")
    state.config_options = [
        SelectSessionConfigOption(
            config_id="__v1_mode__",
            name="Mode",
            category="mode",
            current_value="ask",
            options=[
                SessionConfigSelectOption(value="ask", name="Ask"),
                SessionConfigSelectOption(value="code", name="Code"),
            ],
        )
    ]
    await agent.set_mode("code", category_id="mode")
    conn.set_session_config_option.assert_awaited_once_with(
        SetConfigOptionIdRequest(session_id="remote", config_id="__v1_mode__", value="code")
    )


async def test_a_failed_start_stops_the_process() -> None:
    agent = ACPAgent(command=sys.executable, args=["-c", "pass"])  # Exits before initialize
    with pytest.raises(RuntimeError):
        await agent.__aenter__()
    assert agent._process is None
    assert agent._connection is None
