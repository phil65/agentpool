"""Approval requests of the Codex agent follow the user's decision."""

from typing import TYPE_CHECKING, Any

from codexed import CodexClient
from codexed.models import CommandExecutionRequestApprovalParams, McpElicitationFormParams
import pytest

from agentpool.agents.codex_agent import CodexAgent
from agentpool.tools.decisions import Approve, Deny
from agentpool.ui.mock_provider import MockInputProvider


if TYPE_CHECKING:
    from agentpool.tools.decisions import ToolDecision


IDS = {"threadId": "t", "turnId": "u", "itemId": "i", "startedAtMs": 1}
REQUESTS: dict[str, dict[str, Any]] = {
    "item/commandExecution/requestApproval": {
        **IDS,
        "kind": "command",
        "command": "rm -rf build",
        "cwd": "/tmp",
        "proposedExecpolicyAmendment": ["rm", "-rf", "build"],
        "availableDecisions": [
            "accept",
            {"acceptWithExecpolicyAmendment": {"execpolicy_amendment": ["rm", "-rf", "build"]}},
            "cancel",
        ],
    },
    "item/fileChange/requestApproval": {**IDS, "reason": None, "grantRoot": None},
}
"""As codex-cli 0.174 sends them."""


@pytest.mark.parametrize("method", list(REQUESTS))
@pytest.mark.parametrize(
    ("confirmation", "answer"),
    [
        (Approve(), "accept"),
        (Approve(scope="session"), "accept"),  # The session remembers it itself
        (Deny(), "decline"),
        (Deny(stop=True), "cancel"),
    ],
)
async def test_the_answer_codex_gets(
    method: str, confirmation: ToolDecision, answer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From the request on the wire to the answer on the wire: Codex reads nothing else."""
    agent = CodexAgent(name="x")
    client = CodexClient(on_approval=agent._on_approval)
    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    monkeypatch.setattr(client.dispatch._transport, "send", send)
    provider = MockInputProvider(tool_confirmation=confirmation)
    async with agent._tool_bridge.set_run_context(agent.get_context(input_provider=provider)):
        await client._handle_server_request(method, 1, REQUESTS[method])
    assert [m.get("result") for m in sent] == [{"decision": answer}]


async def test_what_the_user_is_asked() -> None:
    agent = CodexAgent(name="x")
    provider = MockInputProvider(tool_confirmation=Approve())
    raw = REQUESTS["item/commandExecution/requestApproval"]
    params = CommandExecutionRequestApprovalParams.model_validate(raw)
    async with agent._tool_bridge.set_run_context(agent.get_context(input_provider=provider)):
        await agent._on_approval(params)
    context = provider.calls[0].args[0]
    assert (context.tool_name, context.tool_call_id) == ("command_execution", "i")
    assert context.tool_input["command"] == "rm -rf build"


@pytest.mark.parametrize(
    ("confirmation", "granted"),
    [(Approve(), {"network": {"enabled": True}}), (Deny(), {}), (Deny(stop=True), {})],
)
async def test_more_permissions(confirmation: ToolDecision, granted: dict[str, Any]) -> None:
    from codexed.models import PermissionsRequestApprovalParams

    agent = CodexAgent(name="x")
    provider = MockInputProvider(tool_confirmation=confirmation)
    raw = {**IDS, "cwd": "/tmp", "permissions": {"network": {"enabled": True}}}
    params = PermissionsRequestApprovalParams.model_validate(raw)
    async with agent._tool_bridge.set_run_context(agent.get_context(input_provider=provider)):
        response = await agent._on_approval(params)
    answer = response.model_dump(by_alias=True, exclude_none=True)
    assert answer == {"permissions": granted, "scope": "turn"}


@pytest.mark.parametrize(
    ("confirmation", "answer"),
    [(Approve(), "accept"), (Deny(), "decline"), (Deny(stop=True), "cancel")],
)
async def test_tools_of_mcp_servers(confirmation: ToolDecision, answer: str) -> None:
    """Codex asks with an elicitation without fields: the user gets a tool to approve."""
    agent = CodexAgent(name="x")
    provider = MockInputProvider(tool_confirmation=confirmation)
    params = McpElicitationFormParams.model_validate({
        "threadId": "t",
        "turnId": "u",
        "serverName": "codes",
        "mode": "form",
        "message": 'Allow the codes MCP server to run tool "alpha"?',
        "requestedSchema": {"type": "object", "properties": {}},
        "_meta": {
            "codex_approval_kind": "mcp_tool_call",
            "persist": ["session", "always"],
            "tool_name": "alpha",
            "tool_params": {"x": 1},
        },
    })
    async with agent._tool_bridge.set_run_context(agent.get_context(input_provider=provider)):
        response = await agent._on_mcp_elicitation(params)
    assert response.action == answer
    [call] = provider.calls
    assert (call.args[0].tool_name, call.args[0].tool_input) == ("codes/alpha", {"x": 1})
