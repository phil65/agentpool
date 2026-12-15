"""Approval requests of the Codex agent follow the user's decision."""

from dataclasses import replace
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


# --- rules ---------------------------------------------------------------------------------


def _command(command: str, prefix: list[str] | None, **fields: Any) -> dict[str, Any]:
    """A command approval as Codex sends it, proposing ``prefix`` as a rule."""
    decisions: list[Any] = ["accept"]
    if prefix:
        decisions.append({"acceptWithExecpolicyAmendment": {"execpolicy_amendment": prefix}})
    return {
        **IDS,
        "kind": "command",
        "command": command,
        "cwd": "/tmp",
        "proposedExecpolicyAmendment": prefix,
        "availableDecisions": [*decisions, "cancel"],
        **fields,
    }


class _Picking(MockInputProvider):
    """Approves with the ``pick``-th rule offered (None: this call only)."""

    def __init__(self, pick: int | None) -> None:
        super().__init__()
        self.pick = pick
        self.offered: list[list[str]] = []

    async def get_tool_confirmation(self, context: Any, tool_description: str = "") -> Any:
        self.offered.append([rule.label for rule in context.rules])
        return Approve() if self.pick is None else Approve(rule=context.rules[self.pick])


async def _answer(agent: CodexAgent, provider: MockInputProvider, raw: dict[str, Any]) -> Any:
    params = CommandExecutionRequestApprovalParams.model_validate(raw)
    # As in a turn of the agent's session
    context = replace(agent.get_context(input_provider=provider), runtime=agent._runtime)
    async with agent._tool_bridge.set_run_context(context):
        response = await agent._on_approval(params)
    return response.model_dump(by_alias=True, exclude_none=True)["decision"]


GIT_STATUS = "/bin/bash -lc 'git status'"


async def test_a_command_rule_for_good_is_codexs() -> None:
    agent = CodexAgent(name="x")
    provider = _Picking(1)
    answer = await _answer(agent, provider, _command(GIT_STATUS, ["git", "status"]))
    assert provider.offered == [
        [
            "Allow commands starting with `git status` for this session",
            "Always allow commands starting with `git status` in every project",
        ]
    ]
    assert answer == {"acceptWithExecpolicyAmendment": {"execpolicy_amendment": ["git", "status"]}}
    assert agent.session.overrides.command_prefixes == []


async def test_a_command_rule_for_the_session_is_kept_by_the_session() -> None:
    agent = CodexAgent(name="x")
    picking = _Picking(0)
    assert await _answer(agent, picking, _command(GIT_STATUS, ["git", "status"])) == "accept"
    assert agent.session.overrides.command_prefixes == [["git", "status"]]
    # A later command with that prefix runs without asking; anything else is asked about
    asking = _Picking(None)
    later = "/bin/bash -lc 'git status --short src'"
    assert await _answer(agent, asking, _command(later, ["git", "status", "--short"])) == "accept"
    assert asking.offered == []
    for command in (
        "/bin/bash -lc 'git status; rm -rf build'",
        "/bin/bash -lc 'git status && rm -rf build'",
        "/bin/bash -lc 'git status $(rm -rf build)'",
        "/bin/bash -lc 'git status > /etc/passwd'",
        "/bin/bash -lc 'git status\nrm -rf build'",
        "/bin/bash -lc 'git stash'",
        "/bin/bash -lc 'git\rstatus'",  # One word for bash
        "git status '&&' rm -rf build",  # Without a shell: nothing shell-like either
    ):
        await _answer(agent, asking, _command(command, ["git"]))
    assert len(asking.offered) == 8
    # Nor when a rule of the user's wants it asked about (Codex then proposes no rule)
    await _answer(agent, asking, _command(later, None))
    assert len(asking.offered) == 9
    # Denying every command for the session wins over the prefix
    agent.session.overrides.tool_decisions["command_execution"] = "deny"
    assert await _answer(agent, asking, _command(later, ["git", "status"])) == "decline"
    assert len(asking.offered) == 9


async def test_hosts() -> None:
    raw = {
        **IDS,
        "networkApprovalContext": {"host": "pypi.org", "protocol": "https"},
        "proposedNetworkPolicyAmendments": [{"host": "pypi.org", "action": "allow"}],
        "availableDecisions": [
            "accept",
            "acceptForSession",
            {
                "applyNetworkPolicyAmendment": {
                    "network_policy_amendment": {"host": "pypi.org", "action": "allow"}
                }
            },
            "cancel",
        ],
    }
    agent = CodexAgent(name="x")
    provider = _Picking(0)
    assert await _answer(agent, provider, raw) == "acceptForSession"
    assert provider.offered == [
        [
            "Allow network access to `pypi.org` for this session",
            "Always allow network access to `pypi.org` in every project",
        ]
    ]
    answer = await _answer(agent, _Picking(1), raw)
    assert answer == {
        "applyNetworkPolicyAmendment": {
            "network_policy_amendment": {"host": "pypi.org", "action": "allow"}
        }
    }


async def test_a_tool_of_a_configured_mcp_server_for_good() -> None:
    agent = CodexAgent(name="x")
    provider = _Picking(0)
    params = McpElicitationFormParams.model_validate({
        "threadId": "t",
        "turnId": "u",
        "serverName": "codes",
        "mode": "form",
        "message": "Allow?",
        "requestedSchema": {"type": "object", "properties": {}},
        "_meta": {
            "codex_approval_kind": "mcp_tool_call",
            "persist": ["session", "always"],
            "tool_name": "alpha",
        },
    })
    async with agent._tool_bridge.set_run_context(agent.get_context(input_provider=provider)):
        response = await agent._on_mcp_elicitation(params)
    assert provider.offered == [
        ["Always allow every `codes/alpha` call (in Codex's configuration)"]
    ]
    assert response.model_dump(by_alias=True, exclude_none=True) == {
        "action": "accept",
        "_meta": {"persist": "always"},
    }
