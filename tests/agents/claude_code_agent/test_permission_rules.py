"""Rules Claude Code proposes with a permission request, offered to the user and applied."""

from typing import Any

from clawd_code_sdk import PermissionResultAllow
from clawd_code_sdk.models.permissions import (
    DirectoryPermissionUpdate,
    ModePermissionUpdate,
    PermissionRuleValue,
    PermissionUpdate,
    RulePermissionUpdate,
    ToolPermissionContext,
)
from pydantic import TypeAdapter
import pytest

from agentpool.agents.claude_code_agent import ClaudeCodeAgent
from agentpool.agents.claude_code_agent.permission_rules import proposed_rules
from agentpool.agents.modes import ConfigOptionChanged
from agentpool.tools.decisions import Approve, PermissionRule
from agentpool.ui.mock_provider import MockInputProvider


_UPDATES = TypeAdapter(list[PermissionUpdate])
CWD = "/work"


def _suggested(*updates: dict[str, Any]) -> list[PermissionUpdate]:
    """Suggestions as Claude Code 2.1.347 sends them (recorded live)."""
    return _UPDATES.validate_python(list(updates))


def _bash(*contents: str, destination: str = "localSettings") -> dict[str, Any]:
    rules = [{"toolName": "Bash", "ruleContent": content} for content in contents]
    return {"type": "addRules", "rules": rules, "behavior": "allow", "destination": destination}


ACCEPT_EDITS = {"type": "setMode", "mode": "acceptEdits", "destination": "session"}


def _labels(rules: dict[PermissionRule, list[PermissionUpdate]]) -> list[str]:
    return [rule.label for rule in rules]


def test_a_command_rule_for_the_session_and_for_good() -> None:
    rules = proposed_rules(_suggested(_bash("npm install *")), tool_name="Bash", cwd=CWD)
    assert _labels(rules) == [
        "Allow commands starting with `npm install` for this session",
        "Always allow commands starting with `npm install` in this project",
    ]
    in_session, for_good = rules.values()
    rule = RulePermissionUpdate(
        type="addRules",
        rules=[PermissionRuleValue(tool_name="Bash", rule_content="npm install *")],
        behavior="allow",
        destination="session",
    )
    assert in_session == [rule]
    assert for_good == [rule.model_copy(update={"destination": "localSettings"})]


def test_every_rule_of_a_compound_command_is_named() -> None:
    suggested = _suggested(_bash("git commit *", "touch y *"))
    [label, _] = _labels(proposed_rules(suggested, tool_name="Bash", cwd=CWD))
    assert label == (
        "Allow commands starting with `git commit` and commands starting with `touch y`"
        " for this session"
    )


def test_a_command_rule_does_not_switch_to_accepting_all_edits() -> None:
    """The CLI proposes the mode as an alternative: taking it along would allow every edit."""
    directories = {"type": "addDirectories", "directories": [CWD], "destination": "session"}
    suggested = _suggested(_bash("touch c.txt"), directories, ACCEPT_EDITS)
    rules = proposed_rules(suggested, tool_name="Bash", cwd=CWD, may_accept_edits=True)
    assert _labels(rules) == [
        "Allow the command `touch c.txt` for this session",
        "Always allow the command `touch c.txt` in this project",
    ]
    for updates in rules.values():
        assert [type(update) for update in updates] == [RulePermissionUpdate]


def test_a_rule_the_cli_keeps_for_the_session_only_is_not_offered_for_good() -> None:
    reading = {
        "type": "addRules",
        "rules": [{"toolName": "Read", "ruleContent": "//outside/**"}],
        "behavior": "allow",
        "destination": "session",
    }
    suggested = _suggested(_bash("cat /outside/a.txt"), reading)
    assert _labels(proposed_rules(suggested, tool_name="Bash", cwd=CWD)) == [
        "Allow the command `cat /outside/a.txt` and reading `/outside/**` for this session"
    ]


def test_accepting_edits_is_offered_for_edits_in_the_default_mode_only() -> None:
    suggested = _suggested(ACCEPT_EDITS)
    rules = proposed_rules(suggested, tool_name="Edit", cwd=CWD, may_accept_edits=True)
    assert _labels(rules) == ["Allow all edits for this session"]
    assert proposed_rules(suggested, tool_name="Edit", cwd=CWD) == {}


def test_other_rules() -> None:
    fetch = {
        "type": "addRules",
        "rules": [{"toolName": "WebFetch", "ruleContent": "domain:example.com"}],
        "behavior": "allow",
        "destination": "localSettings",
    }
    [label, _] = _labels(proposed_rules(_suggested(fetch), tool_name="WebFetch"))
    assert label == "Allow fetching from example.com for this session"
    tool = {
        "type": "addRules",
        "rules": [{"toolName": "mcp__agentpool-cc-tools__delete_files"}],
        "behavior": "allow",
        "destination": "userSettings",
    }
    [_, label] = _labels(proposed_rules(_suggested(tool), tool_name="delete_files"))
    assert label == "Always allow every `delete_files` call in every project"


def test_for_good_only_where_the_cli_reads_the_rule_back() -> None:
    suggested = _suggested(_bash("npm test"))
    rules = proposed_rules(suggested, tool_name="Bash", setting_sources=["user", "project"])
    assert [rule.lifetime for rule in rules] == ["session"]


@pytest.mark.parametrize(
    "suggestion",
    [
        {**_bash("rm *"), "behavior": "deny"},  # Not an allow
        {"type": "setMode", "mode": "bypassPermissions", "destination": "session"},
        {"type": "removeDirectories", "directories": ["/x"], "destination": "session"},
        _bash("x" * 200),  # Too long to show whole
        _bash("echo a\nrm -rf /"),  # Not one line
    ],
)
def test_nothing_is_offered_that_does_more_than_it_says(suggestion: dict[str, Any]) -> None:
    rules = proposed_rules(_suggested(suggestion), tool_name="Edit", may_accept_edits=True)
    assert rules == {}


async def _permission(
    agent: ClaudeCodeAgent[Any, Any],
    tool_name: str,
    suggestions: list[PermissionUpdate],
    pick: int | None,
    **context: Any,
) -> tuple[Any, MockInputProvider]:
    """Ask for ``tool_name`` and approve with the ``pick``-th rule offered."""
    provider = MockInputProvider()
    asked: list[tuple[PermissionRule, ...]] = []

    async def confirm(ctx: Any, description: str = "") -> Approve:
        asked.append(ctx.rules)
        return Approve() if pick is None else Approve(rule=ctx.rules[pick])

    provider.get_tool_confirmation = confirm  # type: ignore[method-assign]
    perm = ToolPermissionContext(tool_use_id="t1", suggestions=suggestions, **context)
    async with agent._tool_bridge.set_run_context(agent.get_context(input_provider=provider)):
        result = await agent._on_permission(tool_name, {}, perm)
    return result, asked


async def test_the_picked_rule_reaches_the_cli() -> None:
    agent = ClaudeCodeAgent(name="cc")
    suggested = _suggested(_bash("npm test"))
    in_session, _ = await _permission(agent, "Bash", suggested, 0)
    assert isinstance(in_session, PermissionResultAllow)
    [update] = in_session.updated_permissions or []
    assert update.destination == "session"
    for_good, _ = await _permission(agent, "Bash", suggested, 1)
    assert [u.destination for u in for_good.updated_permissions] == ["localSettings"]
    once, _ = await _permission(agent, "Bash", suggested, None)
    assert once == PermissionResultAllow()


async def test_accepting_all_edits_is_followed() -> None:
    agent = ClaudeCodeAgent(name="cc")
    changes: list[ConfigOptionChanged] = []

    async def on_change(change: Any) -> None:
        changes.append(change)

    agent.state_updated.connect(on_change)
    result, _ = await _permission(agent, "Edit", _suggested(ACCEPT_EDITS), 0)
    assert result.updated_permissions == [ModePermissionUpdate(**ACCEPT_EDITS)]
    assert agent._permission_mode == "acceptEdits"
    assert changes == [ConfigOptionChanged(config_id="mode", value_id="acceptEdits")]


async def test_no_rules_where_an_allow_covers_this_call_only() -> None:
    agent = ClaudeCodeAgent(name="cc")
    _, asked = await _permission(
        agent, "Bash", _suggested(_bash("npm test")), None, auto_mode_unchecked=True
    )
    assert asked == [()]
    _, asked = await _permission(agent, "Bash", [], None)
    assert asked == [()]


def test_directories_beyond_the_working_directory_are_named() -> None:
    directories = DirectoryPermissionUpdate(
        type="addDirectories", directories=[CWD, "/data"], destination="session"
    )
    rules = proposed_rules([directories], tool_name="Read", cwd=CWD)
    assert _labels(rules) == ["Allow access to `/data` for this session"]


@pytest.mark.parametrize("content", [":*", " *", "*", ""])
def test_a_rule_for_every_command_says_so(content: str) -> None:
    [label, _] = _labels(proposed_rules(_suggested(_bash(content)), tool_name="Bash"))
    assert label == "Allow every `Bash` call for this session"


async def test_an_unchecked_call_in_auto_mode_is_allowed_once_only() -> None:
    agent = ClaudeCodeAgent(name="cc")
    provider = MockInputProvider(tool_confirmation=Approve(scope="session"))
    perm = ToolPermissionContext(
        tool_use_id="t1", suggestions=_suggested(_bash("npm test")), auto_mode_unchecked=True
    )
    async with agent._tool_bridge.set_run_context(agent.get_context(input_provider=provider)):
        assert await agent._on_permission("Bash", {}, perm) == PermissionResultAllow()
    [call] = provider.calls
    assert call.args[0].once_only
    assert call.args[0].rules == ()
