"""Rules Claude Code proposes with a permission request, as choices for the user.

The CLI sends what would keep it from asking again (``permission_suggestions``): rules such
as ``Bash(git status *)``, directories to open and a switch of its mode. The user gets them
as one rule for the session, and one for good where the CLI proposes to write its settings.
"""

from pathlib import Path
from typing import TYPE_CHECKING, assert_never

from clawd_code_sdk.models.permissions import (
    DirectoryPermissionUpdate,
    ModePermissionUpdate,
    PermissionUpdate,
    RulePermissionUpdate,
)

from agentpool.agents.claude_code_agent.converters import strip_mcp_prefix
from agentpool.tools.decisions import PermissionRule


if TYPE_CHECKING:
    from collections.abc import Sequence

    from clawd_code_sdk.models import SettingSource
    from clawd_code_sdk.models.permissions import PermissionRuleValue, PermissionUpdateDestination


EDIT_TOOLS = frozenset({
    "Edit",
    "Write",
    "NotebookEdit",
    "edit",
    "write",
    "edit_file",
    "write_file",
})
"""Tools that ``acceptEdits`` allows without asking (Claude Code's and agentpool's own)."""

_SETTINGS: dict[PermissionUpdateDestination, SettingSource] = {
    "userSettings": "user",
    "projectSettings": "project",
    "localSettings": "local",
}
"""The settings files a rule for good can be written to."""

_MAX_SUBJECT = 160
"""Longest description of a rule: a longer one isn't offered, as it couldn't be shown whole."""


def proposed_rules(
    suggestions: Sequence[PermissionUpdate],
    *,
    tool_name: str,
    cwd: str | None = None,
    may_accept_edits: bool = False,
    setting_sources: Sequence[SettingSource] | None = None,
) -> dict[PermissionRule, list[PermissionUpdate]]:
    """The rules to offer for a permission request, each with the updates that apply it.

    Args:
        suggestions: What the CLI suggests
        tool_name: The tool it asks about
        cwd: The CLI's working directory (it has access to that already)
        may_accept_edits: Whether a switch to the ``acceptEdits`` mode may be offered
        setting_sources: The settings files the CLI loads (None: all)
    """
    updates: list[PermissionUpdate] = []
    for update in suggestions:
        match update:
            case ModePermissionUpdate() if tool_name not in EDIT_TOOLS:
                # An alternative to the rules for a command: it would allow every edit too
                continue
            case ModePermissionUpdate(mode="acceptEdits") if may_accept_edits:
                updates.append(update)
            case DirectoryPermissionUpdate(type="addDirectories", directories=directories):
                opened = [d for d in directories if cwd is None or Path(d) != Path(cwd)]
                if opened:
                    updates.append(update.model_copy(update={"directories": opened}))
            case RulePermissionUpdate(type="addRules", behavior="allow", rules=[_, *_]):
                updates.append(update)
            case _:  # Nothing that only allows more calls like this one
                return {}
    if not updates or (subject := _subject(updates)) is None:
        return {}
    in_session: list[PermissionUpdate] = [
        update.model_copy(update={"destination": "session"}) for update in updates
    ]
    rules = {PermissionRule(subject=subject, lifetime="session"): in_session}
    loaded = ("user", "project", "local") if setting_sources is None else setting_sources
    if all(_SETTINGS.get(update.destination) in loaded for update in updates):
        everywhere = any(update.destination == "userSettings" for update in updates)
        where = "in every project" if everywhere else "in this project"
        rules[PermissionRule(subject=subject, lifetime="always", where=where)] = updates
    return rules


def _subject(updates: Sequence[PermissionUpdate]) -> str | None:
    """What the updates allow together (None: it can't be shown whole in a line)."""
    parts: list[str] = []
    for update in updates:
        match update:
            case RulePermissionUpdate(rules=rules):
                parts.extend(_describe(rule) for rule in rules)
            case DirectoryPermissionUpdate(directories=directories):
                parts.extend(f"access to `{directory}`" for directory in directories)
            case ModePermissionUpdate():
                parts.append("all edits")
            case _ as unreachable:
                assert_never(unreachable)
    parts = list(dict.fromkeys(parts))
    subject = " and ".join([", ".join(parts[:-1]), parts[-1]] if len(parts) > 1 else parts)
    return subject if len(subject) <= _MAX_SUBJECT and subject.isprintable() else None


def _describe(rule: PermissionRuleValue) -> str:
    """What one rule of Claude Code allows."""
    if not (content := rule.rule_content) or content.strip() in {"*", ":*"}:
        return f"every `{strip_mcp_prefix(rule.tool_name)}` call"
    match rule.tool_name:
        case "Bash" | "PowerShell":
            for suffix in (":*", " *"):
                prefix = content.removesuffix(suffix)
                if prefix != content and prefix.strip() and "*" not in prefix:
                    return f"commands starting with `{prefix}`"
            return f"commands like `{content}`" if "*" in content else f"the command `{content}`"
        case "Read" if content.startswith("//"):  # An absolute path
            return f"reading `{content[1:]}`"
        case "WebFetch" if content.startswith("domain:"):
            return f"fetching from {content.removeprefix('domain:')}"
        case _:
            return f"`{rule.tool_name}({content})`"
