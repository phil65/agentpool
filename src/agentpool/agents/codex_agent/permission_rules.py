"""Rules Codex proposes with an approval request, as choices for the user.

Codex writes a command rule it is answered with into its own rules file, for every project.
It has none for the session, so the session keeps those itself
(``SessionOverrides.command_prefixes``) and answers for them.
"""

import re
import shlex
from typing import TYPE_CHECKING

from codexed.models import (
    AcceptWithExecpolicyAmendment,
    ApplyNetworkPolicyAmendment,
    CommandExecutionRequestApprovalParams,
)

from agentpool.tools.decisions import PermissionRule


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from codexed.models import CommandApprovalDecision


_SHELLS = frozenset({"bash", "sh", "zsh"})
_PLAIN = re.compile(r"[\w \t./:,@%+='\"-]*")
"""A command line without anything a shell acts on: operators, expansions, globs, comments."""
_MAX_PREFIX = 120
"""Longest command prefix shown in a rule."""


def proposed_rules(
    data: CommandExecutionRequestApprovalParams,
) -> dict[PermissionRule, CommandApprovalDecision]:
    """The rules to offer for a command approval, each with the answer that applies it."""
    rules: dict[PermissionRule, CommandApprovalDecision] = {}
    offered = data.available_decisions or []
    if (network := data.network_approval_context) is not None:
        subject = f"network access to `{network.host}`"
        if "acceptForSession" in offered:
            rules[PermissionRule(subject=subject, lifetime="session")] = "acceptForSession"
        for decision in offered:
            match decision:
                case ApplyNetworkPolicyAmendment(amendment=amendment) if (
                    amendment.action == "allow" and amendment.host == network.host
                ):
                    rule = PermissionRule(
                        subject=subject, lifetime="always", where="in every project"
                    )
                    rules[rule] = decision
                case _:
                    pass
        return rules
    if (prefix := command_prefix(data)) is None:
        return rules
    shown = shlex.join(prefix)
    if len(shown) <= _MAX_PREFIX and shown.isprintable():
        subject = f"commands starting with `{shown}`"
    elif _plain_words(data.command) == prefix:
        subject = "this command, also with more arguments,"
    else:  # Can't be shown whole
        return rules
    rules[PermissionRule(subject=subject, lifetime="session")] = "accept"
    for decision in offered:
        if isinstance(decision, AcceptWithExecpolicyAmendment) and decision.amendment == prefix:
            rule = PermissionRule(subject=subject, lifetime="always", where="in every project")
            rules[rule] = decision
    return rules


def command_prefix(data: CommandExecutionRequestApprovalParams) -> list[str] | None:
    """The command prefix Codex proposes to allow (None: it doesn't propose one).

    It proposes none if a rule of the user's wants this command asked about. A request
    for more permissions is about those, not about the command.
    """
    if data.network_approval_context is not None or data.additional_permissions is not None:
        return None
    return data.proposed_execpolicy_amendment or None


def is_allowed(
    data: CommandExecutionRequestApprovalParams, prefixes: Iterable[Sequence[str]]
) -> bool:
    """Whether one of the session's command prefixes allows a command.

    Only a single plain command counts: anything a shell would act on (operators,
    expansions, redirections) is for the user to judge.
    """
    if command_prefix(data) is None or (words := _plain_words(data.command)) is None:
        return False
    return any(prefix and words[: len(prefix)] == list(prefix) for prefix in prefixes)


def _plain_words(command: str | None) -> list[str] | None:
    """The words of a single plain command, out of the shell Codex runs it with.

    Without a shell, the command line itself has to be plain: Codex then runs the words
    as they are, but nothing a shell would act on is taken for a word.
    """
    if command is None:
        return None
    try:
        match shlex.split(command):
            case [shell, "-c" | "-lc", script] if shell.rpartition("/")[2] in _SHELLS:
                line = script
            case _:
                line = command
        if not _PLAIN.fullmatch(line):
            return None
        words = shlex.split(line)
    except ValueError:  # Unbalanced quotes
        return None
    # FOO=1 cmd runs cmd: its first word isn't the command
    return words if words and "=" not in words[0] else None
