"""Rules an agent's backend proposes, as choices of each server's clients."""

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

from ag_ui.core import ResumeEntry
from mcp import types

from agentpool.tools.decisions import Approve, PermissionRule
from agentpool_server.agui_server.interrupts import InterruptInputProvider
from agentpool_server.mcp_server.asking import ServedRun, ServedRunInputProvider
from agentpool_server.opencode_v2_server.interactions import (
    PermissionRegistry,
    SessionInputProvider,
)


IN_SESSION = PermissionRule(subject="commands starting with `ls`", lifetime="session")
FOR_GOOD = PermissionRule(
    subject="commands starting with `ls`", lifetime="always", where="in this project"
)


def _context(*rules: PermissionRule) -> Any:
    return Mock(
        tool_name="bash",
        tool_input={"command": "ls -l"},
        tool_call_id="c1",
        rules=rules,
        once_only=False,
    )


async def test_mcp_clients_pick_from_a_form() -> None:
    answer = types.ElicitResult(action="accept", content={"decision": "rule_1"})
    request = Mock(session=Mock(elicit_form=AsyncMock(return_value=answer)), request_id=1)
    provider = ServedRunInputProvider(ServedRun(run_id="r", deferred=False, context=request))
    assert await provider.get_tool_confirmation(_context(IN_SESSION, FOR_GOOD)) == Approve(
        rule=FOR_GOOD
    )
    schema = request.session.elicit_form.await_args.args[1]["properties"]["decision"]
    assert dict(zip(schema["enum"], schema["enumNames"], strict=True)) == {
        "allow": "Allow",
        "rule_0": "Allow commands starting with `ls` for this session",
        "rule_1": "Always allow commands starting with `ls` in this project",
        "deny": "Don't run it",
        "deny_session": "Don't run it for this session",
        "stop": "Don't run it, and stop",
    }


async def test_agui_clients_name_a_rule_in_the_approval() -> None:
    provider = InterruptInputProvider(timeout=10)
    asking = asyncio.create_task(provider.get_tool_confirmation(_context(FOR_GOOD)))
    async with asyncio.timeout(5):
        while not provider.pending:
            await asyncio.sleep(0.01)
    [(interrupt_id, question)] = provider.pending.items()
    rule = question.interrupt.response_schema["properties"]["rule"]
    assert rule["oneOf"] == [
        {"const": "rule_0", "title": "Always allow commands starting with `ls` in this project"}
    ]
    payload = {"approved": True, "rule": "rule_0"}
    entry = ResumeEntry(interrupt_id=interrupt_id, status="resolved", payload=payload)
    provider.check([entry])
    provider.resolve([entry])
    assert await asking == Approve(rule=FOR_GOOD)


async def test_agui_approvals_without_rules_keep_their_shape() -> None:
    provider = InterruptInputProvider(timeout=10)
    asking = asyncio.create_task(provider.get_tool_confirmation(_context()))
    async with asyncio.timeout(5):
        while not provider.pending:
            await asyncio.sleep(0.01)
    [(interrupt_id, question)] = provider.pending.items()
    assert "rule" not in question.interrupt.response_schema["properties"]
    entry = ResumeEntry(interrupt_id=interrupt_id, status="resolved", payload=True)
    provider.resolve([entry])
    assert await asking == Approve()


def _opencode(tmp_path: Path) -> tuple[SessionInputProvider, PermissionRegistry]:
    registry = PermissionRegistry(publish=lambda *a, **k: None, saved_file=tmp_path / "p.json")
    forms = Mock()
    provider = SessionInputProvider("ses_1", "p", str(tmp_path), registry, forms)
    return provider, registry


async def _always(
    provider: SessionInputProvider, registry: PermissionRegistry, context: Any
) -> Any:
    asking = asyncio.create_task(provider.get_tool_confirmation(context))
    async with asyncio.timeout(5):
        while not registry.pending:
            if asking.done():
                asking.result()  # Its error
            await asyncio.sleep(0.01)
    [(request_id, pending)] = registry.pending.items()
    await registry.reply("ses_1", request_id, "always", str(Path()))
    return await asking, pending.request.save


async def test_opencodes_allow_always_applies_the_rule_for_good(tmp_path: Path) -> None:
    provider, registry = _opencode(tmp_path)
    decision, save = await _always(provider, registry, _context(IN_SESSION, FOR_GOOD))
    assert decision == Approve(rule=FOR_GOOD)
    assert save == ["commands starting with `ls` in this project"]
    assert registry.saved == []  # The agent's backend keeps it, not OpenCode's list


async def test_opencodes_allow_always_without_a_rule_saves_the_whole_tool(tmp_path: Path) -> None:
    provider, registry = _opencode(tmp_path)
    decision, save = await _always(provider, registry, _context(IN_SESSION))
    assert (decision, save) == (Approve(), ["*"])
    assert [rule.resource for rule in registry.saved] == ["*"]
    # Later calls are allowed by that rule without asking, and apply no rule of the agent
    assert await provider.get_tool_confirmation(_context(FOR_GOOD)) == Approve()
