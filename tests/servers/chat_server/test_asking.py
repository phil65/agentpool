"""Approvals and questions answered with chat messages."""

from typing import Any

from mcp import types
from pydantic import BaseModel

from agentpool import Agent, AgentContext
from agentpool.tools.decisions import Approve, Deny, PermissionRule
from agentpool_server.chat_server.asking import (
    ChatInputProvider,
    confirmation_question,
    parse_decision,
)


def _context(**kwargs: Any) -> AgentContext:
    agent = Agent("a", model="test")
    return AgentContext(node=agent, tool_name="bash", tool_input={"cmd": "ls"}, **kwargs)


def test_answers_to_a_tool_approval():
    context = _context()
    assert parse_decision("yes", context) == Approve()
    assert parse_decision("OK!", context) == Approve()
    assert parse_decision("always", context) == Approve(scope="session")
    assert parse_decision("stop", context) == Deny(stop=True)
    assert parse_decision("no, use rm -i", context) == Deny(message="use rm -i")
    assert parse_decision("no", context) == Deny()
    assert parse_decision("what does it do?", context) == Deny(message="what does it do?")
    assert parse_decision(None, context) == Deny(message="No answer in time")
    assert parse_decision("Yes,\n\nBest regards\nJohn", context) == Approve()


def test_rules_and_once_only():
    rule = PermissionRule(subject="commands starting with `ls`", lifetime="session")
    context = _context(rules=(rule,))
    assert "**rule 1**" in confirmation_question(context)
    assert parse_decision("rule 1", context) == Approve(rule=rule)
    assert parse_decision("rule 1\n\nJohn", context) == Approve(rule=rule)
    assert parse_decision("rule 2", context) == Deny(message="rule 2")
    once = _context(once_only=True)
    assert "**always**" not in confirmation_question(once)
    assert parse_decision("always", once) == Deny(message="always")


def _asker(answers: list[str | None]) -> tuple[ChatInputProvider, list[str]]:
    questions: list[str] = []

    async def ask(question: str) -> str | None:
        questions.append(question)
        return answers.pop(0)

    return ChatInputProvider(ask), questions


async def test_a_form_is_asked_field_by_field():
    schema = {
        "type": "object",
        "properties": {
            "color": {"type": "string", "enum": ["red", "green"], "title": "Color"},
            "count": {"type": "integer"},
            "note": {"type": "string"},
        },
        "required": ["color", "count"],
    }
    provider, questions = _asker(["2", "many", "3", "skip"])
    params = types.ElicitRequestFormParams(message="Pick", requested_schema=schema)
    result = await provider.get_elicitation(params)
    assert result == types.ElicitResult(action="accept", content={"color": "green", "count": 3})
    assert "1. red" in questions[0]
    assert questions[2].startswith("That doesn't fit")


async def test_a_form_can_be_cancelled_or_left_unanswered():
    schema = {"type": "object", "properties": {"x": {"type": "string"}}}
    params = types.ElicitRequestFormParams(message="?", requested_schema=schema)
    provider, _ = _asker(["cancel"])
    assert (await provider.get_elicitation(params)) == types.ElicitResult(action="cancel")
    provider, _ = _asker([None])
    assert (await provider.get_elicitation(params)) == types.ElicitResult(action="decline")


async def test_url_elicitation_and_structured_input():
    params = types.ElicitRequestURLParams(
        message="Sign in", url="https://example.org", elicitation_id="e1"
    )
    provider, questions = _asker(["done"])
    assert (await provider.get_elicitation(params)) == types.ElicitResult(action="accept")
    assert "https://example.org" in questions[0]

    class Answer(BaseModel):
        ok: bool

    provider, _ = _asker(["yes"])
    context = _context()
    assert await provider.get_structured_input(context, "Ok?", Answer) == Answer(ok=True)
