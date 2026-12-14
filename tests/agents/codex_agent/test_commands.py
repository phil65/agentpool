"""Codex's reviewer and skills as slash commands, and its plan mode."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from codexed.models import SkillUserInput, TextUserInput
from codexed.models.v2_protocol import SkillMetadata
from pydantic_ai import TextContent
import pytest

from agentpool.agents.codex_agent import CodexAgent
from agentpool.agents.codex_agent.slash_commands import (
    REVIEW_COMMANDS,
    CodexCommand,
    SkillCommand,
    find_command,
)

from .test_turns import _message, _run, _Thread


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

COMMANDS: dict[str, CodexCommand] = {
    **{command.name: command for command in REVIEW_COMMANDS},
    "docs:write": SkillCommand("docs:write", "Write docs", "/skills/docs/SKILL.md"),
}


@pytest.mark.parametrize(
    ("prompt", "target"),
    [
        ("/review", {"type": "uncommittedChanges"}),
        ("/review the error\nhandling", {"type": "custom", "instructions": "the error\nhandling"}),
        ("/review-branch main", {"type": "baseBranch", "branch": "main"}),
        ("/review-commit abc123", {"type": "commit", "sha": "abc123"}),
    ],
)
def test_review_commands_say_what_to_review(prompt: str, target: dict[str, str]) -> None:
    call = find_command([prompt], COMMANDS)
    assert call is not None
    review = call.review_target()
    assert review is not None
    assert review.model_dump(exclude_none=True) == target


def test_a_review_of_nothing_named_is_an_error() -> None:
    call = find_command(["/review-branch"], COMMANDS)
    assert call is not None
    with pytest.raises(ValueError, match="/review-branch <branch>"):
        call.review_target()


@pytest.mark.parametrize("prompt", ["/unknown x", "review", "see /review", "/reviewer"])
def test_other_prompts_are_no_command(prompt: str) -> None:
    assert find_command([prompt], COMMANDS) is None


class _ReviewedThread(_Thread):
    reviewed: Any = None

    async def review_stream(self, target: Any) -> AsyncIterator[Any]:
        self.reviewed = target
        for event in self.events:
            yield event


class _PromptedThread(_Thread):
    prompt: Any = None

    async def turn_stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        [self.prompt] = args
        async for event in super().turn_stream(*args, **kwargs):
            yield event


def _agent() -> CodexAgent:
    agent = CodexAgent(name="cx", enable_logging=False)
    agent._commands = COMMANDS
    return agent


async def test_a_review_runs_as_a_turn() -> None:
    thread = _ReviewedThread(*_message("No issues."))
    events = await _prompt(_agent(), thread, "/review")
    assert thread.reviewed.type == "uncommittedChanges"
    assert events[-1].message.content == "No issues."


async def test_a_skill_goes_along_with_its_prompt() -> None:
    thread = _PromptedThread(*_message("Done."))
    context = TextContent("rules", metadata={"agentpool_injected": True})
    await _prompt(_agent(), thread, context, "/docs:write the readme", "and the changelog")
    assert thread.prompt == [
        TextUserInput(text="rules"),
        TextUserInput(text="$docs:write the readme"),
        TextUserInput(text="and the changelog"),
        SkillUserInput(name="docs:write", path="/skills/docs/SKILL.md"),
    ]


async def _prompt(agent: CodexAgent, thread: _Thread, *prompts: Any) -> list[Any]:
    agent._client = SimpleNamespace()  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
    agent._open_thread(thread, {})  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
    try:
        return [event async for event in agent.run_stream(*prompts)]
    finally:
        agent._client = None


def _skill(name: str, **kwargs: Any) -> SkillMetadata:
    raw = {"name": name, "description": f"{name}!", "enabled": True, "path": f"/{name}"}
    return SkillMetadata.model_validate({**raw, "scope": "user", **kwargs})


async def test_the_commands_follow_the_skills_codex_finds() -> None:
    agent = CodexAgent(name="cx", enable_logging=False)
    own = next(c.name for c in agent.command_store.list_commands())
    skills = [_skill("pdf"), _skill("off", enabled=False), _skill(own), _skill("review")]

    async def list_skills(**kwargs: Any) -> list[SkillMetadata]:
        return skills

    agent._client = SimpleNamespace(skills=SimpleNamespace(list_skills=list_skills))  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
    await agent._load_commands()
    reviews = {command.name for command in REVIEW_COMMANDS}
    assert agent._commands.keys() == reviews | {"pdf"}
    assert not isinstance(agent._commands["review"], SkillCommand)
    assert agent.is_backend_command("pdf")
    assert not agent.is_backend_command(own)
    assert agent.command_store.get_command("pdf") is not None
    skills[:] = [_skill("xlsx")]
    await agent._load_commands()
    assert agent._commands.keys() == reviews | {"xlsx"}
    assert agent.command_store.get_command("pdf") is None
    agent._client = None


async def test_plan_mode_is_an_option_of_its_own() -> None:
    agent = CodexAgent(name="cx", enable_logging=False)
    thread = _Thread(*_message("a"))
    thread.events = (_started(), *thread.events)
    sent = []
    for mode in ("default", "plan", "default", "default"):
        await agent.set_mode(mode, category_id="collaboration_mode")
        await _run(agent, thread)
        told = thread.options["collaboration_mode"]
        sent.append((told.mode, told.settings.model) if told is not None else None)
    # Told with each planning turn, and once when it is over
    assert sent == [None, ("plan", "gpt-6-luna"), ("default", "gpt-6-luna"), None]
    assert agent._approval_policy == "never"  # What it may run is another question


def _started() -> Any:
    from codexed.models.events import codex_event_adapter

    turn = {"id": "u", "items": [], "status": "inProgress"}
    raw = {"method": "turn/started", "params": {"threadId": "t", "turn": turn}}
    return codex_event_adapter.validate_python(raw)
