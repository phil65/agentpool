"""Commands of Codex: its reviewer and its skills.

The app-server has no slash commands; its clients map them to requests. A prompt
``/review ...`` starts Codex's reviewer, ``/<skill> ...`` is the prompt with the skill
attached. Both run as turns, like the commands of Claude Code.
"""

from dataclasses import dataclass, replace
import re
from typing import TYPE_CHECKING, Any, assert_never

from codexed.models import (
    BaseBranchReviewTarget,
    CommitReviewTarget,
    CustomReviewTarget,
    SkillUserInput,
    UncommittedChangesReviewTarget,
)
from pydantic_ai import PartDeltaEvent, TextContent, TextPartDelta

from agentpool.agents.context import AgentContext  # noqa: TC001
from agentpool.agents.staged_content import is_injected


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from codexed.models import ReviewTarget
    from codexed.models.v2_protocol import SkillMetadata
    from pydantic_ai import UserContent
    from slashed import Command, CommandContext


_COMMAND = re.compile(r"^/(\S+)(?:\s+(.*))?$", re.DOTALL)


@dataclass(frozen=True)
class ReviewCommand:
    """A command that starts Codex's reviewer."""

    name: str
    description: str
    usage: str


@dataclass(frozen=True)
class SkillCommand:
    """A command that runs a prompt with a skill."""

    name: str
    description: str
    path: str
    usage: str = "[prompt]"

    @classmethod
    def of(cls, skill: SkillMetadata) -> SkillCommand:
        """The command of a skill Codex found."""
        interface = skill.interface
        short = interface.short_description if interface is not None else None
        description = short or skill.short_description or skill.description
        return cls(skill.name, description, skill.path)


type CodexCommand = ReviewCommand | SkillCommand

REVIEW = ReviewCommand(
    "review",
    "Review the uncommitted changes, or what the instructions say",
    "[instructions]",
)
REVIEW_BRANCH = ReviewCommand("review-branch", "Review the changes against a branch", "<branch>")
REVIEW_COMMIT = ReviewCommand("review-commit", "Review the changes of a commit", "<sha>")
REVIEW_COMMANDS = (REVIEW, REVIEW_BRANCH, REVIEW_COMMIT)


@dataclass(frozen=True)
class CommandCall:
    """A prompt that calls a command."""

    command: CodexCommand
    args: str
    index: int
    """Which of the prompts is the call."""

    def review_target(self) -> ReviewTarget | None:
        """What to review (None: the command is a skill's).

        Raises:
            ValueError: The command needs an argument that is missing
        """
        match self.command:
            case SkillCommand():
                return None
            case ReviewCommand(name=REVIEW.name):
                if self.args:
                    return CustomReviewTarget(instructions=self.args)
                return UncommittedChangesReviewTarget()
            case ReviewCommand(name=name, usage=usage) if not self.args:
                msg = f"/{name} needs an argument: /{name} {usage}"
                raise ValueError(msg)
            case ReviewCommand(name=REVIEW_BRANCH.name):
                return BaseBranchReviewTarget(branch=self.args)
            case ReviewCommand():
                return CommitReviewTarget(sha=self.args)
            case _ as unreachable:
                assert_never(unreachable)

    def skill_input(self) -> SkillUserInput | None:
        """The skill to send along with the prompt (None: not a skill's command)."""
        match self.command:
            case SkillCommand(name=name, path=path):
                return SkillUserInput(name=name, path=path)
            case _:
                return None

    def skill_prompts(self, prompts: Sequence[UserContent]) -> list[UserContent]:
        """``prompts`` with the call in Codex's spelling (``$skill args``)."""
        text = f"${self.command.name} {self.args}".strip()
        original = prompts[self.index]
        content = replace(original, content=text) if isinstance(original, TextContent) else text
        return [*prompts[: self.index], content, *prompts[self.index + 1 :]]


def find_command(
    prompts: Sequence[UserContent], commands: Mapping[str, CodexCommand]
) -> CommandCall | None:
    """The command the user's prompt calls: its first text, after injected context."""
    for index, item in enumerate(prompts):
        if is_injected(item) or not isinstance(item, str | TextContent):
            continue
        text = item if isinstance(item, str) else item.content
        if (match := _COMMAND.match(text.strip())) is None:
            return None
        name, args = match.groups()
        command = commands.get(name)
        return CommandCall(command, (args or "").strip(), index) if command is not None else None
    return None


def create_command(command: CodexCommand) -> Command:
    """The command for the agent's command store.

    Servers send it as a prompt (``BaseAgent.is_backend_command``); run from the store, it
    prints the answer of that turn.
    """
    from slashed import Command

    async def execute(
        ctx: CommandContext[AgentContext], args: list[str], kwargs: dict[str, str]
    ) -> None:
        from agentpool.agents.base_agent import BaseAgent

        agent = ctx.context.agent
        assert isinstance(agent, BaseAgent)
        words = [f"/{command.name}", *args, *(f"{k}={v}" for k, v in kwargs.items())]
        stream: Any = agent.run_stream(" ".join(words), session=agent._explicit_session)
        async for event in stream:
            match event:
                case PartDeltaEvent(delta=TextPartDelta(content_delta=delta)):
                    await ctx.print(delta)

    return Command.from_raw(
        execute,
        name=command.name,
        description=command.description,
        category="codex",
        usage=command.usage,
    )
