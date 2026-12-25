"""The commands for ``resources:``, and what the docs say about commands."""

from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

import pytest
from slashed import CommandError

from agentpool import AgentPool, AgentsManifest
from agentpool_commands import get_commands
from agentpool_commands.resources import (
    AddResourceCommand,
    ListResourcesCommand,
    ShowResourceCommand,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from agentpool_commands.base import NodeCommand


class _Context:
    """The part of slashed's ``CommandContext`` the commands use."""

    def __init__(self, pool: AgentPool[Any]) -> None:
        self.context = pool.get_agent("main").get_context()
        self.printed = ""

    async def print(self, text: str) -> None:
        self.printed += text

    async def run(self, command: NodeCommand, *args: str, **kwargs: str) -> str:
        """What the command prints."""
        self.printed = ""
        await command.execute_command(self, *args, **kwargs)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
        return self.printed

    def added(self) -> list[str]:
        """What the next prompt gets from the commands so far."""
        parts = self.context.agent.conversation.get_pending_parts()
        return [str(getattr(part, "content", part)) for part in parts]


@pytest.fixture
async def ctx(tmp_path: Path) -> AsyncIterator[_Context]:
    docs = tmp_path / "docs"
    (docs / "more").mkdir(parents=True)
    (docs / "guide.md").write_text("guide text", encoding="utf-8")
    (docs / "notes.txt").write_text("notes text", encoding="utf-8")
    (docs / "more" / "deep.md").write_text("deep text", encoding="utf-8")
    (tmp_path / "one.yml").write_text("one text", encoding="utf-8")
    (tmp_path / "empty").mkdir()
    config = {
        "agents": {"main": {"type": "native", "model": "test"}},
        "resources": {
            "docs": docs.as_uri(),
            "one": (tmp_path / "one.yml").as_uri(),
            "empty": (tmp_path / "empty").as_uri(),
        },
    }
    async with AgentPool(AgentsManifest.model_validate(config)) as pool:
        yield _Context(pool)


async def test_list_and_show_resources(ctx: _Context) -> None:
    listed = await ctx.run(ListResourcesCommand())
    assert "Failed" not in listed
    assert "docs" in listed
    shown = await ctx.run(ShowResourceCommand(), "docs")
    for name in ("guide.md", "notes.txt", "more"):
        assert name in shown
    assert "deep.md" in await ctx.run(ShowResourceCommand(), "docs/more")
    assert "not found" in await ctx.run(ShowResourceCommand(), "other")


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (("docs/guide.md",), {"guide.md": "guide text"}),
        (("docs/more/deep.md",), {"deep.md": "deep text"}),
        (("docs/*.md",), {"guide.md": "guide text"}),
        (("docs/more/*.md",), {"deep.md": "deep text"}),
        (("docs/more",), {"more": "deep text"}),
        (
            ("docs",),
            {"guide.md": "guide text", "notes.txt": "notes text", "deep.md": "deep text"},
        ),
        (("docs", "*.txt"), {"notes.txt": "notes text"}),
    ],
    ids=["file", "deep-file", "pattern", "deep-pattern", "folder", "resource", "pattern-option"],
)
async def test_added_resources_reach_the_agent(
    ctx: _Context, args: tuple[str, ...], expected: dict[str, str]
) -> None:
    path, *pattern = args
    printed = await ctx.run(
        AddResourceCommand(), path, **({"pattern": pattern[0]} if pattern else {})
    )
    assert "Added" in printed
    added = ctx.added()
    assert len(added) == len(expected)
    for name, text in expected.items():
        [part] = [part for part in added if text in part]
        header = part.splitlines()[0]
        assert "docs/" in header
        assert header.rstrip(":").endswith(name)
        assert "union:" not in part


async def test_a_resource_that_is_a_file(ctx: _Context) -> None:
    assert "Added 1 files" in await ctx.run(AddResourceCommand(), "one")
    [part] = ctx.added()
    assert "one text" in part


async def test_nothing_added_is_no_success(ctx: _Context) -> None:
    printed = await ctx.run(AddResourceCommand(), "empty")
    assert "Added 0 files" in printed
    assert "✅" not in printed


async def test_files_that_are_not_text(ctx: _Context, tmp_path: Path) -> None:
    (tmp_path / "docs" / "a.png").write_bytes(b"\x89PNG\xff\xfe")
    printed = await ctx.run(AddResourceCommand(), "docs")
    assert "Added 3 files" in printed
    assert "docs/a.png" in printed
    assert len(ctx.added()) == 3
    with pytest.raises(CommandError):
        await ctx.run(AddResourceCommand(), "docs/a.png")
    with pytest.raises(CommandError):
        await ctx.run(AddResourceCommand(), "docs/missing.md")
    assert ctx.added() == []


# --- docs ---------------------------------------------------------------------------------

COMMANDS = {command.name for command in get_commands()} | {"exit", "help"}
"""The registered ones, and two that come from slashed."""
NAME = re.compile(r"(?:^|[`\s*])/([a-z]+(?:-[a-z]+)*)\b(?![/.\w])", re.MULTILINE)


def test_the_docs_name_only_commands_that_exist() -> None:
    page = Path(__file__).parents[2] / "docs" / "advanced" / "commands.md"
    named = set(NAME.findall(page.read_text(encoding="utf-8")))
    assert named - {"command"} <= COMMANDS
    assert len(named) > 10


@pytest.mark.parametrize("command", get_commands(), ids=lambda command: command.name)
def test_the_help_names_only_commands_that_exist(command: NodeCommand) -> None:
    assert set(NAME.findall(command.description or "")) <= COMMANDS
