"""Codex's file changes as the files before and after."""

import difflib
from typing import TYPE_CHECKING

from codexed.models.v2_protocol import FileUpdateChange
import pytest

from agentpool.agents.codex_agent.patches import applied_changes, proposed_changes, reverse_patch
from agentpool.agents.events import DiffContentItem, PatchContentItem


if TYPE_CHECKING:
    from pathlib import Path

NUMBERS = "".join(f"line {i}\n" for i in range(1, 31))


def _diff(old: str, new: str) -> str:
    """Hunks only, with git's marker for a missing newline at the end."""
    lines = difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True))
    marked = [
        line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n" for line in lines
    ]
    return "".join(marked[2:])


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("a\nb\nc\n", "a\nB\nc\n"),
        (NUMBERS, NUMBERS.replace("line 3\n", "").replace("line 25\n", "x\ny\n")),
        ("a\n", "a\nb"),  # Loses the newline at the end
        ("a\nb", "a\nb\n"),  # Gets one
        ("", "new\n"),
        ("gone\n", ""),
        ("a\n\nb\n", "a\n\nc\n"),
        ("a\r\nb\r\n", "a\r\nc\r\n"),
        ("--- a\n", "+++ b\n"),
    ],
)
def test_reversing_a_patch(old: str, new: str) -> None:
    assert reverse_patch(new, _diff(old, new)) == old


def test_a_file_the_patch_does_not_lead_to() -> None:
    diff = _diff("a\nb\n", "a\nc\n")
    assert reverse_patch("something else\n", diff) is None
    assert reverse_patch("", diff) is None


@pytest.mark.parametrize(
    "diff",
    ["", "Binary files differ\n", "@@ -1,1 +1,2 @@\n-a\n-b\n+new\n", "@@ -1,2 +1 @@\n-a\n+new\n"],
)
def test_a_patch_that_tells_nothing_or_is_broken(diff: str) -> None:
    """Not the same text before and after: that would be recorded as no change."""
    assert reverse_patch("new\n", diff) is None


async def test_a_file_only_moved(tmp_path: Path) -> None:
    (tmp_path / "b.py").write_bytes(b"same\n")
    change = _change({"type": "update", "move_path": "b.py"}, "a.py", "\n\nMoved to: b.py")
    assert await applied_changes([change], str(tmp_path)) == [
        DiffContentItem(path="a.py", old_text="same\n", new_text=""),
        DiffContentItem(path="b.py", new_text="same\n"),
    ]


def _change(kind: dict[str, str | None], path: str, diff: str) -> FileUpdateChange:
    return FileUpdateChange.model_validate({"kind": kind, "path": path, "diff": diff})


async def test_applied_changes(tmp_path: Path) -> None:
    (tmp_path / "edited.py").write_bytes(b"new\n")
    (tmp_path / "there.py").write_bytes(b"moved, edited\n")
    (tmp_path / "later.py").write_bytes(b"changed again\n")
    changes = [
        _change({"type": "update", "move_path": None}, "edited.py", _diff("old\n", "new\n")),
        _change({"type": "add"}, "added.py", "hello\n"),
        _change({"type": "delete"}, "gone.py", "bye\n"),
        _change(
            {"type": "update", "move_path": "there.py"},
            "here.py",
            f"{_diff('moved\n', 'moved, edited\n')}\n\nMoved to: there.py",
        ),
        _change({"type": "update", "move_path": None}, "later.py", (diff := _diff("a\n", "b\n"))),
    ]
    assert await applied_changes(changes, str(tmp_path)) == [
        DiffContentItem(path="edited.py", old_text="old\n", new_text="new\n"),
        DiffContentItem(path="added.py", new_text="hello\n"),
        DiffContentItem(path="gone.py", old_text="bye\n", new_text=""),
        DiffContentItem(path="here.py", old_text="moved\n", new_text=""),
        DiffContentItem(path="there.py", new_text="moved, edited\n"),
        PatchContentItem(path="later.py", patch=diff),
    ]
    assert proposed_changes(changes[:1]) == [
        PatchContentItem(path="edited.py", patch=_diff("old\n", "new\n"))
    ]
