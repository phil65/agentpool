"""File changes of Codex as diffs.

Codex reports a change as a patch (``fileChange`` items): the content of an added or deleted
file, a unified diff for an edited one. Once applied, the file on disk plus the reversed
diff give the content before and after, which reverting a turn needs.
"""

import asyncio
from pathlib import Path
import re
from typing import TYPE_CHECKING, assert_never

from codexed.models.v2_protocol import (
    AddPatchChangeKind,
    DeletePatchChangeKind,
    UpdatePatchChangeKind,
)

from agentpool.agents.events import DiffContentItem, PatchContentItem


if TYPE_CHECKING:
    from collections.abc import Sequence

    from codexed.models.v2_protocol import FileUpdateChange

_HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def proposed_changes(
    changes: Sequence[FileUpdateChange],
) -> list[DiffContentItem | PatchContentItem]:
    """What Codex is about to change, for display (while it may still ask for approval)."""
    items: list[DiffContentItem | PatchContentItem] = []
    for change in changes:
        match change.kind:
            case AddPatchChangeKind():
                items.append(DiffContentItem(path=change.path, new_text=change.diff))
            case DeletePatchChangeKind():
                items.append(DiffContentItem(path=change.path, old_text=change.diff, new_text=""))
            case UpdatePatchChangeKind(move_path=moved):
                items.append(PatchContentItem(path=moved or change.path, patch=change.diff))
            case _ as unreachable:
                assert_never(unreachable)
    return items


async def applied_changes(
    changes: Sequence[FileUpdateChange], cwd: str | None
) -> list[DiffContentItem | PatchContentItem]:
    """What Codex changed: the files before and after.

    An edited file that no longer matches its diff (changed again meanwhile) is reported as
    its patch only.
    """
    items: list[DiffContentItem | PatchContentItem] = []
    for change in changes:
        if not isinstance(change.kind, UpdatePatchChangeKind):
            items.extend(proposed_changes([change]))
            continue
        moved = change.kind.move_path
        target = moved or change.path
        new = await asyncio.to_thread(_read, Path(cwd or ".") / target)
        if new is not None and moved is not None and not _HUNK.search(change.diff):
            old: str | None = new  # Only moved
        else:
            old = reverse_patch(new, change.diff) if new is not None else None
        if new is None or old is None:
            items.extend(proposed_changes([change]))
        elif moved is None:
            items.append(DiffContentItem(path=target, old_text=old, new_text=new))
        else:  # Reverting both brings the file back to where it was
            items.append(DiffContentItem(path=change.path, old_text=old, new_text=""))
            items.append(DiffContentItem(path=target, new_text=new))
    return items


def _read(path: Path) -> str | None:
    try:
        return path.read_bytes().decode()
    except OSError, UnicodeDecodeError:
        return None


def reverse_patch(new_text: str, diff: str) -> str | None:  # noqa: PLR0911
    """The text ``diff`` (unified, without file headers) turned into ``new_text``.

    None if ``new_text`` isn't what the diff produces, or the diff has no hunks.
    """
    if not _HUNK.search(diff):
        return None
    new_lines = _lines(new_text)
    diff_lines = _lines(diff)
    old_lines: list[str] = []
    position = index = 0  # In new_lines, in diff_lines
    while index < len(diff_lines):
        if (header := _HUNK.match(diff_lines[index])) is None:
            index += 1  # Between hunks (Codex adds where a file moved to)
            continue
        index += 1
        old_left = int(header[1]) if header[1] is not None else 1
        new_left = int(header[3]) if header[3] is not None else 1
        start = int(header[2]) - (1 if new_left else 0)  # Of no lines: the line before
        if not position <= start <= len(new_lines):
            return None
        old_lines += new_lines[position:start]
        position = start
        while old_left > 0 or new_left > 0:
            if index >= len(diff_lines):
                return None
            line = diff_lines[index]
            index += 1
            text = line[1:] if line.strip("\r\n") else line  # Blank context, its space cut off
            if index < len(diff_lines) and diff_lines[index].startswith("\\"):
                text = text.removesuffix("\n")  # "\ No newline at end of file"
                index += 1
            match line[0]:
                case "-":
                    old_lines.append(text)
                    old_left -= 1
                    continue
                case "+":
                    new_left -= 1
                case " " | "\n" | "\r":
                    old_lines.append(text)
                    old_left -= 1
                    new_left -= 1
                case _:
                    return None
            if position >= len(new_lines) or new_lines[position] != text:
                return None
            position += 1
        if old_left or new_left:  # More lines of one kind than the header says
            return None
    return "".join([*old_lines, *new_lines[position:]])


def _lines(text: str) -> list[str]:
    r"""Lines with their ends, split at ``\n`` only (like a diff)."""
    return re.findall(r"[^\n]*\n|[^\n]+", text)
