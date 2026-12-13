"""File changes known only by their patch reach ACP clients as diffs."""

from typing import Literal

from aclientp.schema import v2
import pytest

from agentpool.agents.events import PatchContentItem, ToolCallProgressEvent
from agentpool_server.acp_server.event_converter import ACPEventConverter


HUNK = "@@ -1,1 +1,1 @@\n-x\n+y\n"


async def _diff(item: PatchContentItem) -> v2.Diff:
    event = ToolCallProgressEvent(tool_call_id="t", tool_name="edit", items=[item])
    updates = [u async for u in ACPEventConverter().convert(event)]
    [content] = [
        c
        for u in updates
        if isinstance(u, v2.ToolCallSessionUpdate) and isinstance(u.content, list)
        for c in u.content
    ]
    assert isinstance(content, v2.Diff)
    return content


@pytest.mark.parametrize(
    ("status", "operation", "headers"),
    [
        ("modified", "modify", "--- a/w/a.py\n+++ b/w/a.py\n"),
        ("added", "add", "new file mode 100644\n--- /dev/null\n+++ b/w/a.py\n"),
        ("deleted", "delete", "deleted file mode 100644\n--- a/w/a.py\n+++ /dev/null\n"),
    ],
)
async def test_a_patch_becomes_a_git_patch(
    status: Literal["added", "deleted", "modified"], operation: str, headers: str
) -> None:
    patch = f"Index: a.py\n====\n--- a.py\n+++ a.py\n{HUNK}"
    diff = await _diff(PatchContentItem(path="/w/a.py", patch=patch, status=status))
    [change] = diff.changes
    assert (change.operation, change.path) == (operation, "/w/a.py")
    assert isinstance(diff.patch, v2.DiffPatch)
    assert diff.patch.text == f"diff --git a/w/a.py b/w/a.py\n{headers}{HUNK}"


async def test_a_change_without_a_patch_still_names_the_file() -> None:
    diff = await _diff(PatchContentItem(path="/w/a.py", patch=""))
    assert [c.path for c in diff.changes] == ["/w/a.py"]
    assert not v2.is_set(diff.patch)


async def test_windows_paths_and_a_missing_last_newline_make_a_valid_patch() -> None:
    item = PatchContentItem(path="C:\\w\\a.py", patch=HUNK.rstrip("\n"))
    diff = await _diff(item)
    assert isinstance(diff.patch, v2.DiffPatch)
    header = "diff --git a/C:/w/a.py b/C:/w/a.py\n--- a/C:/w/a.py\n+++ b/C:/w/a.py\n"
    assert diff.patch.text == header + HUNK
