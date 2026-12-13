"""Per-file diffs in OpenCode's ``FileDiff`` shape (session diffs, tool metadata)."""

from typing import TYPE_CHECKING

from opencode_v2_sdk.models import FileDiffInfo


if TYPE_CHECKING:
    from agentpool.agents.events.events import FileChangeStatus


def file_diff(path: str, before: str | None, after: str | None) -> FileDiffInfo:
    """Diff of one file from ``before`` to ``after`` (None: the file doesn't exist)."""
    from agentpool.utils.diffs import compute_unified_diff

    header = f"diff --git a/{path} b/{path}\n"
    if before is None:
        header += "new file mode 100644\n"
    elif after is None:
        header += "deleted file mode 100644\n"
    body = compute_unified_diff(before or "", after or "", fromfile=f"a/{path}", tofile=f"b/{path}")
    status = "added" if before is None else "deleted" if after is None else "modified"
    return patch_diff(path, header + body, status)


def patch_diff(path: str, patch: str, status: FileChangeStatus) -> FileDiffInfo:
    """The ``FileDiff`` of a file whose ``patch`` is known."""
    lines = patch.splitlines()
    additions = sum(1 for line in lines if line.startswith("+") and not line.startswith("+++"))
    deletions = sum(1 for line in lines if line.startswith("-") and not line.startswith("---"))
    return FileDiffInfo(
        file=path, patch=patch, additions=additions, deletions=deletions, status=status
    )
