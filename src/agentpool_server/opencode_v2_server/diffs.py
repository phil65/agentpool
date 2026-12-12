"""Per-file diffs in OpenCode's ``FileDiff`` shape (session diffs, tool metadata)."""

from opencode_v2_sdk.models import FileDiffInfo


def file_diff(path: str, before: str | None, after: str | None) -> FileDiffInfo:
    """Diff of one file from ``before`` to ``after`` (None: the file doesn't exist)."""
    from agentpool.utils.diffs import compute_unified_diff

    header = f"diff --git a/{path} b/{path}\n"
    if before is None:
        header += "new file mode 100644\n"
    elif after is None:
        header += "deleted file mode 100644\n"
    body = compute_unified_diff(before or "", after or "", fromfile=f"a/{path}", tofile=f"b/{path}")
    lines = body.splitlines()
    additions = sum(1 for line in lines if line.startswith("+") and not line.startswith("+++"))
    deletions = sum(1 for line in lines if line.startswith("-") and not line.startswith("---"))
    status = "added" if before is None else "deleted" if after is None else "modified"
    return FileDiffInfo(
        file=path, patch=header + body, additions=additions, deletions=deletions, status=status
    )
