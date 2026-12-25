"""OpenCode's tool metadata, translated into diffs and the plan."""

from typing import Any

import pytest

from agentpool.agents.events import (
    AnswersContentItem,
    DiffContentItem,
    PatchContentItem,
    PlanUpdateEvent,
    ProgramCallsContentItem,
    StatsContentItem,
    TextContentItem,
    ToolCallProgressEvent,
)
from agentpool.agents.opencode_v2_agent.events import tool_metadata_events
from agentpool.utils.todos import PlanEntry


def _diffs(events: list[Any]) -> list[DiffContentItem]:
    [event] = events
    assert isinstance(event, ToolCallProgressEvent)
    return [item for item in event.items if isinstance(item, DiffContentItem)]


def _filediff(path: str, before: str, after: str, **extra: Any) -> dict[str, Any]:
    return {"file": path, "before": before, "after": after, "additions": 1, "deletions": 1, **extra}


def test_edit_becomes_a_diff() -> None:
    metadata = {"diff": "", "filediff": _filediff("/a.py", "x\n", "y\n"), "diagnostics": {}}
    assert _diffs(tool_metadata_events("t", "edit", {}, metadata)) == [
        DiffContentItem(path="/a.py", old_text="x\n", new_text="y\n")
    ]


def test_multiedit_is_one_diff_per_file_from_first_to_last() -> None:
    results = [
        {"filediff": _filediff("/a.py", "1", "2")},
        {"filediff": _filediff("/a.py", "2", "3")},
    ]
    assert _diffs(tool_metadata_events("t", "multiedit", {}, {"results": results})) == [
        DiffContentItem(path="/a.py", old_text="1", new_text="3")
    ]


def test_apply_patch_files_become_diffs() -> None:
    def file(path: str, kind: str, before: str, after: str, **extra: Any) -> dict[str, Any]:
        info = {"filePath": path, "relativePath": path, "type": kind, "diff": ""}
        return {**info, "before": before, "after": after, "additions": 0, "deletions": 0, **extra}

    files = [
        file("/new.py", "add", "", "new"),
        file("/old.py", "move", "same", "same", movePath="/moved.py"),
    ]
    metadata = {"diff": "", "files": files, "diagnostics": {}}
    assert _diffs(tool_metadata_events("t", "apply_patch", {}, metadata)) == [
        DiffContentItem(path="/new.py", old_text=None, new_text="new"),
        DiffContentItem(path="/moved.py", old_text="same", new_text="same"),
    ]


def test_write_of_a_new_file_becomes_a_diff() -> None:
    metadata = {"filepath": "/b.txt", "exists": False, "diagnostics": {}}
    assert _diffs(tool_metadata_events("t", "write", {"content": "hi"}, metadata)) == [
        DiffContentItem(path="/b.txt", old_text=None, new_text="hi")
    ]
    # Overwritten: what the file held is unknown, so no diff is made up
    overwritten = {"filepath": "/b.txt", "exists": True, "diagnostics": {}}
    assert tool_metadata_events("t", "write", {"content": "hi"}, overwritten) == []


def test_todos_become_the_plan_with_their_priority_and_status() -> None:
    todos = [
        {"content": "a", "status": "cancelled", "priority": "high"},
        {"content": "b", "status": "weird", "priority": "weird"},
    ]
    [event] = tool_metadata_events("t", "todowrite", {}, {"todos": todos})
    assert event == PlanUpdateEvent(
        entries=[
            PlanEntry(content="a", status="cancelled", priority="high"),
            PlanEntry(content="b", status="pending", priority="medium"),
        ],
        tool_call_id="t",
    )


def test_other_metadata_shows_nothing_more() -> None:
    assert tool_metadata_events("t", "bash", {}, {"output": "ok", "exit": 0}) == []
    assert tool_metadata_events("t", "read", {}, None) == []


def _stats(events: list[Any]) -> StatsContentItem:
    [event] = events
    assert isinstance(event, ToolCallProgressEvent)
    assert not event.replace_content  # The output stays
    [item] = event.items
    assert isinstance(item, StatsContentItem)
    return item


def test_grep_and_glob_counts_become_result_stats() -> None:
    grep = {"matches": 5, "truncated": False}
    glob = {"count": 100, "truncated": True}
    assert _stats(tool_metadata_events("t", "grep", {}, grep)) == StatsContentItem(matches=5)
    assert _stats(tool_metadata_events("t", "glob", {}, glob)) == StatsContentItem(
        files=100, truncated=True
    )


def test_question_answers_are_kept() -> None:
    metadata = {"answers": [["Postgres"], ["Auth", "Billing"], []]}
    [event] = tool_metadata_events("t", "question", {}, metadata)
    assert isinstance(event, ToolCallProgressEvent)
    assert event.items == [AnswersContentItem(answers=[["Postgres"], ["Auth", "Billing"], []])]


PATCH = "Index: a.py\n===\n--- a.py\n+++ a.py\n@@ -1,1 +1,1 @@\n-x\n+y\n"


def test_changed_files_of_2_5_become_patches() -> None:
    """Edit and patch send ``FileDiff`` records: hunks, not the files' contents."""
    files = [
        {"file": "a.py", "status": "modified", "patch": PATCH, "additions": 1, "deletions": 1},
        {"file": "/abs/b.py", "status": "deleted", "patch": ""},
    ]
    [event] = tool_metadata_events("t", "edit", {}, {"files": files}, directory="/work")
    assert isinstance(event, ToolCallProgressEvent)
    assert event.items == [
        PatchContentItem(path="/work/a.py", patch=PATCH),
        PatchContentItem(path="/abs/b.py", patch="", status="deleted"),
    ]


@pytest.mark.parametrize(
    ("directory", "path", "full"),
    [
        ("/work", "src/a.py", "/work/src/a.py"),
        ("/work", "/abs/a.py", "/abs/a.py"),
        ("C:\\repo", "src/a.py", "C:\\repo\\src\\a.py"),
        ("C:\\repo", "C:\\repo\\a.py", "C:\\repo\\a.py"),
    ],
)
def test_paths_are_resolved_in_the_servers_style(directory: str, path: str, full: str) -> None:
    """Whatever this machine runs: the server may be a remote one."""
    files = [{"file": path, "status": "modified", "patch": PATCH}]
    [event] = tool_metadata_events("t", "edit", {}, {"files": files}, directory=directory)
    assert isinstance(event, ToolCallProgressEvent)
    assert event.items == [PatchContentItem(path=full, patch=PATCH)]


def test_execute_shows_its_programs_calls_files_and_output() -> None:
    calls = [
        {"tool": "shell", "status": "completed", "input": {"command": "ls\n-la"}},
        {"tool": "grep", "status": "completed", "input": {"pattern": "foo"}},
        {"tool": "edit", "status": "error", "input": {"path": "a.py"}},
        {"tool": "agentpool-tools.whoami", "status": "interrupted"},
    ]
    files = [{"file": "/a.py", "status": "modified", "patch": PATCH}]
    metadata = {"toolCalls": calls, "files": files}
    [event] = tool_metadata_events("t", "execute", {"code": "..."}, metadata, output="done")
    assert isinstance(event, ToolCallProgressEvent)
    assert event.title == "4 tool calls: shell, grep, edit, agentpool-tools.whoami"
    [program, listed, patch, output] = event.items
    assert program == ProgramCallsContentItem(calls=calls)
    assert listed == TextContentItem(
        text="- `ls -la`\n- grep: foo\n- edit: a.py (failed)\n"
        "- agentpool-tools.whoami (interrupted)"
    )
    assert patch == PatchContentItem(path="/a.py", patch=PATCH)
    assert output == TextContentItem(text="\n\ndone")


def test_execute_of_one_call_has_its_title() -> None:
    call = {"tool": "read", "status": "running", "input": {"path": "a.py"}}
    [event] = tool_metadata_events("t", "execute", {}, {"toolCalls": [call]})
    assert isinstance(event, ToolCallProgressEvent)
    assert event.title == "read: a.py"
    # No calls: the output alone, as any tool's result
    [event] = tool_metadata_events("t", "execute", {}, {"toolCalls": []}, output="42")
    assert isinstance(event, ToolCallProgressEvent)
    assert (event.title, event.items) == ("Run script", [TextContentItem(text="42")])
