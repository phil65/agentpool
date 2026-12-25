"""Tool metadata the OpenCode clients render (diffs, exit codes, todos, changed files)."""

import json
from typing import TYPE_CHECKING, Any

from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
import pytest

from agentpool.agents.events import (
    AnswersContentItem,
    DiffContentItem,
    PatchContentItem,
    PlanUpdateEvent,
    ProgramCallsContentItem,
    StatsContentItem,
    TextContentItem,
    ToolCallCompleteEvent,
    ToolCallProgressEvent,
    ToolCallStartEvent,
)
from agentpool.utils.todos import PlanEntry
from agentpool_server.opencode_v2_server.events import new_session_id
from agentpool_server.opencode_v2_server.run_converter import RunEventConverter
from agentpool_server.opencode_v2_server.tool_display import (
    display_input,
    display_name,
    permission_action,
)
from opencode_v2_sdk import models

from .conftest import create_session, wait_for


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from httpx2 import AsyncClient


def _converter() -> tuple[RunEventConverter, list[tuple[type[Any], Any]]]:
    emitted: list[tuple[type[Any], Any]] = []
    converter = RunEventConverter(
        session_id=new_session_id(),
        agent_id="a",
        model_ref=models.ModelRef.model_validate({"id": "m", "providerID": "p"}),
        emit=lambda event_cls, data: emitted.append((event_cls, data)),
        clock=lambda: 1000,
    )
    return converter, emitted


def _run_tool(
    converter: RunEventConverter,
    name: str,
    args: dict[str, Any],
    *progress: Any,
    result: Any = "ok",
) -> None:
    converter.handle(
        ToolCallStartEvent(tool_call_id="c1", tool_name=name, title=name, raw_input=args)
    )
    for event in progress:
        converter.handle(event)
    converter.handle(
        ToolCallCompleteEvent(
            tool_call_id="c1",
            tool_name=name,
            tool_input=args,
            tool_result=result,
            agent_name="a",
            message_id="",
        )
    )


def _success(emitted: list[tuple[type[Any], Any]]) -> models.SessionToolSuccessData:
    (data,) = [data for cls, data in emitted if cls is models.SessionToolSuccess]
    assert isinstance(data, models.SessionToolSuccessData)
    return data


def _diff(path: str, old: str | None, new: str) -> ToolCallProgressEvent:
    return ToolCallProgressEvent(
        tool_call_id="c1", items=[DiffContentItem(path=path, old_text=old, new_text=new)]
    )


def test_an_edit_carries_its_diff_as_file_diffs() -> None:
    """The edit renderers show ``metadata.files[0].patch`` (FileDiff records, not paths)."""
    converter, emitted = _converter()
    before = "def f():\n    return 1\n"
    after = "def f():\n    return 2\n"
    args = {"path": "/w/a.py", "old_string": "return 1", "new_string": "return 2"}
    _run_tool(converter, "edit", args, _diff("/w/a.py", before, after))
    converter.finish()

    metadata = _success(emitted).metadata or {}
    (file,) = metadata["files"]
    models.FileDiffInfo.model_validate(file)
    assert file["file"] == "/w/a.py"
    assert (file["status"], file["additions"], file["deletions"]) == ("modified", 1, 1)
    assert "-    return 1" in file["patch"]
    assert "+    return 2" in file["patch"]


def test_repeated_diffs_of_a_file_are_one_diff_from_first_to_last() -> None:
    converter, emitted = _converter()
    _run_tool(
        converter,
        "write",
        {"path": "/w/new.txt", "content": "b\n"},
        _diff("/w/new.txt", None, "a\n"),
        _diff("/w/new.txt", "a\n", "b\n"),
    )
    converter.finish()

    (file,) = (_success(emitted).metadata or {})["files"]
    assert (file["status"], file["additions"], file["deletions"]) == ("added", 1, 0)
    assert "+b" in file["patch"]


def test_a_patch_that_is_sent_again_counts_once() -> None:
    """ACP agents send a call's whole content with each update."""
    converter, emitted = _converter()
    first = PatchContentItem(path="/w/a.py", patch="@@ -1 +1 @@\n-1\n+2\n")
    second = PatchContentItem(path="/w/a.py", patch="@@ -9 +9 @@\n-8\n+9\n")
    updates = [
        ToolCallProgressEvent(tool_call_id="c1", items=items, replace_content=True)
        for items in ([first], [first, second], [])
    ]
    _run_tool(converter, "edit", {"path": "/w/a.py"}, *updates)
    converter.finish()

    files = (_success(emitted).metadata or {})["files"]
    assert [file["patch"] for file in files] == [first.patch, second.patch]


def test_a_shell_call_reports_its_exit_code() -> None:
    converter, emitted = _converter()
    exited = ToolCallProgressEvent.process_exit(
        tool_call_id="c1", process_id="p1", exit_code=3, final_output="boom\n"
    )
    _run_tool(converter, "bash", {"command": "exit 3"}, exited)
    converter.finish()

    assert (_success(emitted).metadata or {})["exit"] == 3


def test_a_killed_shell_call_says_so() -> None:
    converter, emitted = _converter()
    killed = ToolCallProgressEvent.process_killed(tool_call_id="c1", process_id="p1")
    _run_tool(converter, "bash", {"command": "sleep 99"}, killed)
    converter.finish()

    assert (_success(emitted).metadata or {})["killed"] is True


def test_the_plan_of_a_tool_call_stays_in_its_final_metadata() -> None:
    """Terminal tool events replace the running metadata, so the todos must be in them."""
    converter, emitted = _converter()
    entries = [PlanEntry(content="Fix", status="in_progress", priority="high")]
    plan = PlanUpdateEvent(entries=entries, tool_call_id="c1")
    _run_tool(converter, "set_plan", {"entries": [{"content": "Fix"}]}, plan)
    converter.finish()

    todos = (_success(emitted).metadata or {})["todos"]
    assert todos == [{"content": "Fix", "status": "in_progress", "priority": "high"}]


def test_a_step_lists_the_files_its_tools_changed() -> None:
    """``snapshot.files`` feeds the web client's changed-files row of a turn."""
    converter, emitted = _converter()
    _run_tool(converter, "edit", {"path": "/w/a.py"}, _diff("/w/a.py", "a\n", "b\n"))
    converter.finish()

    (ended,) = [data for cls, data in emitted if cls is models.SessionStepEnded]
    assert ended.files == ["/w/a.py"]


def test_changed_files_are_announced() -> None:
    """The web client's review panel refreshes on ``filesystem.changed``."""
    converter, emitted = _converter()
    _run_tool(
        converter,
        "edit",
        {"path": "/w/a.py"},
        _diff("/w/a.py", "a\n", "b\n"),
        _diff("/w/new.py", None, "c\n"),
    )

    changes = [data for cls, data in emitted if cls is models.FilesystemChanged]
    assert [(c.file, c.event) for c in changes] == [("/w/a.py", "change"), ("/w/new.py", "add")]


def test_plan_tools_use_the_todo_renderer() -> None:
    """OpenCode renders ``todowrite`` from ``input.todos``."""
    entries = [{"content": "Fix", "status": "pending"}]
    assert display_name("set_plan") == "todowrite"
    assert display_input("set_plan", {"entries": entries}) == {"todos": entries}
    assert display_name("TodoWrite") == "todowrite"


def test_skill_calls_name_the_skill_by_id() -> None:
    """OpenCode's skill renderers read ``input.id`` (or ``metadata.name``)."""
    assert display_input("load_skill", {"skill_name": "pdf"}) == {"id": "pdf"}
    assert display_input("Skill", {"skill": "pdf"}) == {"id": "pdf"}


def test_edit_arguments_use_opencode_names() -> None:
    args = {"path": "a.py", "old_string": "x", "new_string": "y", "replace_all": True}
    assert display_input("edit", args) == {
        "path": "a.py",
        "oldString": "x",
        "newString": "y",
        "replaceAll": True,
    }


async def test_an_edit_permission_shows_the_diff(
    client: AsyncClient, pool: Any, tmp_path: Path
) -> None:
    """The permission prompt renders ``metadata.files[0].patch`` (else "No diff provided")."""
    target = tmp_path / "a.py"
    target.write_text("def f():\n    return 1\n")
    args = {"path": str(target), "old_string": "return 1", "new_string": "return 2"}

    def edit(path: str, old_string: str, new_string: str) -> str:
        """Edit a file."""
        return "edited"

    async def stream(messages: list[Any], info: AgentInfo) -> AsyncIterator[Any]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name="edit", json_args=json.dumps(args), tool_call_id="c1")}
        else:
            yield "done"

    agent = pool.all_agents["guarded"]
    agent.tools.register_tool(edit)
    agent._model = FunctionModel(stream_function=stream)
    sid = await create_session(client, agent="guarded")
    await client.post(f"/api/session/{sid}/prompt", json={"text": "edit"})

    async def asked() -> bool:
        return bool((await client.get(f"/api/session/{sid}/permission")).json()["data"])

    await wait_for(asked)
    request = (await client.get(f"/api/session/{sid}/permission")).json()["data"][0]
    (file,) = request["metadata"]["files"]
    assert file["file"] == str(target)
    assert "@@ -1,2 +1,2 @@" in file["patch"]  # The whole file, at its real lines
    assert "-    return 1" in file["patch"]
    assert "+    return 2" in file["patch"]
    await client.post(
        f"/api/session/{sid}/permission/{request['id']}/reply", json={"decision": "reject"}
    )
    await client.post(f"/api/experimental/session/{sid}/wait")


@pytest.mark.parametrize(
    ("tool", "stats", "expected"),
    [
        ("grep", StatsContentItem(matches=3), {"matches": 3, "truncated": False}),
        ("Glob", StatsContentItem(files=7, truncated=True), {"count": 7, "truncated": True}),
        ("list_directory", StatsContentItem(files=2), {"count": 2, "truncated": False}),
    ],
)
def test_result_stats_become_the_counts_opencode_renders(
    tool: str, stats: StatsContentItem, expected: dict[str, Any]
) -> None:
    """The grep renderer reads ``metadata.matches``, glob ``metadata.count`` ("(3 matches)")."""
    converter, emitted = _converter()
    found = ToolCallProgressEvent(
        tool_call_id="c1", items=[TextContentItem(text="found"), stats], replace_content=True
    )
    _run_tool(converter, tool, {"pattern": "x"}, found)
    converter.finish()

    metadata = _success(emitted).metadata or {}
    assert {k: metadata[k] for k in ("matches", "count", "truncated") if k in metadata} == expected
    assert metadata["output"] == "found"  # The item adds no text


def test_the_latest_result_stats_win() -> None:
    converter, emitted = _converter()
    first = ToolCallProgressEvent(tool_call_id="c1", items=[StatsContentItem(matches=1)])
    second = ToolCallProgressEvent(tool_call_id="c1", items=[StatsContentItem(matches=4)])
    _run_tool(converter, "grep", {"pattern": "x"}, first, second)
    converter.finish()

    assert (_success(emitted).metadata or {})["matches"] == 4


def test_tools_without_result_stats_send_no_counts() -> None:
    converter, emitted = _converter()
    _run_tool(converter, "grep", {"pattern": "x"})
    converter.finish()

    metadata = _success(emitted).metadata or {}
    assert not {"matches", "count", "truncated"} & metadata.keys()


def _plan(*entries: tuple[str, str]) -> PlanUpdateEvent:
    plan = [PlanEntry(content=c, status=s) for c, s in entries]  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
    return PlanUpdateEvent(entries=plan, tool_call_id="c1")


def test_step_plan_tools_are_followed_by_the_todo_checklist() -> None:
    """The TUI's checklist and sidebar read ``input.todos`` of the latest ``todowrite``."""
    converter, emitted = _converter()
    plan = _plan(("Fix", "in_progress"), ("Test", "pending"))
    _run_tool(converter, "update_plan_entry", {"index": 0, "status": "in_progress"}, plan)
    converter.finish()

    started = [d for cls, d in emitted if cls is models.SessionToolInputStarted]
    assert [(d.id, d.name) for d in started] == [
        ("c1", "update_plan_entry"),
        ("c1-plan", "todowrite"),
    ]
    todos = [
        {"content": "Fix", "status": "in_progress", "priority": "medium"},
        {"content": "Test", "status": "pending", "priority": "medium"},
    ]
    (called,) = [d for cls, d in emitted if cls is models.SessionToolCalled and d.id == "c1-plan"]
    assert called.input == {"todos": todos}
    (done,) = [d for cls, d in emitted if cls is models.SessionToolSuccess and d.id == "c1-plan"]
    assert (done.metadata or {})["todos"] == todos
    assert done.assistant_message_id == called.assistant_message_id


def test_no_extra_checklist_without_a_plan_change() -> None:
    """``set_plan`` is a todowrite itself; a failed step tool changed nothing."""
    converter, emitted = _converter()
    _run_tool(converter, "set_plan", {"entries": []}, _plan(("Fix", "pending")))
    converter.handle(
        ToolCallStartEvent(tool_call_id="c2", tool_name="update_plan_entry", title="u")
    )
    converter.handle(
        ToolCallCompleteEvent(
            tool_call_id="c2",
            tool_name="update_plan_entry",
            tool_input={"index": 9},
            tool_result="Error: Index 9 out of range (0-0)",
            agent_name="a",
            message_id="",
        )
    )
    converter.finish()

    names = [d.name for cls, d in emitted if cls is models.SessionToolInputStarted]
    assert names == ["todowrite", "update_plan_entry"]


@pytest.mark.parametrize(
    ("tool", "action"),
    [
        # AgentPool tools
        ("bash", "shell"),
        ("sandbox_bash", "shell"),
        ("write", "edit"),
        ("edit", "edit"),
        ("regex_replace_lines", "edit"),
        ("read", "read"),
        ("list_directory", "read"),
        ("grep", "grep"),
        ("load_skill", "skill"),
        ("task", "subagent"),
        # Claude Code tools
        ("Bash", "shell"),
        ("Write", "edit"),
        ("Edit", "edit"),
        ("MultiEdit", "edit"),
        ("NotebookEdit", "edit"),
        ("Read", "read"),
        ("Glob", "glob"),
        ("WebFetch", "webfetch"),
        ("WebSearch", "websearch"),
        ("Task", "subagent"),
        # Codex approvals
        ("command_execution", "shell"),
        ("file_change", "edit"),
        ("skill:pdf", "skill"),
        # Anything else keeps its name (generic "Call tool X")
        ("add", "add"),
    ],
)
def test_permission_actions_are_opencodes(tool: str, action: str) -> None:
    """OpenCode's prompt picks its view by action (``edit``: the diff, ``shell``: the command)."""
    assert permission_action(tool) == action


async def _permission_request(
    client: AsyncClient, pool: Any, tool: Any, name: str, args: dict[str, Any]
) -> dict[str, Any]:
    """The permission request of one ``guarded`` call of ``tool`` (named ``name``)."""

    async def stream(messages: list[Any], info: AgentInfo) -> AsyncIterator[Any]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name=name, json_args=json.dumps(args), tool_call_id="c1")}
        else:
            yield "done"

    agent = pool.all_agents["guarded"]
    agent.tools.register_tool(tool, name_override=name)
    agent._model = FunctionModel(stream_function=stream)
    sid = await create_session(client, agent="guarded")
    await client.post(f"/api/session/{sid}/prompt", json={"text": "go"})

    async def asked() -> bool:
        return bool((await client.get(f"/api/session/{sid}/permission")).json()["data"])

    await wait_for(asked)
    request: dict[str, Any] = (await client.get(f"/api/session/{sid}/permission")).json()["data"][0]
    await client.post(
        f"/api/session/{sid}/permission/{request['id']}/reply", json={"decision": "reject"}
    )
    await client.post(f"/api/experimental/session/{sid}/wait")
    return request


async def test_a_write_permission_is_an_edit_with_its_diff(
    client: AsyncClient, pool: Any, tmp_path: Path
) -> None:
    target = tmp_path / "new.txt"

    def write(path: str, content: str) -> str:
        """Write a file."""
        return "written"

    args = {"path": str(target), "content": "one\ntwo\n"}
    request = await _permission_request(client, pool, write, "write", args)
    assert request["action"] == "edit"
    assert request["resources"] == [str(target)]
    (file,) = request["metadata"]["files"]
    assert "+one" in file["patch"]


async def test_claude_code_permissions_use_opencode_actions(
    client: AsyncClient, pool: Any, tmp_path: Path
) -> None:
    target = tmp_path / "a.py"
    target.write_text("x = 1\n")

    def edit(file_path: str, old_string: str, new_string: str) -> str:
        """Edit a file (Claude Code's arguments)."""
        return "edited"

    args = {"file_path": str(target), "old_string": "x = 1", "new_string": "x = 2"}
    request = await _permission_request(client, pool, edit, "Edit", args)
    assert request["action"] == "edit"
    (file,) = request["metadata"]["files"]
    assert "-x = 1" in file["patch"]
    assert "+x = 2" in file["patch"]


async def test_a_shell_permission_is_a_shell_action(client: AsyncClient, pool: Any) -> None:
    def bash(command: str) -> str:
        """Run a command (Claude Code's Bash)."""
        return ""

    request = await _permission_request(client, pool, bash, "Bash", {"command": "echo hi"})
    assert request["action"] == "shell"
    assert request["resources"] == ["echo hi"]


@pytest.mark.parametrize("tool", ["question", "AskUserQuestion"])
def test_question_answers_go_to_the_question_renderer(tool: str) -> None:
    """OpenCode's question part lists ``metadata.answers`` (else "Asked N questions")."""
    converter, emitted = _converter()
    args = {"questions": [{"question": "Which database?", "header": "DB", "options": []}]}
    answers = ToolCallProgressEvent(
        tool_call_id="c1", items=[AnswersContentItem(answers=[["MariaDB"]])]
    )
    _run_tool(converter, tool, args, answers)
    (started,) = [d for cls, d in emitted if cls is models.SessionToolInputStarted]
    assert started.name == "question"
    success = _success(emitted)
    assert success.metadata is not None
    assert success.metadata["answers"] == [["MariaDB"]]


def test_the_calls_of_a_program_go_to_the_execute_renderer() -> None:
    """#148.1: OpenCode's execute part draws the calls in ``metadata.toolCalls``."""
    converter, emitted = _converter()
    calls = [
        {"tool": "read", "status": "completed", "input": {"path": "a.py"}},
        {"tool": "shell", "status": "running", "input": {"command": "ls"}},
    ]
    first, both = (
        ToolCallProgressEvent(tool_call_id="c1", items=[ProgramCallsContentItem(calls=made)])
        for made in (calls[:1], calls)
    )
    _run_tool(converter, "execute", {"code": "..."}, first, both)

    progress = [d.metadata.get("toolCalls") for c, d in emitted if c is models.SessionToolProgress]
    assert progress[-2:] == [calls[:1], calls]  # Listed while the program runs
    success = _success(emitted)
    assert success.metadata is not None
    assert success.metadata["toolCalls"] == calls
