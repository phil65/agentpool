"""ACP tool kinds inferred from tool names (`infer_tool_kind`)."""

import importlib
import pkgutil
from typing import Any

from aclientp.schema import v2
from fsspec.implementations.memory import MemoryFileSystem
from pydantic_ai import FunctionToolCallEvent, ToolCallPart
import pytest
from upathtools import to_async_fs

from agentpool import Agent, AgentContext
from agentpool.acp_utils import infer_tool_kind
from agentpool.agents.events import ToolCallStartEvent
from agentpool.agents.native_agent.helpers import ToolEventTracker
import agentpool.tool_impls
from agentpool.tool_impls.delete_path import create_delete_path_tool
from agentpool.tool_impls.grep import create_grep_tool
from agentpool.tool_impls.list_directory import create_list_directory_tool
from agentpool_server.acp_server.event_converter import ACPEventConverter


BUILTIN_TOOLS = [
    # agentpool.tool_impls and the fsspec toolset
    ("read", "read"),
    ("list_directory", "read"),
    ("grep", "search"),
    ("delete_path", "delete"),
    ("download_file", "fetch"),
    ("write", "edit"),
    ("edit", "edit"),
    ("agentic_edit", "edit"),
    ("regex_replace_lines", "edit"),
    ("edit_file", "edit"),
    ("bash", "execute"),
    ("sandbox_bash", "execute"),
    ("execute_code", "execute"),
    ("question", "other"),
    ("agent_cli", "other"),
    # code, execution environment, debug
    ("format_code", "execute"),
    ("ast_grep", "search"),
    ("run_diagnostics", "execute"),
    ("start_process", "execute"),
    ("get_process_output", "execute"),
    ("wait_for_process", "execute"),
    ("kill_process", "execute"),
    ("release_process", "execute"),
    ("list_processes", "search"),
    ("execute_introspection", "execute"),
    ("get_logs", "read"),
    ("get_platform_paths", "read"),
    # skills, subagents, cron, events, messages, notifications
    ("load_skill", "read"),
    ("list_skills", "read"),
    ("read_skill_file", "read"),
    ("list_available_nodes", "search"),
    ("task", "other"),
    ("list_background_tasks", "read"),
    ("read_task_output", "read"),
    ("stop_background_task", "other"),
    ("ask_researcher", "other"),
    ("cron_add", "other"),
    ("cron_list", "read"),
    ("cron_remove", "delete"),
    ("publish_event", "other"),
    ("send_message", "other"),
    ("send_notification", "other"),
    # plan
    ("get_plan", "think"),
    ("set_plan", "think"),
    ("add_plan_entry", "think"),
    ("update_plan_entry", "think"),
    ("remove_plan_entry", "think"),
    # config creation, MCP discovery, search, VFS, code mode
    ("create_config", "edit"),
    ("show_schema_as_code", "read"),
    ("list_schema", "read"),
    ("read_schema_node", "read"),
    ("search_mcp_servers", "search"),
    ("list_mcp_tools", "search"),
    ("call_mcp_tool", "execute"),
    ("web_search", "search"),
    ("news_search", "search"),
    ("vfs_list", "search"),
    ("vfs_read", "read"),
    ("vfs_info", "read"),
    ("execute_tool", "execute"),
]

OTHER_AGENTS_TOOLS = [
    # Claude Code (also behind an MCP prefix)
    ("Read", "read"),
    ("Write", "edit"),
    ("Edit", "edit"),
    ("MultiEdit", "edit"),
    ("NotebookEdit", "edit"),
    ("Bash", "execute"),
    ("BashOutput", "execute"),
    ("KillShell", "execute"),
    ("Glob", "search"),
    ("Grep", "search"),
    ("LS", "read"),
    ("WebFetch", "fetch"),
    ("WebSearch", "search"),
    ("TodoWrite", "think"),
    ("ExitPlanMode", "switch_mode"),
    ("mcp__acp__Read", "read"),
    ("mcp__acp__Write", "edit"),
    # Codex
    ("shell", "execute"),
    ("exec_command", "execute"),
    ("write_stdin", "execute"),
    ("apply_patch", "edit"),
    ("update_plan", "think"),
    ("list_dir", "read"),
    ("grep_files", "search"),
    ("view_image", "read"),
    # OpenCode
    ("list", "read"),
    ("glob", "search"),
    ("patch", "edit"),
    ("multiedit", "edit"),
    ("todowrite", "think"),
    ("webfetch", "fetch"),
    ("websearch", "search"),
    # Other spellings
    ("read_file", "read"),
    ("readFile", "read"),
    ("read-file", "read"),
    ("fs/read_text_file", "read"),
    ("write_file", "edit"),
    ("move_file", "move"),
    ("mv", "move"),
    ("rename", "move"),
    ("rm", "delete"),
    ("remove_file", "delete"),
    ("find_files", "search"),
    ("find_and_replace", "edit"),
    ("run_command", "execute"),
    ("terminal", "execute"),
    ("download", "fetch"),
    ("web_fetch", "fetch"),
    ("HTTPRequest", "fetch"),
    ("sequentialthinking", "think"),
]

# Names a substring match misread (format_code above too): "rm" in transform, "run" in
# prune, "plan" in explanation, "search" in researcher, "request" in request_permission ...
NOT_SUBSTRINGS = [
    ("transform", "other"),
    ("confirm", "other"),
    ("permissions", "other"),
    ("normalize", "other"),
    ("perform", "other"),
    ("inform", "other"),
    ("prune", "other"),
    ("truncate", "other"),
    ("explanation", "other"),
    ("budget_report", "other"),
    ("target", "other"),
    ("researcher", "other"),
    ("request_permission", "other"),
    ("summarize", "other"),
]


@pytest.mark.parametrize(("name", "kind"), BUILTIN_TOOLS + OTHER_AGENTS_TOOLS + NOT_SUBSTRINGS)
def test_infer_tool_kind(name: str, kind: str) -> None:
    assert infer_tool_kind(name) == kind


def _tool_impl_modules() -> list[Any]:
    path = agentpool.tool_impls.__path__
    names = [m.name for m in pkgutil.iter_modules(path) if m.ispkg]
    return [importlib.import_module(f"agentpool.tool_impls.{n}") for n in names]


@pytest.mark.parametrize("module", _tool_impl_modules(), ids=lambda m: m.NAME)
def test_tool_impl_name_gives_its_category(module: Any) -> None:
    """A built-in tool's name says the kind the tool is registered (and reports itself) with."""
    assert infer_tool_kind(module.NAME) == module.CATEGORY


@pytest.fixture
def memfs() -> MemoryFileSystem:
    fs = MemoryFileSystem(skip_instance_cache=True)
    fs.store = {}
    fs.pseudo_dirs = [""]
    fs.mkdir("/mem")
    fs.pipe("/mem/notes.txt", b"one\nneedle\nthree\n")
    return fs


@pytest.mark.parametrize(
    ("create", "args"),
    [
        (create_list_directory_tool, {"path": "/mem"}),
        (create_grep_tool, {"pattern": "needle", "path": "/mem"}),
        (create_delete_path_tool, {"path": "/mem/notes.txt"}),
    ],
    ids=["list_directory", "grep", "delete_path"],
)
async def test_tool_call_keeps_its_kind(
    memfs: MemoryFileSystem,
    create: Any,
    args: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The kind of a call's first ``tool_call`` is the kind its tool reports later.

    The first update comes from the tool name (native agent), the later one from the tool
    itself (``ctx.events.tool_call_start``): a client saw ``grep`` go from other to search.
    """
    tool = create(fs=to_async_fs(memfs))
    call = ToolCallPart(tool_name=tool.name, args=args, tool_call_id="call_1")
    tracker = ToolEventTracker(agent_name="agent", message_id="m1")
    events: list[Any] = tracker.process(FunctionToolCallEvent(part=call))

    agent = Agent[None](name="agent", model="test")
    ctx = AgentContext(node=agent, tool_call_id="call_1", tool_name=tool.name, tool_input=args)

    async def capture(event: Any) -> None:
        events.append(event)

    monkeypatch.setattr(ctx, "emit_event", capture)
    await tool.execute_and_unwrap(ctx=ctx, **args)

    converter = ACPEventConverter()
    updates = [
        u
        for event in events
        if isinstance(event, ToolCallStartEvent)
        async for u in converter.convert(event)
        if isinstance(u, v2.ToolCallSessionUpdate)
    ]
    assert len(updates) == 2
    assert {u.kind for u in updates} == {tool.category}
