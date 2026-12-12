"""Map AgentPool / Claude Code / Codex tool calls onto OpenCode's tool renderers.

OpenCode clients render tool calls by tool name (``shell``, ``read``, ``edit``, ``grep``, ...)
and read OpenCode's argument names (``path``, ``oldString``, ``include``, ...). Calls are
translated for display only: the agent's own history keeps the original names and arguments,
and the original tool name is kept in the tool metadata (``agentpoolTool``).

Unknown tools keep their name and arguments and use OpenCode's generic renderer.

Permission requests use OpenCode's action names too (``permission_action``): its prompt picks
the view by action (``edit``: the diff, ``shell``: the command, ...), and its permission rules
(saved "always" answers, session rules) are keyed by them.
"""

from dataclasses import dataclass, field
from typing import Any


ORIGINAL_TOOL_KEY = "agentpoolTool"
"""Tool metadata key holding the agent's own tool name."""


@dataclass(frozen=True)
class ToolDisplay:
    """How one tool is presented to OpenCode clients."""

    name: str
    """OpenCode tool (renderer) name."""
    rename: dict[str, str] = field(default_factory=dict)
    """Argument renames (agent argument -> OpenCode argument)."""


_EDIT = {"old_string": "oldString", "new_string": "newString", "replace_all": "replaceAll"}
_FILE = {"file_path": "path"}

TOOL_DISPLAYS: dict[str, ToolDisplay] = {
    # AgentPool tools
    "bash": ToolDisplay("shell"),
    "sandbox_bash": ToolDisplay("shell"),
    "execute_code": ToolDisplay("execute"),
    "read": ToolDisplay("read", {"line": "offset"}),
    "write": ToolDisplay("write"),
    "edit": ToolDisplay("edit", _EDIT),
    "regex_replace_lines": ToolDisplay("edit"),
    "grep": ToolDisplay("grep", {"file_pattern": "include"}),
    # OpenCode lists folders through read since its list tool went (2026-04); the TUI has no
    # list renderer (the web still has one)
    "list_directory": ToolDisplay("read"),
    "load_skill": ToolDisplay("skill", {"skill_name": "id"}),
    "set_plan": ToolDisplay("todowrite", {"entries": "todos"}),
    "task": ToolDisplay("subagent", {"agent_or_team": "agent"}),
    # Claude Code tools
    "Bash": ToolDisplay("shell"),
    "Read": ToolDisplay("read", _FILE),
    "Write": ToolDisplay("write", _FILE),
    "Edit": ToolDisplay("edit", _FILE | _EDIT),
    "Glob": ToolDisplay("glob"),
    "Grep": ToolDisplay("grep", {"glob": "include"}),
    "LS": ToolDisplay("read"),
    "WebFetch": ToolDisplay("webfetch"),
    "WebSearch": ToolDisplay("websearch"),
    "Task": ToolDisplay("subagent", {"subagent_type": "agent"}),
    "Agent": ToolDisplay("subagent", {"subagent_type": "agent"}),
    "Skill": ToolDisplay("skill", {"skill": "id"}),
    "TodoWrite": ToolDisplay("todowrite"),
    "AskUserQuestion": ToolDisplay("question"),
    # Codex tools
    "web_search": ToolDisplay("websearch"),
}


def display_name(tool_name: str) -> str:
    """OpenCode tool name for an agent tool."""
    display = TOOL_DISPLAYS.get(tool_name)
    return display.name if display is not None else tool_name


def display_input(tool_name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    """Tool arguments with OpenCode argument names (unmapped arguments are kept)."""
    display = TOOL_DISPLAYS.get(tool_name)
    if display is None or not display.rename:
        return tool_input
    return {display.rename.get(key, key): value for key, value in tool_input.items()}


_PERMISSION_ACTIONS: dict[str, str] = {
    # OpenCode's write and patch tools ask for "edit" (one rule covers every file change)
    "write": "edit",
    "patch": "edit",
    # Tools without a renderer of their own
    "MultiEdit": "edit",
    "NotebookEdit": "edit",
    # Codex approvals (``CodexAgent._on_approval``)
    "command_execution": "shell",
    "file_change": "edit",
}


def permission_action(tool_name: str) -> str:
    """OpenCode permission action for a tool call (unknown tools keep their name).

    Codex asks for skills as ``skill:<name>``: the action is ``skill``.
    """
    if tool_name.startswith("skill:"):
        return "skill"
    name = _PERMISSION_ACTIONS.get(tool_name, display_name(tool_name))
    return _PERMISSION_ACTIONS.get(name, name)
