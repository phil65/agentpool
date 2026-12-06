"""AgentPool event helpers."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from agentpool.agents.events import DiffContentItem, LocationContentItem


if TYPE_CHECKING:
    from collections.abc import Mapping

    from clawd_code_sdk.models import ToolInput

    from agentpool.agents.events import ToolCallContentItem
    from agentpool.tools.base import ToolKind


@dataclass
class RichToolInfo:
    """Rich display information derived from tool name and input."""

    title: str
    """Human-readable title for the tool call."""
    kind: ToolKind = "other"
    """Category of tool operation."""
    locations: list[LocationContentItem] = field(default_factory=list)
    """File locations involved in the operation."""
    content: list[ToolCallContentItem] = field(default_factory=list)
    """Rich content items (diffs, text, etc.)."""


def derive_rich_tool_info(name: str, input_data: ToolInput | dict[str, Any]) -> RichToolInfo:  # noqa: PLR0911, PLR0915
    """Derive rich display info from tool name and input arguments.

    Maps MCP tool names and their inputs to human-readable titles, kinds,
    and location information for rich UI display. Handles both Claude Code
    built-in tools and MCP bridge tools.

    Args:
        name: The tool name (e.g., "Read", "mcp__server__read")
        input_data: The tool input arguments

    Returns:
        RichToolInfo with derived display information
    """
    # Extract the actual tool name if it's an MCP bridge tool
    # Format: mcp__{server_name}__{tool_name}
    actual_name = name
    if name.startswith("mcp__") and "__" in name[5:]:
        parts = name.split("__")
        if len(parts) >= 3:  # noqa: PLR2004
            actual_name = parts[-1]  # Get the last part (actual tool name)

    # Normalize to lowercase for matching
    tool_lower = actual_name.lower()
    # The arguments are the model's (or an MCP tool's): values of other types are ignored
    # Read operations
    if tool_lower in ("read", "read_file"):
        path = _text(input_data, "file_path", "path")
        offset = _number(input_data, "offset", "line")
        suffix = ""
        if limit := _number(input_data, "limit"):
            start = (offset or 0) + 1
            end = (offset or 0) + limit
            suffix = f" ({start}-{end})"
        elif offset:
            suffix = f" (from line {offset + 1})"
        title = f"Read {path}{suffix}" if path else "Read File"
        locations = [LocationContentItem(path=path, line=offset or 0)] if path else []
        return RichToolInfo(title=title, kind="read", locations=locations)

    # Write operations
    if tool_lower in ("write", "write_file"):
        path = _text(input_data, "file_path", "path")
        content = _text(input_data, "content")
        return RichToolInfo(
            title=f"Write {path}" if path else "Write File",
            kind="edit",
            locations=[LocationContentItem(path=path)] if path else [],
            content=[DiffContentItem(path=path, old_text=None, new_text=content)] if path else [],
        )
    # Edit operations
    if tool_lower in ("edit", "edit_file"):
        path = _text(input_data, "file_path", "path")
        old_string = _text(input_data, "old_string", "old_text")
        new_string = _text(input_data, "new_string", "new_text")
        return RichToolInfo(
            title=f"Edit {path}" if path else "Edit File",
            kind="edit",
            locations=[LocationContentItem(path=path)] if path else [],
            content=[DiffContentItem(path=path, old_text=old_string, new_text=new_string)]
            if path
            else [],
        )
    # Delete operations
    if tool_lower in ("delete", "delete_path", "delete_file"):
        path = _text(input_data, "file_path", "path")
        locations = [LocationContentItem(path=path)] if path else []
        title = f"Delete {path}" if path else "Delete"
        return RichToolInfo(title=title, kind="delete", locations=locations)
    # Bash/terminal operations
    if tool_lower in ("bash", "execute", "run_command", "execute_command", "execute_code"):
        command = _text(input_data, "command", "code")
        escaped_cmd = command.replace("`", "\\`")  # Escape backticks in command
        title = f"`{escaped_cmd}`" if escaped_cmd else "Terminal"
        return RichToolInfo(title=title, kind="execute")
    # Search operations
    if tool_lower in ("grep", "search", "glob", "find"):
        pattern = _text(input_data, "pattern", "query")
        path = _text(input_data, "path")
        title = f"Search for '{pattern}'" if pattern else "Search"
        if path:
            title += f" in {path}"
        locations = [LocationContentItem(path=path)] if path else []
        return RichToolInfo(title=title, kind="search", locations=locations)
    # List directory
    if tool_lower in ("ls", "list", "list_directory"):
        path = _text(input_data, "path") or "."
        title = f"List {path}" if path != "." else "List current directory"
        return RichToolInfo(title=title, kind="search", locations=[LocationContentItem(path=path)])
    # Web operations
    if tool_lower in ("webfetch", "web_fetch", "fetch"):
        url = _text(input_data, "url")
        return RichToolInfo(title=f"Fetch {url}" if url else "Web Fetch", kind="fetch")
    if tool_lower in ("websearch", "web_search", "search_web"):
        query = _text(input_data, "query")
        return RichToolInfo(title=f"Search: {query}" if query else "Web Search", kind="fetch")
    # Task/subagent operations
    if tool_lower == "task":
        description = _text(input_data, "description")
        return RichToolInfo(title=description or "Task", kind="think")
    # Notebook operations
    if tool_lower in ("notebookread", "notebook_read"):
        path = _text(input_data, "notebook_path")
        title = f"Read Notebook {path}" if path else "Read Notebook"
        locations = [LocationContentItem(path=path)] if path else []
        return RichToolInfo(title=title, kind="read", locations=locations)
    if tool_lower in ("notebookedit", "notebook_edit"):
        path = _text(input_data, "notebook_path")
        title = f"Edit Notebook {path}" if path else "Edit Notebook"
        locations = [LocationContentItem(path=path)] if path else []
        return RichToolInfo(title=title, kind="edit", locations=locations)
    # Default: use the tool name as title
    return RichToolInfo(title=actual_name, kind="other")


def _text(input_data: Mapping[str, Any], *keys: str) -> str:
    """The first non-empty string argument among ``keys`` ("" if none)."""
    for key in keys:
        if isinstance(value := input_data.get(key), str) and value:
            return value
    return ""


def _number(input_data: Mapping[str, Any], *keys: str) -> int | None:
    """The first integer argument among ``keys`` (None if none)."""
    for key in keys:
        value = input_data.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None
