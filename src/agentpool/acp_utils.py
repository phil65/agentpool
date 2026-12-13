"""Utility functions for ACP (Agent Client Protocol)."""

import base64
from collections.abc import Sequence
import functools
import re
from typing import TYPE_CHECKING, Any

from aclientp.schema.v2 import (
    AudioContent,
    BlobResourceContents,
    EmbeddedResource,
    ImageContent,
    PermissionOption,
    ResourceLink,
    TextContent as ACPTextContent,
)
from pydantic import MISSING
from pydantic_ai import (
    AudioUrl,
    BinaryContent,
    DocumentUrl,
    ImageUrl,
    TextContent,
    ToolReturn,
    VideoUrl,
)


if TYPE_CHECKING:
    from collections.abc import Mapping

    from aclientp.schema.v2 import ContentBlock
    from pydantic_ai import UserContent
    from pydantic_ai.messages import ToolReturnContent

    from agentpool.tools.base import ToolKind


DEFAULT_PERMISSION_OPTIONS = [
    PermissionOption(option_id="allow_once", name="Allow Once", kind="allow_once"),
    PermissionOption(option_id="deny_once", name="Deny Once", kind="reject_once"),
    PermissionOption(option_id="allow_always", name="Always Allow", kind="allow_always"),
    PermissionOption(option_id="deny_always", name="Always Deny", kind="reject_always"),
]


def to_acp_content_blocks(  # noqa: PLR0911
    tool_output: (
        ToolReturn
        | list[ToolReturn]
        | ToolReturnContent
        | UserContent
        | Sequence[UserContent]
        | Mapping[str, Any]
        | None
    ),
) -> list[ContentBlock]:
    """Convert pydantic-ai tool output to raw ACP v2 content blocks.

    Returns unwrapped content blocks that can be used directly or wrapped
    in ``v2.Content`` as needed.

    Args:
        tool_output: Output from pydantic-ai tool execution

    Returns:
        List of ACP v2 ContentBlock objects
    """
    match tool_output:
        case None:
            return []

        case ToolReturn(return_value=return_value, content=content, metadata=meta):
            result_blocks: list[ContentBlock] = []
            field_meta = meta if isinstance(meta, dict) else MISSING
            if return_value is not None:
                result_blocks.append(ACPTextContent(text=str(return_value), field_meta=field_meta))
            if content:
                content_list = content if isinstance(content, list) else [content]
                for content_item in content_list:
                    result_blocks.extend(to_acp_content_blocks(content_item))
            return result_blocks

        case list() as items:
            list_blocks: list[ContentBlock] = []
            for item in items:
                list_blocks.extend(to_acp_content_blocks(item))
            return list_blocks

        case BinaryContent(data=data, media_type=media_type, vendor_metadata=meta):
            blob_data = base64.b64encode(data).decode()
            field_meta = meta if isinstance(meta, dict) else MISSING
            if tool_output.is_image:
                return [ImageContent(data=blob_data, mime_type=media_type, field_meta=field_meta)]
            if tool_output.is_audio:
                return [AudioContent(data=blob_data, mime_type=media_type, field_meta=field_meta)]
            uri = f"data:{media_type};base64,{blob_data[:50]}..."
            blob_resource = BlobResourceContents(
                blob=blob_data,
                mime_type=media_type or MISSING,
                uri=uri,
                field_meta=field_meta,
            )
            return [EmbeddedResource(resource=blob_resource)]

        case (
            ImageUrl(url=url, kind=kind, media_type=media_type)
            | AudioUrl(url=url, kind=kind, media_type=media_type)
            | VideoUrl(url=url, kind=kind, media_type=media_type)
            | DocumentUrl(url=url, kind=kind, media_type=media_type)
        ):
            from urllib.parse import urlparse

            parsed = urlparse(str(url))
            resource_type = kind.replace("-url", "")
            name = parsed.path.split("/")[-1] if parsed.path else resource_type
            if not name or name == "/":
                name = f"{resource_type}_{parsed.netloc}" if parsed.netloc else resource_type
            return [
                ResourceLink(
                    uri=url,
                    name=name,
                    description=f"{resource_type.title()} resource",
                    mime_type=media_type or MISSING,
                )
            ]

        case str(content) | TextContent(content=content):
            return [ACPTextContent(text=content)]

        case Sequence():
            return [ACPTextContent(text=str(i)) for i in tool_output]

        case _:
            return [ACPTextContent(text=str(tool_output))]


def generate_tool_title(tool_name: str, tool_input: dict[str, Any]) -> str:  # noqa: PLR0911
    """Generate a descriptive title for a tool call based on name and inputs.

    Args:
        tool_name: Name of the tool being called
        tool_input: Input parameters passed to the tool

    Returns:
        Human-readable title describing what the tool is doing
    """
    name_lower = tool_name.lower()

    # Exact matches for common tool names (OpenCode compatibility)
    if name_lower == "read" and (path := tool_input.get("path") or tool_input.get("file_path")):
        return f"Reading: {path}"
    if name_lower in ("write", "edit") and (
        path := tool_input.get("path") or tool_input.get("file_path")
    ):
        return f"Editing: {path}"

    # Command/script execution - show the command
    if any(k in name_lower for k in ["command", "execute", "run", "shell", "script", "bash"]) and (
        cmd := tool_input.get("command")
    ):
        # Truncate long commands
        cmd_str = str(cmd)
        if len(cmd_str) > 60:  # noqa: PLR2004
            cmd_str = cmd_str[:57] + "..."
        return f"Running: {cmd_str}"

    # File reading
    if (
        any(k in name_lower for k in ["read", "load", "get"])
        and "file" in name_lower
        and (path := tool_input.get("path") or tool_input.get("file_path"))
    ):
        return f"Reading: {path}"

    # File writing/editing
    if any(k in name_lower for k in ["write", "save", "edit", "modify"]) and (
        path := tool_input.get("path") or tool_input.get("file_path")
    ):
        return f"Editing: {path}"

    # File deletion
    if any(k in name_lower for k in ["delete", "remove"]) and (
        path := tool_input.get("path") or tool_input.get("file_path")
    ):
        return f"Deleting: {path}"

    # Directory listing
    if (
        "list" in name_lower
        and any(k in name_lower for k in ["dir", "folder", "path"])
        and (path := tool_input.get("path") or tool_input.get("directory"))
    ):
        return f"Listing: {path}"

    # Search operations
    if any(k in name_lower for k in ["search", "find", "grep", "query"]) and (
        query := tool_input.get("query") or tool_input.get("pattern") or tool_input.get("regex")
    ):
        query_str = str(query)
        if len(query_str) > 40:  # noqa: PLR2004
            query_str = query_str[:37] + "..."
        return f"Searching: {query_str}"

    # Fetch/download
    if any(k in name_lower for k in ["fetch", "download", "request"]) and (
        url := tool_input.get("url")
    ):
        url_str = str(url)
        if len(url_str) > 50:  # noqa: PLR2004
            url_str = url_str[:47] + "..."
        return f"Fetching: {url_str}"

    # Process management
    if "process" in name_lower:
        if "start" in name_lower and (cmd := tool_input.get("command")):
            return f"Starting process: {cmd}"
        if "kill" in name_lower and (pid := tool_input.get("process_id")):
            return f"Killing process: {pid}"
        if "output" in name_lower and (pid := tool_input.get("process_id")):
            return f"Getting output: {pid}"

    # Code execution
    if "code" in name_lower and any(k in name_lower for k in ["execute", "run", "eval"]):
        if lang := tool_input.get("language"):
            return f"Executing {lang} code"
        return "Executing code"

    # Default: try to find any path-like or meaningful parameter
    for key in ["path", "file_path", "filepath", "filename", "name", "url", "command"]:
        if value := tool_input.get(key):
            value_str = str(value)
            if len(value_str) > 50:  # noqa: PLR2004
                value_str = value_str[:47] + "..."
            return f"{tool_name}: {value_str}"

    # Final fallback
    return f"Calling {tool_name}"


# Exact tool names (normalized: words joined by "_", see `_tool_name_tokens`).
# A built-in tool's name must give the kind the tool reports itself
# (`ctx.events.tool_call_start(kind=...)`), else its call changes kind mid-flight.
_TOOL_KINDS_BY_NAME: dict[str, ToolKind] = {
    # agentpool built-ins whose words alone would say something else
    "format_code": "execute",
    "start_process": "execute",
    "get_process_output": "execute",
    "wait_for_process": "execute",
    "release_process": "execute",
    "list_processes": "search",
    "list_available_nodes": "search",
    "list_background_tasks": "read",
    "read_task_output": "read",
    "stop_background_task": "other",
    "list_mcp_tools": "search",
    "call_mcp_tool": "execute",
    "vfs_list": "search",
    "remove_plan_entry": "think",
    # Common names of other agents (Claude Code, Codex, OpenCode, MCP servers)
    "multiedit": "edit",
    "search_replace": "edit",
    "search_and_replace": "edit",
    "find_replace": "edit",
    "find_and_replace": "edit",
    "write_stdin": "execute",
    "webfetch": "fetch",
    "websearch": "search",
    "codesearch": "search",
    "todowrite": "think",
    "todoread": "think",
    "sequentialthinking": "think",
    "switch_mode": "switch_mode",
    "set_mode": "switch_mode",
    "enter_plan_mode": "switch_mode",
    "exit_plan_mode": "switch_mode",
}

# Words that decide the kind wherever they stand in the name (first match wins).
_TOOL_KINDS_BY_WORD: dict[str, ToolKind] = {
    **dict.fromkeys(["read", "view", "cat", "load"], "read"),
    **dict.fromkeys(
        ["write", "edit", "modify", "patch", "save", "insert", "append", "replace"], "edit"
    ),
    **dict.fromkeys(["delete", "remove", "rm", "rmdir", "unlink", "erase", "trash"], "delete"),
    **dict.fromkeys(["move", "mv", "rename"], "move"),
    **dict.fromkeys(
        ["search", "find", "grep", "rg", "ripgrep", "glob", "query", "lookup", "locate"],
        "search",
    ),
    **dict.fromkeys(
        ["execute", "exec", "run", "eval", "bash", "shell", "sh", "command", "cmd", "terminal"],
        "execute",
    ),
    **dict.fromkeys(["kill", "spawn", "subprocess"], "execute"),
    **dict.fromkeys(["think", "thinking", "reason", "reasoning", "plan", "planning"], "think"),
    **dict.fromkeys(["todo", "todos"], "think"),
    **dict.fromkeys(["fetch", "download", "http", "https", "curl", "wget", "scrape"], "fetch"),
}

# Weaker words, consulted only when no word above matched (`get_plan` is about the plan).
_TOOL_KINDS_BY_WEAK_WORD: dict[str, ToolKind] = {
    **dict.fromkeys(["get", "list", "ls", "show", "info", "stat", "describe"], "read"),
    **dict.fromkeys(["create", "update", "mkdir", "touch"], "edit"),
}

_TOOL_NAME_SEGMENT = re.compile(r"__|[./:]")
_TOOL_NAME_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")


def _tool_name_tokens(tool_name: str) -> list[str]:
    """Lower-case words of a tool name's last segment.

    The segment after the last ``__``, ``.``, ``/`` or ``:`` (``mcp__server__Read`` ->
    ``Read``), split on ``_``, ``-`` and other non-alphanumerics and on camelCase
    (``readFile``, ``WebFetch``, ``HTTPRequest``).
    """
    segments = [s for s in _TOOL_NAME_SEGMENT.split(tool_name) if s]
    last = segments[-1] if segments else tool_name
    return [w.lower() for w in _TOOL_NAME_WORD.findall(last)]


@functools.lru_cache(maxsize=1024)
def infer_tool_kind(tool_name: str) -> ToolKind:
    """Determine the ACP tool kind of a tool from its name.

    Known names first (agentpool's built-in tools and common ones of other agents),
    then the name's words (never substrings: ``format_code`` is no ``rm``): the first
    word naming an action decides, then weaker words like ``get`` or ``create``.

    Args:
        tool_name: Name of the tool

    Returns:
        Tool kind string for ACP protocol
    """
    tokens = _tool_name_tokens(tool_name)
    if (kind := _TOOL_KINDS_BY_NAME.get("_".join(tokens))) is not None:
        return kind
    for table in (_TOOL_KINDS_BY_WORD, _TOOL_KINDS_BY_WEAK_WORD):
        for token in tokens:
            if (kind := table.get(token)) is not None:
                return kind
    return "other"
