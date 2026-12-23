"""Output items and their wire form.

The agent's own tools (bash, files, MCP, subagents) run on the server: Open Responses calls
them internally hosted tools, whose items an implementer defines under its own slug. Ours is
``agentpool:tool_call``. Clients built for OpenAI's API know ``mcp_call`` instead (the
OpenAI SDKs, which send ``X-Stainless-*`` headers), so they get that form; the
``X-AgentPool-Tool-Items`` header (``agentpool`` or ``openai``) picks one explicitly.
"""

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel


if TYPE_CHECKING:
    from collections.abc import Mapping


TOOL_ITEMS_HEADER = "x-agentpool-tool-items"

type ToolItemStyle = Literal["agentpool", "openai"]
type ToolCallStatus = Literal["in_progress", "completed", "failed"]

OPENAI_SERVER_LABEL = "agentpool"
"""``server_label`` of the ``mcp_call`` items of OpenAI clients."""


class AgentToolCall(BaseModel):
    """A call of one of the agent's own tools: ``agentpool:tool_call``."""

    type: Literal["agentpool:tool_call"] = "agentpool:tool_call"
    id: str
    """The tool call's id."""
    status: ToolCallStatus
    name: str
    """The tool's name."""
    arguments: str
    """The arguments, as JSON."""
    output: str | None = None
    """The result (once completed)."""
    error: str | None = None
    """Why it failed (once failed)."""


class OpenAIMcpCall(BaseModel):
    """The same call as OpenAI's ``mcp_call`` item, for clients built for OpenAI's API."""

    type: Literal["mcp_call"] = "mcp_call"
    id: str
    status: ToolCallStatus
    name: str
    arguments: str
    server_label: str = OPENAI_SERVER_LABEL
    output: str | None = None
    error: str | None = None


def tool_item_style(headers: Mapping[str, str]) -> ToolItemStyle:
    """The tool item form a client gets: the header's, else by client (see module doc)."""
    match headers.get(TOOL_ITEMS_HEADER, "").strip().lower():
        case "openai":
            return "openai"
        case "agentpool":
            return "agentpool"
        case _:
            openai_sdk = any(name.lower().startswith("x-stainless-") for name in headers)
            return "openai" if openai_sdk else "agentpool"


def tool_call_item(
    style: ToolItemStyle,
    *,
    call_id: str,
    status: ToolCallStatus,
    name: str,
    arguments: str,
    output: str | None = None,
    error: str | None = None,
) -> AgentToolCall | OpenAIMcpCall:
    """The item of a tool call in ``style``."""
    match style:
        case "agentpool":
            return AgentToolCall(
                id=call_id,
                status=status,
                name=name,
                arguments=arguments,
                output=output,
                error=error,
            )
        case "openai":
            return OpenAIMcpCall(
                id=call_id,
                status=status,
                name=name,
                arguments=arguments,
                output=output,
                error=error,
            )


def dump(value: Any) -> Any:
    """The wire form of ``value``: fields that are None by default are left out.

    Open Responses requires some fields that may be null (a response's ``error``,
    ``usage``, ...): those are passed explicitly, so they stay. Optional fields (a
    message's ``phase``, ``logprobs``) are left out unless given.
    """
    match value:
        case BaseModel():
            fields = type(value).model_fields
            result: dict[str, Any] = {}
            for name, field_value in value:
                if field_value is None and name not in value.model_fields_set:
                    continue
                info = fields.get(name)  # None: a property the model allows without knowing it
                key = (info.serialization_alias or info.alias or name) if info else name
                result[key] = dump(field_value)
            return result
        case list() | tuple():
            return [dump(item) for item in value]
        case dict():
            return {key: dump(item) for key, item in value.items()}
        case _:
            return value
