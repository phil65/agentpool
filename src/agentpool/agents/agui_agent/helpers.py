"""AG-UI agent helpers."""

from dataclasses import replace
from typing import TYPE_CHECKING, Any, assert_never
from uuid import uuid4

from pydantic_core import to_json

from agentpool.agents.agui_agent.translator import parse_arguments
from agentpool.log import get_logger
from agentpool.tools.base import ToolResult
from agentpool.tools.decisions import Approve, Deny


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from ag_ui.core import ToolCall, ToolMessage
    import httpx2

    from agentpool.agents.context import AgentContext
    from agentpool.mcp_server.tool_bridge import ToolManagerBridge
    from agentpool.tools import Tool
    from agentpool_config.nodes import ToolConfirmationMode


logger = get_logger(__name__)


async def _should_confirm_tool(tool: Tool, confirmation_mode: ToolConfirmationMode) -> bool:
    """Determine if a tool requires confirmation based on mode.

    Args:
        tool: The tool to check
        confirmation_mode: Current confirmation mode

    Returns:
        True if confirmation is required
    """
    if tool.source == "client":
        return False
    match confirmation_mode:
        case "never":
            return False
        case "always":
            return True
        case "per_tool":  # "per_tool" mode - check tool's requires_confirmation attribute
            return tool.requires_confirmation
        case _ as unreachable:
            assert_never(unreachable)


async def execute_tool_call(
    tool: Tool,
    call: ToolCall,
    context: AgentContext[Any],
    bridge: ToolManagerBridge,
    *,
    confirmation_mode: ToolConfirmationMode = "never",
) -> ToolMessage:
    """Run a tool call of the remote agent here, and return its result for the agent.

    The arguments are the remote model's: they are checked against the tool's schema first.

    Args:
        tool: The tool to run
        call: The call
        context: Context of the turn
        bridge: Runs the tool with its context and the agent's hooks
        confirmation_mode: Which calls the user is asked about
    """
    from ag_ui.core import ToolMessage as AGUIToolMessage

    def failed(reason: str, error: str) -> ToolMessage:
        return AGUIToolMessage(
            id=str(uuid4()), tool_call_id=call.id, content=reason, error=error or reason
        )

    if (args := parse_arguments(call)) is None:
        reason = f"The arguments are no JSON object: {call.function.arguments}"
        return failed(reason, "Invalid arguments")
    if (problem := _schema_violation(tool, args)) is not None:
        return failed(f"The arguments don't match the tool's schema: {problem}", problem)
    context = replace(context, tool_call_id=call.id, tool_name=tool.name, tool_input=args)
    # Ask the user if the mode says so: a denial is the call's result, told to the model
    if await _should_confirm_tool(tool, confirmation_mode):
        match await context.decide_tool(tool.description or ""):
            case Approve(args=edited):
                args = edited if edited is not None else args
            case Deny(stop=stop) as denial:
                logger.info("Tool call denied by the user", tool=tool.name, stop=stop)
                if stop:
                    context.stop_turn()
                return AGUIToolMessage(
                    id=str(uuid4()),
                    tool_call_id=call.id,
                    content=denial.reason(tool.name),
                    error="Turn stopped by the user" if stop else None,
                )

    logger.info("Executing tool", tool=tool.name, args=args)
    try:
        result = await bridge.invoke_tool_with_context(tool, context, dict(args))
    except Exception as e:
        logger.exception("Tool execution failed", tool=tool.name)
        return failed(f"Error executing tool: {e}", str(e) or type(e).__name__)
    return AGUIToolMessage(id=str(uuid4()), tool_call_id=call.id, content=_result_text(result))


def _schema_violation(tool: Tool, args: dict[str, Any]) -> str | None:
    """What is wrong with ``args`` according to the tool's schema (None: nothing)."""
    import jsonschema

    try:
        jsonschema.validate(args, dict(tool.schema["function"]["parameters"]))
    except jsonschema.ValidationError as e:
        return e.message
    except jsonschema.SchemaError:  # A schema we can't check against
        return None
    return None


def _result_text(result: Any) -> str:
    """A tool's result as the text the model gets (JSON for data)."""
    if isinstance(result, ToolResult):
        result = result.content
    if isinstance(result, str):
        return result
    return to_json(result, fallback=str).decode()


async def sse_data(response: httpx2.Response) -> AsyncIterator[str]:
    """The ``data`` of each server-sent event of a response.

    Lines may end in LF, CRLF or CR (as the SSE spec allows); an event is its ``data``
    lines up to a blank line (or the end of the stream). Comments and other fields are
    ignored.
    """
    data: list[str] = []
    async for line in _sse_lines(response.aiter_text()):
        if not line:  # Blank line: the event is complete
            if data:
                yield "\n".join(data)
                data.clear()
            continue
        field, _, value = line.partition(":")
        if field == "data":
            data.append(value.removeprefix(" "))
    if data:  # A last event without a blank line
        yield "\n".join(data)


async def _sse_lines(chunks: AsyncIterator[str]) -> AsyncIterator[str]:
    """The lines of an SSE stream, ended by LF, CRLF or CR (also across chunks)."""
    buffer = ""
    async for chunk in chunks:
        buffer += chunk
        while (end := _line_end(buffer)) is not None:
            line, buffer = buffer[:end], buffer[end:]
            buffer = buffer[2:] if buffer.startswith("\r\n") else buffer[1:]
            yield line
    if buffer:
        yield buffer.removesuffix("\r")


def _line_end(buffer: str) -> int | None:
    """Where the first complete line of ``buffer`` ends (None: no complete line yet).

    A CR at the very end may be the first half of a CRLF: it waits for the next chunk.
    """
    for index, char in enumerate(buffer):
        if char == "\n" or (char == "\r" and index + 1 < len(buffer)):
            return index
    return None
