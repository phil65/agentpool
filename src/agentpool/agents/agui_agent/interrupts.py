"""Answers the questions AG-UI runs stop for (interrupts).

A run that needs an approval or input ends and names what it waits for; the next run
brings the answers (https://docs.ag-ui.com/spec/1.0/basic/patterns/interrupt-resume). We
ask through the agent's input provider, like any other agent does: an interrupt about a
tool call is a tool confirmation, everything else an elicitation.
"""

from dataclasses import replace
from datetime import UTC, datetime
import json
from typing import TYPE_CHECKING, Any

from mcp.types import ElicitRequestFormParams, ElicitResult

from agentpool.agents.agui_agent.translator import parse_arguments
from agentpool.log import get_logger
from agentpool.tools.decisions import Approve, Deny


if TYPE_CHECKING:
    from ag_ui.core import Interrupt, ResumeEntry

    from agentpool.agents.agui_agent.thread import Thread
    from agentpool.agents.context import AgentContext


logger = get_logger(__name__)

SERVER_TOOL_METADATA = {"ag-ui:tool-execution": "server"}
"""Marks an approval of a tool the producer runs: the client must not answer the call."""

_VALUE = "value"
"""The form field of an answer that is no object (forms ask for objects only)."""


def abandoned(interrupt_id: str) -> ResumeEntry:
    """The answer to an interrupt nobody answers."""
    from ag_ui.core import ResumeEntry

    return ResumeEntry(interrupt_id=interrupt_id, status="cancelled")


async def answer_interrupt(
    interrupt: Interrupt, context: AgentContext[Any], thread: Thread
) -> ResumeEntry | None:
    """Ask the user what ``interrupt`` wants to know (None: the user stopped the turn)."""
    if _expired(interrupt):
        logger.info("An AG-UI interrupt has expired", interrupt=interrupt.id)
        return abandoned(interrupt.id)
    if _is_approval(interrupt):
        entry = await _decide(interrupt, context, thread)
    else:
        entry = await _elicit(interrupt, context)
    if entry is not None and _expired(interrupt):  # An expired one can't be answered anymore
        return abandoned(interrupt.id)
    return entry


def _expired(interrupt: Interrupt) -> bool:
    if interrupt.expires_at is None:
        return False
    try:
        expires_at = datetime.fromisoformat(interrupt.expires_at)
    except ValueError:  # The protocol fixes no format: one we can't read doesn't expire
        return False
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    return expires_at <= datetime.now(UTC)


def _properties(schema: dict[str, Any] | None) -> dict[str, Any]:
    properties = (schema or {}).get("properties")
    return properties if isinstance(properties, dict) else {}


def _is_approval(interrupt: Interrupt) -> bool:
    """Whether the interrupt asks for a yes or no."""
    schema = interrupt.response_schema
    if schema is None:
        return interrupt.tool_call_id is not None or interrupt.reason == "confirmation"
    return "approved" in _properties(schema) or schema.get("type") == "boolean"


async def _decide(
    interrupt: Interrupt, context: AgentContext[Any], thread: Thread
) -> ResumeEntry | None:
    """Ask for an approval, as for any tool call."""
    from ag_ui.core import ResumeEntry

    call = thread.tool_call(interrupt.tool_call_id) if interrupt.tool_call_id else None
    call_context = replace(
        context,
        tool_call_id=interrupt.tool_call_id,
        tool_name=call.function.name if call is not None else interrupt.reason,
        tool_input=(parse_arguments(call) or {}) if call is not None else {},
    )
    decision = await call_context.decide_tool(interrupt.message or "")
    schema = interrupt.response_schema
    if schema is not None and schema.get("type") == "boolean":
        match decision:
            case Deny(stop=True):
                return None
            case _:
                approved = isinstance(decision, Approve)
                return ResumeEntry(interrupt_id=interrupt.id, status="resolved", payload=approved)
    fields = _properties(schema)
    payload: dict[str, Any]
    match decision:
        case Deny(stop=True):
            return None
        case Approve(args=None):
            payload = {"approved": True}
        case Approve(args=args) if "editedArgs" in fields:
            payload = {"approved": True, "editedArgs": args}
        case Approve(args=args):  # The agent takes no edits: don't run what wasn't approved
            edited = json.dumps(args, ensure_ascii=False, default=str)
            payload = {"approved": False, "reason": f"Use these arguments instead: {edited}"}
        case Deny(message=str(message)) if message:
            payload = {"approved": False, "reason": message}
        case _:
            payload = {"approved": False}
    if schema is not None and schema.get("additionalProperties") is False:
        payload = {key: value for key, value in payload.items() if key in fields}
    return ResumeEntry(interrupt_id=interrupt.id, status="resolved", payload=payload)


async def _elicit(interrupt: Interrupt, context: AgentContext[Any]) -> ResumeEntry:
    """Ask for input of the shape the interrupt describes (a text if it doesn't)."""
    from ag_ui.core import ResumeEntry

    schema = interrupt.response_schema or {"type": "string"}
    is_object = schema.get("type", "object") == "object"
    form = (
        schema
        if is_object
        else {"type": "object", "properties": {_VALUE: schema}, "required": [_VALUE]}
    )
    message = interrupt.message or interrupt.reason
    params = ElicitRequestFormParams(message=message, requested_schema=form)
    asking = replace(context, tool_call_id=interrupt.tool_call_id)
    match await asking.handle_elicitation(params):
        case ElicitResult(action="accept", content=content):
            answer = content or {}
            payload: Any = answer if is_object else answer.get(_VALUE)
            return ResumeEntry(interrupt_id=interrupt.id, status="resolved", payload=payload)
        case _:
            return abandoned(interrupt.id)
