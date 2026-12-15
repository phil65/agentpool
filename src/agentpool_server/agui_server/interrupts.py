"""Asks the application's user: a turn's questions as AG-UI interrupts.

The protocol has no channel back to a running run. So when an agent asks (to approve a tool
call, for input), the run ends saying what it waits for, and the client's next run brings
the answers (https://docs.ag-ui.com/spec/1.0/basic/patterns/interrupt-resume). The turn
waits meanwhile.
"""

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, override
from uuid import uuid4

from ag_ui.core import Interrupt
from mcp import types
from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic.alias_generators import to_camel

from agentpool.agents.agui_agent.interrupts import SERVER_TOOL_METADATA, abandoned
from agentpool.log import get_logger
from agentpool.tools.decisions import Approve, DecisionScope, Deny
from agentpool.ui.base import InputProvider


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ag_ui.core import ResumeEntry

    from agentpool.agents.context import AgentContext
    from agentpool.messaging.context import NodeContext
    from agentpool.tools.decisions import PermissionRule, ToolDecision


logger = get_logger(__name__)


class ResumeError(ValueError):
    """Answers that don't fit the questions a run stopped for."""


class _Approval(BaseModel):
    """The answer to an approval (the shape the protocol recommends, and a scope)."""

    model_config = ConfigDict(alias_generator=to_camel, strict=True)

    approved: bool
    edited_args: dict[str, Any] | None = None
    reason: str | None = None
    scope: DecisionScope = "once"
    rule: str | None = None


_APPROVAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "approved": {"type": "boolean"},
        "editedArgs": {
            "type": "object",
            "description": "Full replacement of the tool args. Not merged.",
        },
        "reason": {"type": "string", "description": "Why not, or what to do instead."},
        "scope": {
            "type": "string",
            "enum": ["once", "session"],
            "description": "This call, or every call of the tool in this conversation.",
        },
    },
    "required": ["approved"],
}
_CONSENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"approved": {"type": "boolean"}},
    "required": ["approved"],
}
_TEXT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"value": {"type": "string", "title": "Answer"}},
    "required": ["value"],
}


def _approval_schema(rules: dict[str, PermissionRule]) -> dict[str, Any]:
    """The shape of an approval's answer, with the proposed rules (by id) to pick from."""
    if not rules:
        return _APPROVAL_SCHEMA
    rule = {
        "type": "string",
        "oneOf": [{"const": rule_id, "title": rule.label} for rule_id, rule in rules.items()],
        "description": "A rule to apply from now on, with the approval.",
    }
    return {**_APPROVAL_SCHEMA, "properties": {**_APPROVAL_SCHEMA["properties"], "rule": rule}}


@dataclass
class _Question:
    """A question of the turn, waiting for the client's answer."""

    interrupt: Interrupt
    tool_call_id: str | None
    """The call the question is about (the client may know it by another id)."""
    tool_name: str
    tool_input: dict[str, Any]
    is_approval: bool
    """Whether the answer has to be a yes or no (nothing else counts as a yes)."""
    answer: asyncio.Future[ResumeEntry] = field(repr=False)


class InterruptInputProvider(InputProvider):
    """Asks what a turn wants to know through the interrupts of its runs."""

    def __init__(self, timeout: float) -> None:
        """Ask for a turn.

        Args:
            timeout: Seconds the turn waits for answers (what interrupts say about it)
        """
        self.timeout = timeout
        self.pending: dict[str, _Question] = {}
        """The questions waiting for an answer, by interrupt id."""
        self._on_waiting: Callable[[], None] | None = None
        self._closed = False

    def close(self) -> None:
        """Stop asking: the turn is over, and no run brings answers anymore.

        Work that outlives it (a background task) gets no approval and no input.
        """
        self._closed = True
        self.resolve([abandoned(interrupt_id) for interrupt_id in self.pending])

    def bind(self, on_waiting: Callable[[], None]) -> None:
        """Call ``on_waiting`` when a question starts waiting."""
        self._on_waiting = on_waiting

    def interrupts(self) -> list[Interrupt]:
        """The questions a run that ends now stops for."""
        expires_at = datetime.now(UTC) + timedelta(seconds=self.timeout)
        for question in self.pending.values():
            question.interrupt.expires_at = expires_at.isoformat()
        return [question.interrupt for question in self.pending.values()]

    def check(self, entries: Sequence[ResumeEntry]) -> None:
        """Check that ``entries`` answer every question.

        Raises:
            ResumeError: A question without an answer or with several, or an answer it
                can't be
        """
        answers = {entry.interrupt_id: entry for entry in entries}
        if len(answers) < len(entries):
            raise ResumeError("Several answers (resume) to the same interrupt")
        if missing := self.pending.keys() - answers.keys():
            msg = f"The run waits for answers (resume) to: {', '.join(sorted(missing))}"
            raise ResumeError(msg)
        for interrupt_id, question in self.pending.items():
            entry = answers[interrupt_id]
            if entry.status == "resolved" and question.is_approval:
                _approval(entry)

    def resolve(self, entries: Sequence[ResumeEntry]) -> None:
        """Hand the client's answers (after ``check``) to the questions waiting for them."""
        for entry in entries:
            if (question := self.pending.get(entry.interrupt_id)) is None:
                logger.warning("An answer to an unknown interrupt", interrupt=entry.interrupt_id)
            elif not question.answer.done():
                question.answer.set_result(entry)

    async def _ask(
        self,
        reason: str,
        message: str,
        *,
        schema: dict[str, Any] | None,
        is_approval: bool = False,
        tool_call_id: str | None = None,
        tool_name: str = "",
        tool_input: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ResumeEntry:
        if self._closed:
            logger.info("Nobody to ask: the AG-UI turn is over", question=message)
            return abandoned("")
        interrupt = Interrupt(
            id=str(uuid4()),
            reason=reason,
            message=message,
            tool_call_id=tool_call_id,
            response_schema=schema,
            metadata=metadata,
        )
        answer: asyncio.Future[ResumeEntry] = asyncio.get_running_loop().create_future()
        question = _Question(
            interrupt, tool_call_id, tool_name, tool_input or {}, is_approval, answer
        )
        self.pending[interrupt.id] = question
        if self._on_waiting is not None:
            self._on_waiting()
        try:
            return await answer
        finally:
            del self.pending[interrupt.id]

    async def _ask_form(
        self, message: str, schema: dict[str, Any], tool_call_id: str | None = None
    ) -> Any:
        """The answer to a form (None: the user gave none)."""
        entry = await self._ask("input_required", message, schema=schema, tool_call_id=tool_call_id)
        return entry.payload if entry.status == "resolved" else None

    @override
    async def get_tool_confirmation(
        self, context: AgentContext[Any], tool_description: str = ""
    ) -> ToolDecision:
        name = context.tool_name or "unknown"
        detail = f"\n{tool_description}" if tool_description else ""
        rules = {f"rule_{index}": rule for index, rule in enumerate(context.rules)}
        entry = await self._ask(
            # An approval with its call is what clients know how to show
            "tool_call" if context.tool_call_id else "confirmation",
            f"Allow the agent to run {name!r}?{detail}",
            schema=_approval_schema(rules),
            is_approval=True,
            tool_call_id=context.tool_call_id or None,
            tool_name=name,
            tool_input=context.tool_input,
            metadata=SERVER_TOOL_METADATA,
        )
        if entry.status == "cancelled":
            return Deny()
        approval = _approval(entry)
        if approval.approved:
            rule = rules.get(approval.rule) if approval.rule is not None else None
            if rule is None and approval.rule is not None:  # Approved, but only this call
                logger.warning("An approval names an unknown rule", rule=approval.rule)
            scope = "once" if rule is not None else approval.scope  # The rule instead
            return Approve(args=approval.edited_args, scope=scope, rule=rule)
        return Deny(message=approval.reason, scope=approval.scope)

    @override
    async def get_elicitation(
        self, params: types.ElicitRequestParams, *, tool_call_id: str | None = None
    ) -> types.ElicitResult | types.ErrorData:
        match params:
            case types.ElicitRequestURLParams(message=message, url=url):
                entry = await self._ask(
                    "agentpool:open_url",
                    f"{message}\n{url}",
                    schema=_CONSENT_SCHEMA,
                    is_approval=True,
                    tool_call_id=tool_call_id,
                    metadata={"url": url},
                )
                if entry.status == "cancelled":
                    return types.ElicitResult(action="cancel")
                approved = _approval(entry).approved
                return types.ElicitResult(action="accept" if approved else "decline")
            case types.ElicitRequestFormParams(message=message, requested_schema=schema):
                match await self._ask_form(message, schema, tool_call_id):
                    case dict() as content:
                        return types.ElicitResult(action="accept", content=content)
                    case _:
                        return types.ElicitResult(action="cancel")

    @override
    async def get_text_input(self, context: NodeContext[Any], prompt: str) -> str:
        match await self._ask_form(prompt, _TEXT_SCHEMA):
            case {"value": str(value)} | str(value):
                return value
            case _:
                return ""

    @override
    async def get_structured_input(
        self, context: NodeContext[Any], prompt: str, output_type: type[BaseModel]
    ) -> BaseModel:
        answer = await self._ask_form(prompt, output_type.model_json_schema())
        if answer is None:
            msg = f"The user did not provide {output_type.__name__}"
            raise ValueError(msg)
        return output_type.model_validate(answer)


def _approval(entry: ResumeEntry) -> _Approval:
    """The approval in ``entry``.

    Raises:
        ResumeError: It holds none (nothing is approved by guessing)
    """
    if isinstance(entry.payload, bool):
        return _Approval(approved=entry.payload)
    try:
        return _Approval.model_validate(entry.payload)
    except ValidationError as e:
        detail = "; ".join(error["msg"] for error in e.errors(include_url=False))
        msg = f"The answer to {entry.interrupt_id!r} is no approval: {detail}"
        raise ResumeError(msg) from e
