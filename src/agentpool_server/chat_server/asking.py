"""Tool approvals and questions of a chat's turn, asked in the chat and answered there.

The question goes to the chat as a message; the next message of an admitted sender in
that chat answers it (instead of starting a turn). No answer within the server's
``approval_timeout``: a tool call is denied, a question declined.
"""

import json
from typing import TYPE_CHECKING, Any

from mcp import types

from agentpool.tools.decisions import Approve, Deny, offers_whole_tool
from agentpool.ui.base import InputProvider


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from pydantic import BaseModel

    from agentpool.agents.context import AgentContext
    from agentpool.messaging.context import NodeContext
    from agentpool.tools.decisions import ToolDecision


type Ask = Callable[[str], Awaitable[str | None]]
"""Send a question to the chat and wait for its answer (None: none in time)."""

MAX_ARGS_CHARS = 1500
YES = frozenset({"y", "yes", "ok", "allow", "approve", "sure", "go", "ja"})
ALWAYS = frozenset({"always"})
NO = frozenset({"n", "no", "deny", "nope", "nein"})
STOP = frozenset({"stop", "cancel", "abort"})
SKIP = frozenset({"skip", "-"})


def _first_word(answer: str) -> tuple[str, str]:
    """The answer's first word (lowercase, without punctuation) and the rest."""
    head, rest = [*answer.split(None, 1), "", ""][:2]
    word = head.strip(".,;:!").lower()
    return word, rest.strip(" \r\n,;:-")


def _first_line(answer: str) -> str:
    """The answer without what an email has below it (greetings, a name)."""
    return next(iter(answer.strip().splitlines()), "").strip()


def confirmation_question(context: AgentContext[Any], tool_description: str = "") -> str:
    """The chat message asking whether to run a tool call."""
    args = json.dumps(context.tool_input, indent=2, ensure_ascii=False, default=str)
    if len(args) > MAX_ARGS_CHARS:
        args = args[:MAX_ARGS_CHARS] + "\n…"
    lines = [f"The agent wants to run `{context.tool_name or 'a tool'}`."]
    if tool_description:
        lines.append(tool_description)
    lines += [f"```json\n{args}\n```", "Reply **yes** to allow it"]
    if offers_whole_tool(context.rules, once_only=context.once_only):
        lines.append("**always** to allow this tool for the rest of the conversation")
    lines += [
        f"**rule {i}** to {rule.label[0].lower()}{rule.label[1:]}"
        for i, rule in enumerate(context.rules, 1)
    ]
    lines += [
        "**no** (optionally with what to do instead) to deny it",
        "**stop** to deny it and end the turn.",
    ]
    return "\n".join(lines)


def parse_decision(answer: str | None, context: AgentContext[Any]) -> ToolDecision:  # noqa: PLR0911
    """The decision an answer to :func:`confirmation_question` means.

    Anything that is no approval denies the call; free text is passed on as the reason.
    """
    if answer is None:
        return Deny(message="No answer in time")
    word, rest = _first_word(answer)
    if word in YES:
        return Approve()
    if word in ALWAYS and offers_whole_tool(context.rules, once_only=context.once_only):
        return Approve(scope="session")
    number = _first_line(rest)
    if word == "rule" and number.isdecimal() and 1 <= int(number) <= len(context.rules):
        return Approve(rule=context.rules[int(number) - 1])
    if word in STOP:
        return Deny(stop=True)
    if word in NO:
        return Deny(message=rest or None)
    return Deny(message=answer.strip())


def _coerce(answer: str, spec: dict[str, Any]) -> object:  # noqa: PLR0911
    """``answer`` as the JSON schema type ``spec`` asks for.

    Raises:
        ValueError: The answer doesn't fit
    """
    if spec.get("enum") or spec.get("type") in {"integer", "number"}:
        answer = _first_line(answer)
    if options := spec.get("enum"):
        names = spec.get("enumNames") or options
        by_text = {str(o).lower(): o for o in options} | {
            str(n).lower(): o for n, o in zip(names, options, strict=False)
        }
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        if (choice := by_text.get(answer.lower())) is not None:
            return choice
        msg = f"pick one of: {', '.join(map(str, names))}"
        raise ValueError(msg)
    match spec.get("type"):
        case "boolean":
            word, _ = _first_word(answer)
            if word in YES or word == "true":
                return True
            if word in NO or word == "false":
                return False
            msg = "answer yes or no"
            raise ValueError(msg)
        case "integer":
            return int(answer)
        case "number":
            return float(answer)
        case _:
            return answer


def _field_question(name: str, spec: dict[str, Any], *, required: bool) -> str:
    title = spec.get("title") or name
    lines = [f"**{title}**" + ("" if required else " (optional: **skip** to leave it out)")]
    if description := spec.get("description"):
        lines.append(description)
    if options := spec.get("enum"):
        names = spec.get("enumNames") or options
        lines += [f"{i}. {n}" for i, n in enumerate(names, 1)]
    return "\n".join(lines)


async def ask_form(ask: Ask, message: str, schema: dict[str, Any]) -> types.ElicitResult:
    """Ask the fields of a form one by one ("cancel" cancels, no answer declines)."""
    properties: dict[str, Any] = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    content: dict[str, Any] = {}
    intro = f"{message}\n\n(Reply **cancel** to cancel.)"
    for index, (name, spec) in enumerate(properties.items()):
        question = _field_question(name, spec, required=name in required)
        if index == 0:
            question = f"{intro}\n\n{question}"
        while True:
            answer = await ask(question)
            if answer is None:
                return types.ElicitResult(action="decline")
            word, _ = _first_word(answer)
            if word in STOP:
                return types.ElicitResult(action="cancel")
            if word in SKIP and name not in required:
                break
            try:
                content[name] = _coerce(answer.strip(), spec)
            except ValueError as e:
                again = _field_question(name, spec, required=name in required)
                question = f"That doesn't fit ({e}). {again}"
            else:
                break
    if not properties:  # Nothing to fill in: a confirmation
        answer = await ask(f"{message}\n\nReply **yes** or **no**.")
        word = _first_word(answer)[0] if answer is not None else ""
        if word in YES:
            return types.ElicitResult(action="accept", content={})
        return types.ElicitResult(action="cancel" if word in STOP else "decline")
    return types.ElicitResult(action="accept", content=content)


class ChatInputProvider(InputProvider):
    """Asks the people in one chat (tool approvals, MCP elicitations, questions)."""

    def __init__(self, ask: Ask) -> None:
        self._ask = ask

    async def get_tool_confirmation(
        self,
        context: AgentContext[Any],
        tool_description: str = "",
    ) -> ToolDecision:
        answer = await self._ask(confirmation_question(context, tool_description))
        return parse_decision(answer, context)

    async def get_elicitation(
        self,
        params: types.ElicitRequestParams,
        *,
        tool_call_id: str | None = None,
    ) -> types.ElicitResult | types.ErrorData:
        match params:
            case types.ElicitRequestURLParams(message=message, url=url):
                question = f"{message}\n\n{url}\n\nReply **done** once finished, or **no**."
                answer = await self._ask(question)
                word = _first_word(answer)[0] if answer is not None else ""
                if word in {"done", "ok", "yes", "y"}:
                    return types.ElicitResult(action="accept")
                return types.ElicitResult(action="cancel" if word in STOP else "decline")
            case types.ElicitRequestFormParams(message=message, requested_schema=schema):
                return await ask_form(self._ask, message, dict(schema))

    async def get_text_input(self, context: NodeContext[Any], prompt: str) -> str:
        return await self._ask(prompt) or ""

    async def get_structured_input(
        self,
        context: NodeContext[Any],
        prompt: str,
        output_type: type[BaseModel],
    ) -> BaseModel:
        result = await ask_form(self._ask, prompt, output_type.model_json_schema())
        if result.action != "accept":
            msg = f"The user did not provide {output_type.__name__}"
            raise ValueError(msg)
        return output_type.model_validate(result.content or {})
