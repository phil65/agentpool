"""What a turn asks the user: to approve a tool call, or to answer questions.

Both are part of the chat's state (a tool call that waits for confirmation, an input request),
so every client sees them, any may answer, and the first answer counts. An action that answers
is applied to the chat first, then handed to the agent, which waits here.
"""

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, assert_never
from uuid import uuid4

from mcp import types

from agentpool.log import get_logger
from agentpool.tools.decisions import Approve, Deny, offers_whole_tool, whole_tool_label
from agentpool.ui.base import InputProvider
from agentpool.ui.elicitation import allows_custom_answer, enum_options
from agentpool_server.ahp_server.models import (
    ChatInputAnswered,
    ChatInputBooleanAnswerValue,
    ChatInputBooleanQuestion,
    ChatInputMultiSelectQuestion,
    ChatInputNumberAnswerValue,
    ChatInputNumberQuestion,
    ChatInputOption,
    ChatInputRequest,
    ChatInputRequestedAction,
    ChatInputSelectedAnswerValue,
    ChatInputSelectedManyAnswerValue,
    ChatInputSingleSelectQuestion,
    ChatInputTextAnswerValue,
    ChatInputTextQuestion,
    ChatToolCallApprovedAction,
    ChatToolCallDeniedAction,
    ConfirmationOption,
    StringOrMarkdownVariant2,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from pydantic import BaseModel

    from agentpool.agents.context import AgentContext
    from agentpool.messaging.context import NodeContext
    from agentpool.tools.decisions import ToolDecision
    from agentpool_server.ahp_server.models import (
        ChatInputAnswer,
        ChatInputAnswerValue,
        ChatInputQuestion,
        ChatInputResponseKind,
        ConfirmationOptionKind,
        StringOrMarkdown,
    )
    from agentpool_server.ahp_server.turn import TurnConverter


logger = get_logger(__name__)

type Confirmation = ChatToolCallApprovedAction | ChatToolCallDeniedAction


@dataclass(frozen=True, slots=True)
class InputAnswer:
    """How a client completed an input request."""

    response: ChatInputResponseKind
    values: dict[str, Any]
    """The submitted answers, by question."""


class DismissedError(Exception):
    """The user didn't answer: the question was dismissed, or the turn stopped."""


# --- tool calls ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Choice:
    """An option of a confirmation, and the decision it stands for."""

    option: ConfirmationOption
    decision: ToolDecision


def _choices(context: AgentContext[Any]) -> dict[str, _Choice]:
    """What the user can decide on a tool call; the labels say how much an option covers."""
    choices: dict[str, _Choice] = {}

    def offer(
        option_id: str, label: str, kind: ConfirmationOptionKind, decision: ToolDecision
    ) -> None:
        option = ConfirmationOption(id=option_id, label=label, kind=kind)
        choices[option_id] = _Choice(option, decision)

    tool = context.tool_name or "unknown"
    offer("allow_once", "Allow once", "approve", Approve())
    for index, rule in enumerate(context.rules):
        offer(f"rule_{index}", rule.label, "approve", Approve(rule=rule))
    if offers_whole_tool(context.rules, once_only=context.once_only):
        offer("allow_session", whole_tool_label(tool), "approve", Approve(scope="session"))
    offer("deny_once", "Deny once", "deny", Deny())
    label = f"Deny every `{tool}` call for this session"
    offer("deny_session", label, "deny", Deny(scope="session"))
    return choices


def _plain(text: StringOrMarkdown | None) -> str | None:
    return text.markdown if isinstance(text, StringOrMarkdownVariant2) else text


def _decision(action: Confirmation, choices: Mapping[str, _Choice]) -> ToolDecision:
    """The decision of a client's action: the option picked, else a plain yes or no."""
    choice = choices.get(action.selected_option_id or "")
    match action:
        case ChatToolCallApprovedAction():
            return choice.decision if choice is not None else Approve()
        case ChatToolCallDeniedAction():
            suggestion = action.user_suggestion
            word = suggestion.text if suggestion is not None else _plain(action.reason_message)
            scope = choice.decision.scope if choice is not None else "once"
            return Deny(scope=scope, message=word)
        case _ as unreachable:
            assert_never(unreachable)


# --- questions -----------------------------------------------------------------------------


def _choice_options(schema: dict[str, Any]) -> list[ChatInputOption] | None:
    if (options := enum_options(schema)) is None:
        return None
    return [
        ChatInputOption(id=o.value, label=o.title, description=o.description or None)
        for o in options
    ]


def to_question(key: str, schema: dict[str, Any], *, required: bool) -> ChatInputQuestion | None:
    """A property of an elicitation's schema as a question (None: AHP has none for it)."""
    title = schema.get("title")
    base: dict[str, Any] = {
        "id": key,
        "title": title,
        "message": schema.get("description") or title or key,
        "required": required,
    }
    default = schema.get("default")
    options = _choice_options(schema)
    custom = allows_custom_answer(schema) or None
    match schema.get("type", "string"):
        case "array" if options is not None:
            return ChatInputMultiSelectQuestion(
                **base,
                options=options,
                allow_freeform_input=custom,
                min=schema.get("minItems"),
                max=schema.get("maxItems"),
            )
        case "string" if options is not None:
            if default is not None:
                options = [
                    o.model_copy(update={"recommended": True}) if o.id == default else o
                    for o in options
                ]
            return ChatInputSingleSelectQuestion(
                **base, options=options, allow_freeform_input=custom
            )
        case "string":
            return ChatInputTextQuestion(
                **base,
                format=schema.get("format"),
                min=schema.get("minLength"),
                max=schema.get("maxLength"),
                default_value=default,
            )
        case "number" | "integer" as kind:
            return ChatInputNumberQuestion(
                **base,
                kind=kind,
                min=schema.get("minimum"),
                max=schema.get("maximum"),
                default_value=default,
            )
        case "boolean":
            return ChatInputBooleanQuestion(**base, default_value=default)
        case _:
            return None


def to_questions(schema: dict[str, Any]) -> list[ChatInputQuestion] | None:
    """The questions of a form (an object schema), None if AHP can't ask one of them."""
    required = schema.get("required", [])
    questions: list[ChatInputQuestion] = []
    for key, prop in schema.get("properties", {}).items():
        if (question := to_question(key, prop, required=key in required)) is None:
            return None
        questions.append(question)
    return questions or None


def _value(answer: ChatInputAnswerValue) -> str | float | bool | list[str]:
    match answer:
        case ChatInputSelectedAnswerValue(value=value, freeform_values=own):
            return own[0] if own and not value else value
        case ChatInputSelectedManyAnswerValue(value=values, freeform_values=own):
            return [*values, *(own or [])]
        case ChatInputNumberAnswerValue(value=number):
            return int(number) if number.is_integer() else number
        case ChatInputTextAnswerValue(value=text):
            return text
        case ChatInputBooleanAnswerValue(value=on):
            return on
        case _ as unreachable:
            assert_never(unreachable)


def submitted(answers: Mapping[str, ChatInputAnswer] | None) -> dict[str, Any]:
    """The values the user gave (drafts and skipped questions are none)."""
    return {
        key: _value(answer.value)
        for key, answer in (answers or {}).items()
        if isinstance(answer, ChatInputAnswered) and answer.state == "submitted"
    }


_EXPECTED: dict[str, type[BaseModel]] = {
    "text": ChatInputTextAnswerValue,
    "number": ChatInputNumberAnswerValue,
    "integer": ChatInputNumberAnswerValue,
    "boolean": ChatInputBooleanAnswerValue,
    "single-select": ChatInputSelectedAnswerValue,
    "multi-select": ChatInputSelectedManyAnswerValue,
}
"""The kind of value that answers each kind of question."""


def problem_with(
    request: ChatInputRequest, answers: Mapping[str, ChatInputAnswer] | None
) -> str | None:
    """Why ``answers`` can't be accepted for a request (None: they can)."""
    given = {**(request.answers or {}), **(answers or {})}
    for question in request.questions or []:
        answer = given.get(question.id)
        if not isinstance(answer, ChatInputAnswered) or answer.state != "submitted":
            if question.required:
                return f"Question {question.id!r} needs an answer"
            continue
        if not isinstance(answer.value, _EXPECTED[question.kind]):
            return f"Question {question.id!r} takes no {answer.value.kind!r} answer"
        value = _value(answer.value)
        match question:
            case ChatInputNumberQuestion(kind="integer") if not isinstance(value, int):
                return f"Question {question.id!r} takes whole numbers only"
            case ChatInputSingleSelectQuestion() | ChatInputMultiSelectQuestion():
                picked = value if isinstance(value, list) else [value]
                closed = not question.allow_freeform_input
                if closed and not {option.id for option in question.options}.issuperset(picked):
                    return f"Question {question.id!r} has no such option"
            case _:
                pass
    return None


# --- input provider ------------------------------------------------------------------------


@dataclass
class SessionInputProvider(InputProvider):
    """Asks through the chat of a session, while a turn of it runs."""

    emit: Callable[[BaseModel], None]
    """Applies an action to the chat."""
    turn: Callable[[], TurnConverter | None]
    """The session's running turn, if one is shown."""
    _confirmations: dict[str, asyncio.Future[Confirmation | None]] = field(default_factory=dict)
    _requests: dict[str, asyncio.Future[InputAnswer | None]] = field(default_factory=dict)
    """What agents wait for, by tool call and request ID (None: the turn stops)."""

    # --- answers of clients --------------------------------------------------------------

    def confirmed(self, action: Confirmation) -> None:
        """A client decided on a tool call (the chat shows it already)."""
        approved = isinstance(action, ChatToolCallApprovedAction)
        if (turn := self.turn()) is not None:
            turn.answered(action.tool_call_id, approved=approved)
        future = self._confirmations.get(action.tool_call_id)
        if future is not None and not future.done():
            future.set_result(action)

    def completed(self, request_id: str, answer: InputAnswer) -> None:
        """A client answered or dismissed an input request (the chat shows it already)."""
        future = self._requests.get(request_id)
        if future is not None and not future.done():
            future.set_result(answer)

    def withdraw(self) -> None:
        """The turn stops: nobody answers any more."""
        for future in [*self._confirmations.values(), *self._requests.values()]:
            if not future.done():
                future.set_result(None)

    # --- asking --------------------------------------------------------------------------

    async def get_tool_confirmation(
        self, context: AgentContext[Any], tool_description: str = ""
    ) -> ToolDecision:
        """Show the tool call as waiting for confirmation until a client decides."""
        if (turn := self.turn()) is None:
            logger.warning("Nobody to ask between turns", tool_name=context.tool_name)
            return Deny(message="The user can only be asked during a turn of the session")
        name = context.tool_name or "unknown"
        call_id = context.tool_call_id or str(uuid4())
        choices = _choices(context)
        future: asyncio.Future[Confirmation | None] = asyncio.get_running_loop().create_future()
        self._confirmations[call_id] = future
        try:
            turn.ask(
                call_id,
                name,
                context.tool_input,
                question=f"Run `{name}`?",
                options=[choice.option for choice in choices.values()],
            )
            action = await future
        finally:
            self._confirmations.pop(call_id, None)
        return Deny(stop=True) if action is None else _decision(action, choices)

    async def _ask(self, request: ChatInputRequest) -> dict[str, Any]:
        """Show an input request until a client answers it.

        Raises:
            DismissedError: The user declined, or the turn stopped
        """
        if self.turn() is None:
            logger.warning("Nobody to ask between turns", message=request.message)
            raise DismissedError
        future: asyncio.Future[InputAnswer | None] = asyncio.get_running_loop().create_future()
        self._requests[request.id] = future
        try:
            self.emit(ChatInputRequestedAction(request=request))
            answer = await future
        finally:
            self._requests.pop(request.id, None)
        if answer is None:
            raise DismissedError
        if answer.response != "accept":
            raise DismissedError(answer.response)
        return answer.values

    async def get_elicitation(
        self, params: types.ElicitRequestParams, *, tool_call_id: str | None = None
    ) -> types.ElicitResult | types.ErrorData:
        """Ask an MCP elicitation as an input request."""
        single = False
        match params:
            case types.ElicitRequestURLParams(message=message, url=url):
                request = ChatInputRequest(id=str(uuid4()), message=message, url=url)
            case types.ElicitRequestFormParams(requested_schema=schema, message=message):
                single = schema.get("type") != "object"
                if single:  # One value, e.g. the question tool's answer
                    schema = {"properties": {"value": dict(schema)}, "required": ["value"]}
                if (questions := to_questions(dict(schema))) is None:
                    logger.info("AHP can't ask this elicitation", schema=schema)
                    return types.ElicitResult(action="decline")
                if single and questions[0].message == "value":
                    questions[0] = questions[0].model_copy(update={"message": message})
                request = ChatInputRequest(id=str(uuid4()), message=message, questions=questions)
            case _ as unreachable:
                assert_never(unreachable)
        try:
            answer = await self._ask(request)
        except DismissedError as e:
            return types.ElicitResult(action="decline" if e.args == ("decline",) else "cancel")
        if request.url is not None:
            return types.ElicitResult(action="accept")
        return types.ElicitResult(action="accept", content=answer)

    async def get_text_input(self, context: NodeContext[Any], prompt: str) -> str:
        """Ask for a text.

        Raises:
            DismissedError: The user declined, or the turn stopped
        """
        question = ChatInputTextQuestion(id="value", message=prompt, required=True)
        answer = await self._ask(ChatInputRequest(id=str(uuid4()), questions=[question]))
        return str(answer.get("value", ""))

    async def get_structured_input(
        self, context: NodeContext[Any], prompt: str, output_type: type[BaseModel]
    ) -> BaseModel:
        """Ask for the fields of a model.

        Raises:
            ValueError: AHP has no question for one of its fields
            DismissedError: The user declined, or the turn stopped
        """
        if (questions := to_questions(output_type.model_json_schema())) is None:
            raise ValueError(f"Cannot ask for {output_type.__name__}")
        request = ChatInputRequest(id=str(uuid4()), message=prompt, questions=questions)
        return output_type.model_validate(await self._ask(request))
