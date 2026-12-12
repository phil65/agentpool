"""Question tool: ask the user one or more questions with options to pick from.

The questions go out as one MCP form elicitation (``ctx.handle_elicitation``), one property
per question: ``title`` is the header, ``description`` the question, the options a titled
enum (``oneOf``; an array of ``anyOf`` items for multi-select). With ``allow_custom`` (the
default) each choice property carries the ``agentpool/allowCustom`` flag, so clients that
know it offer "type your own answer" besides the options (see
``agentpool.ui.elicitation.CUSTOM_ANSWER_KEY``).
"""

from collections.abc import Sequence  # noqa: TC003
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, assert_never

from pydantic import BaseModel, ConfigDict, Field

from agentpool.agents.context import AgentContext  # noqa: TC001
from agentpool.tools.base import Tool, ToolResult
from agentpool.ui.elicitation import allow_custom_answer


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mcp.types import ElicitRequestFormParams


class QuestionOption(BaseModel):
    """A choice offered to the user."""

    model_config = ConfigDict(use_attribute_docstrings=True)

    label: str
    """Display text (1-5 words, concise)."""

    description: str = ""
    """Explanation of the choice."""


class Question(BaseModel):
    """One question to the user."""

    model_config = ConfigDict(use_attribute_docstrings=True)

    question: str
    """The complete question."""

    header: str = ""
    """Very short label (max 30 chars)."""

    options: list[QuestionOption] = Field(default_factory=list)
    """Available choices (none: the user answers with free text)."""

    multiple: bool = False
    """Allow selecting more than one option."""


def question_key(index: int) -> str:
    """Property name of the question at ``index`` in the elicitation form."""
    return f"q{index}"


def _choice(option: QuestionOption) -> dict[str, str]:
    choice = {"const": option.label, "title": option.label}
    return choice | {"description": option.description} if option.description else choice


def question_property(question: Question, *, allow_custom: bool = True) -> dict[str, Any]:
    """The form property asking one question (a titled enum when it has options)."""
    prop: dict[str, Any] = {"title": question.header or question.question}
    if question.header:
        prop["description"] = question.question
    if not question.options:
        return prop | {"type": "string"}
    choices = [_choice(o) for o in question.options]
    if question.multiple:
        prop |= {"type": "array", "items": {"anyOf": choices}}
    else:
        prop |= {"type": "string", "oneOf": choices}
    return allow_custom_answer(prop) if allow_custom else prop


def questions_form(
    questions: Sequence[Question], *, allow_custom: bool = True
) -> ElicitRequestFormParams:
    """The form elicitation asking all questions (each required)."""
    from mcp.types import ElicitRequestFormParams

    properties = {
        question_key(i): question_property(q, allow_custom=allow_custom)
        for i, q in enumerate(questions)
    }
    schema = {"type": "object", "properties": properties, "required": list(properties)}
    message = questions[0].question if len(questions) == 1 else "Please answer these questions."
    return ElicitRequestFormParams(message=message, requested_schema=schema)


def answer_lists(questions: Sequence[Question], content: dict[str, Any]) -> list[list[str]]:
    """The answers per question, in order (OpenCode's ``answers``; empty: unanswered)."""
    answers: list[list[str]] = []
    for i in range(len(questions)):
        match content.get(question_key(i)):
            case None | "":
                answers.append([])
            case list() as chosen:
                answers.append([str(v) for v in chosen])
            case value:
                answers.append([str(value)])
    return answers


def format_answers(questions: Sequence[Question], content: dict[str, Any]) -> str:
    """The answers for the model, OpenCode style: ``"question"="answer", ...``."""
    pairs = [
        f'"{q.question}"="{", ".join(answer) if answer else "Unanswered"}"'
        for q, answer in zip(questions, answer_lists(questions, content), strict=True)
    ]
    return (
        f"User has answered your questions: {', '.join(pairs)}. "
        "You can now continue with the user's answers in mind."
    )


@dataclass
class QuestionTool(Tool[ToolResult]):
    """Tool for asking the user clarifying questions.

    Enables agents to ask users for additional information or clarification
    when needed to complete a task effectively.
    """

    allow_custom: bool = True
    """Let the user type their own answer besides the options (``agentpool/allowCustom``)."""

    def get_callable(self) -> Callable[..., Awaitable[ToolResult]]:
        """Get the tool callable."""
        return self._execute

    async def _execute(self, ctx: AgentContext, questions: list[Question]) -> ToolResult:
        """Ask the user questions during execution.

        Use it to gather preferences or requirements, clarify ambiguous instructions,
        or let the user decide between implementation choices.
        The user can always type their own answer: don't add an "Other" option.
        Set `multiple` to allow selecting more than one option. If you recommend an
        option, make it the first one and add "(Recommended)" to its label.

        Args:
            ctx: Agent execution context.
            questions: The questions to ask (at least one).

        Returns:
            The user's answers.
        """
        from mcp.types import ElicitResult, ErrorData

        from agentpool.agents.events import AnswersContentItem, ToolCallProgressEvent

        if not questions:
            return ToolResult(content="Error: no questions given")
        params = questions_form(questions, allow_custom=self.allow_custom)
        match await ctx.handle_elicitation(params):
            case ElicitResult(action="accept", content=content):
                content = content or {}
                # For clients that show the answers with the call (OpenCode's question part)
                answers = AnswersContentItem(answers=answer_lists(questions, content))
                await ctx.emit_event(
                    ToolCallProgressEvent(
                        tool_call_id=ctx.tool_call_id or "",
                        tool_name=ctx.tool_name,
                        items=[answers],
                    )
                )
                return ToolResult(content=format_answers(questions, content))
            case ElicitResult(action="cancel"):
                return ToolResult(content="The user dismissed the questions.")
            case ElicitResult():
                return ToolResult(content="The user declined to answer the questions.")
            case ErrorData(message=message):
                return ToolResult(content=f"Error: {message}")
            case _ as unreachable:
                assert_never(unreachable)
