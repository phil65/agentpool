"""Claude Code's AskUserQuestion, asked through agentpool's question form."""

from dataclasses import replace
from typing import TYPE_CHECKING, Any, assert_never

from clawd_code_sdk import PermissionResultAllow, PermissionResultDeny

from agentpool import log
from agentpool.tool_impls.question import Question, QuestionOption
from agentpool.tool_impls.question.tool import answer_lists, questions_form


if TYPE_CHECKING:
    from clawd_code_sdk import PermissionResult, ToolPermissionContext
    from clawd_code_sdk.models import AskUserQuestion, AskUserQuestionInput

    from agentpool.agents.context import AgentContext

logger = log.get_logger(__name__)


def to_question(question: AskUserQuestion) -> Question:
    """One of Claude Code's questions as the question tool's (``multiSelect``: ``multiple``)."""
    options = [
        QuestionOption(label=o["label"], description=o.get("description", ""))
        for o in question.get("options", [])
    ]
    return Question(
        question=question["question"],
        header=question.get("header", ""),
        options=options,
        multiple=question.get("multiSelect", False),
    )


async def handle_clarifying_questions(
    agent_ctx: AgentContext[Any],
    input_data: AskUserQuestionInput,
    context: ToolPermissionContext,
) -> PermissionResult:
    """Ask Claude Code's AskUserQuestion through the question tool's form elicitation.

    All questions go out as one form, as agentpool's question tool asks them: options with
    their descriptions, multi-select, and the ``agentpool/allowCustom`` flag (Claude Code
    always offers "Other"). The call's ID links the form to the tool call (OpenCode shows it
    as the call's question).

    The answers go back as Claude Code expects them in the tool input: ``answers`` maps
    question text to the answer, multi-select answers joined with ", ". Unanswered questions
    are left out. Dismissing interrupts the turn; declining tells the model.
    """
    from mcp.types import ElicitResult, ErrorData

    questions = input_data["questions"]
    if not questions:
        return PermissionResultDeny(message="No questions provided")
    asked = [to_question(q) for q in questions]
    ctx = replace(
        agent_ctx,
        tool_call_id=context.tool_use_id,
        tool_name="AskUserQuestion",
        tool_input=dict(input_data),
    )
    match await ctx.handle_elicitation(questions_form(asked)):
        case ElicitResult(action="accept", content=content):
            answers = {
                q.question: ", ".join(answer)
                for q, answer in zip(asked, answer_lists(asked, content or {}), strict=True)
                if answer
            }
            return PermissionResultAllow(updated_input={**input_data, "answers": answers})
        case ElicitResult(action="cancel"):
            return PermissionResultDeny(message="User cancelled question", interrupt=True)
        case ElicitResult():
            return PermissionResultDeny(message="The user declined to answer the questions.")
        case ErrorData(message=message):
            logger.warning("Asking Claude Code's questions failed", error=message)
            error = f"Error collecting answer: {message}"
            return PermissionResultDeny(message=error, interrupt=True)
        case _ as unreachable:
            assert_never(unreachable)
