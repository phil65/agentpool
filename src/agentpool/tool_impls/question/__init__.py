"""User interaction tool for asking clarifying questions."""

from typing import Literal

from agentpool.tool_impls.question.tool import Question, QuestionOption, QuestionTool
from agentpool_config.tools import ToolHints


__all__ = ["Question", "QuestionOption", "QuestionTool", "create_question_tool"]

# Tool metadata defaults
NAME = "question"
DESCRIPTION = """Ask the user questions during execution.

Use it to gather preferences or requirements, clarify ambiguous instructions, or let the
user decide between implementation choices.
- The user can always type their own answer: don't add an "Other" option.
- Set `multiple: true` to allow selecting more than one option.
- If you recommend an option, make it the first one and add "(Recommended)" to its label."""
CATEGORY: Literal["other"] = "other"
HINTS = ToolHints(open_world=True)


def create_question_tool(
    *,
    name: str = NAME,
    description: str = DESCRIPTION,
    requires_confirmation: bool = False,
    allow_custom: bool = True,
) -> QuestionTool:
    """Create a configured QuestionTool instance.

    Args:
        name: Tool name override.
        description: Tool description override.
        requires_confirmation: Whether tool execution needs confirmation.
        allow_custom: Let the user type their own answer besides the options.

    Returns:
        Configured QuestionTool instance.
    """
    return QuestionTool(
        name=name,
        description=description,
        category=CATEGORY,
        hints=HINTS,
        requires_confirmation=requires_confirmation,
        allow_custom=allow_custom,
    )
