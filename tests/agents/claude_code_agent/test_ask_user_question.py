"""Claude Code's AskUserQuestion goes through the question tool's flagged form elicitation."""

from typing import Any

from clawd_code_sdk import PermissionResultAllow, PermissionResultDeny
from clawd_code_sdk.models.permissions import ToolPermissionContext
from mcp import types

from agentpool.agents.claude_code_agent import ClaudeCodeAgent
from agentpool.ui.elicitation import CUSTOM_ANSWER_KEY
from agentpool.ui.mock_provider import MockInputProvider


QUESTIONS: Any = {
    "questions": [
        {
            "question": "Which database?",
            "header": "Database",
            "options": [
                {"label": "Postgres", "description": "Relational"},
                {"label": "SQLite", "description": ""},
            ],
            "multiSelect": False,
        },
        {
            "question": "Which features?",
            "header": "Features",
            "options": [
                {"label": "Auth", "description": "Login"},
                {"label": "Billing", "description": "Payments"},
            ],
            "multiSelect": True,
        },
    ]
}


class _Answering(MockInputProvider):
    """Answers the form with a fixed result."""

    def __init__(self, result: types.ElicitResult | types.ErrorData) -> None:
        super().__init__()
        self.result = result

    async def get_elicitation(
        self, params: types.ElicitRequestParams, *, tool_call_id: str | None = None
    ) -> types.ElicitResult | types.ErrorData:
        await super().get_elicitation(params, tool_call_id=tool_call_id)
        return self.result


async def _ask(provider: MockInputProvider) -> PermissionResultAllow | PermissionResultDeny:
    agent = ClaudeCodeAgent(name="cc")
    async with agent._tool_bridge.set_run_context(agent.get_context(input_provider=provider)):
        result = await agent._on_user_question(QUESTIONS, ToolPermissionContext(tool_use_id="t1"))
    assert isinstance(result, PermissionResultAllow | PermissionResultDeny)
    return result


async def test_questions_are_one_flagged_form_linked_to_the_call() -> None:
    provider = MockInputProvider(elicitation_response={"q0": "Postgres", "q1": ["Auth"]})
    await _ask(provider)

    (call,) = provider.calls
    assert call.method == "get_elicitation"
    assert call.kwargs == {"tool_call_id": "t1"}  # OpenCode links the form to the call
    (params,) = call.args
    assert isinstance(params, types.ElicitRequestFormParams)
    schema = params.requested_schema
    assert schema["required"] == ["q0", "q1"]
    single, multi = schema["properties"]["q0"], schema["properties"]["q1"]
    assert single == {
        "title": "Database",
        "description": "Which database?",
        "type": "string",
        "oneOf": [
            {"const": "Postgres", "title": "Postgres", "description": "Relational"},
            {"const": "SQLite", "title": "SQLite"},
        ],
        "_meta": {CUSTOM_ANSWER_KEY: True},  # Claude Code always offers "Other"
    }
    assert multi["type"] == "array"
    assert multi["items"]["anyOf"][1] == {
        "const": "Billing",
        "title": "Billing",
        "description": "Payments",
    }
    assert multi["_meta"] == {CUSTOM_ANSWER_KEY: True}


async def test_answers_go_back_keyed_by_question() -> None:
    answers = {"q0": "MariaDB", "q1": ["Auth", "Payments"]}  # Own answers in both
    result = await _ask(MockInputProvider(elicitation_response=answers))
    assert result == PermissionResultAllow(
        updated_input={
            **QUESTIONS,
            "answers": {"Which database?": "MariaDB", "Which features?": "Auth, Payments"},
        }
    )


async def test_unanswered_questions_are_left_out() -> None:
    result = await _ask(MockInputProvider(elicitation_response={"q1": []}))
    assert isinstance(result, PermissionResultAllow)
    assert result.updated_input is not None
    assert result.updated_input["answers"] == {}


async def test_dismissing_interrupts() -> None:
    result = await _ask(_Answering(types.ElicitResult(action="cancel")))
    assert isinstance(result, PermissionResultDeny)
    assert result.interrupt


async def test_declining_tells_the_model() -> None:
    result = await _ask(_Answering(types.ElicitResult(action="decline")))
    assert result == PermissionResultDeny(message="The user declined to answer the questions.")


async def test_an_elicitation_error_interrupts() -> None:
    result = await _ask(_Answering(types.ErrorData(code=-1, message="no client")))
    assert isinstance(result, PermissionResultDeny)
    assert result.interrupt
    assert "no client" in result.message
