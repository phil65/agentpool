"""The question tool: questions as one elicitation form with the custom answer flag."""

from typing import Any, cast

from mcp import types
import pytest

from agentpool.agents.events import AnswersContentItem, ToolCallProgressEvent
from agentpool.tool_impls.question import (
    Question,
    QuestionOption,
    QuestionTool,
    create_question_tool,
)
from agentpool.ui.elicitation import (
    CUSTOM_ANSWER_KEY,
    ElicitChoice,
    allow_custom_answer,
    allows_custom_answer,
    enum_options,
    from_mcp_schema,
    to_mcp_schema,
)
from agentpool_config.agentpool_tools import QuestionToolConfig


class _Ctx:
    """Stands in for the AgentContext: records the elicitation, returns a set result."""

    tool_call_id = "call_1"
    tool_name = "question"

    def __init__(self, result: types.ElicitResult | types.ErrorData) -> None:
        self.result = result
        self.params: list[types.ElicitRequestParams] = []
        self.events: list[Any] = []

    async def emit_event(self, event: Any) -> None:
        self.events.append(event)

    async def handle_elicitation(
        self, params: types.ElicitRequestParams
    ) -> types.ElicitResult | types.ErrorData:
        self.params.append(params)
        return self.result


DB = Question(
    question="Which database should I use?",
    header="Database",
    options=[
        QuestionOption(label="Postgres", description="Relational, the default"),
        QuestionOption(label="SQLite"),
    ],
)
FEATURES = Question(
    question="Which features?",
    header="Features",
    options=[QuestionOption(label="Auth"), QuestionOption(label="Billing")],
    multiple=True,
)


async def _ask(
    result: types.ElicitResult | types.ErrorData, *questions: Question, **kwargs: Any
) -> tuple[str, dict[str, Any]]:
    ctx = _Ctx(result)
    tool = create_question_tool(**kwargs)
    out = await tool._execute(cast(Any, ctx), list(questions))
    params = ctx.params[0]
    assert isinstance(params, types.ElicitRequestFormParams)
    assert isinstance(out.content, str)
    return out.content, dict(params.requested_schema)


async def test_questions_become_one_form_with_the_flag_by_default() -> None:
    _, schema = await _ask(types.ElicitResult(action="cancel"), DB, FEATURES)

    assert schema["required"] == ["q0", "q1"]
    single, multi = schema["properties"]["q0"], schema["properties"]["q1"]
    assert single == {
        "title": "Database",
        "description": "Which database should I use?",
        "type": "string",
        "oneOf": [
            {"const": "Postgres", "title": "Postgres", "description": "Relational, the default"},
            {"const": "SQLite", "title": "SQLite"},
        ],
        "_meta": {CUSTOM_ANSWER_KEY: True},
    }
    assert multi["type"] == "array"
    assert multi["items"] == {
        "anyOf": [{"const": "Auth", "title": "Auth"}, {"const": "Billing", "title": "Billing"}]
    }
    assert allows_custom_answer(multi)


async def test_flag_off_when_configured() -> None:
    tool = QuestionToolConfig(allow_custom=False).get_tool()
    assert isinstance(tool, QuestionTool)
    ctx = _Ctx(types.ElicitResult(action="cancel"))
    await tool._execute(cast(Any, ctx), [DB])
    params = ctx.params[0]
    assert isinstance(params, types.ElicitRequestFormParams)
    assert not allows_custom_answer(params.requested_schema["properties"]["q0"])
    assert QuestionToolConfig().allow_custom


async def test_question_without_options_asks_free_text() -> None:
    question = Question(question="What should the project be called?")
    _, schema = await _ask(types.ElicitResult(action="cancel"), question)
    assert schema["properties"]["q0"] == {
        "title": "What should the project be called?",
        "type": "string",
    }


async def test_answers_are_formatted_for_the_model() -> None:
    content = {"q0": "MariaDB", "q1": ["Auth", "Billing"]}
    text, _ = await _ask(types.ElicitResult(action="accept", content=content), DB, FEATURES)
    assert '"Which database should I use?"="MariaDB"' in text
    assert '"Which features?"="Auth, Billing"' in text


async def test_answers_are_reported_per_question() -> None:
    """The answers go out as an answers item (OpenCode's question part shows them)."""
    ctx = _Ctx(types.ElicitResult(action="accept", content={"q1": ["Auth", "Billing"]}))
    await create_question_tool()._execute(cast(Any, ctx), [DB, FEATURES])
    [event] = ctx.events
    assert isinstance(event, ToolCallProgressEvent)
    assert event.tool_call_id == "call_1"
    assert event.items == [AnswersContentItem(answers=[[], ["Auth", "Billing"]])]


async def test_no_answers_reported_without_answers() -> None:
    ctx = _Ctx(types.ElicitResult(action="cancel"))
    await create_question_tool()._execute(cast(Any, ctx), [DB])
    assert ctx.events == []


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (types.ElicitResult(action="cancel"), "dismissed"),
        (types.ElicitResult(action="decline"), "declined"),
        (types.ErrorData(code=-1, message="boom"), "Error: boom"),
    ],
)
async def test_no_answer(result: types.ElicitResult | types.ErrorData, expected: str) -> None:
    text, _ = await _ask(result, DB)
    assert expected in text


def test_tool_schema_takes_questions() -> None:
    params = create_question_tool().schema["function"]["parameters"]
    assert list(params["properties"]) == ["questions"]


# --- the flag helpers ----------------------------------------------------------------------


def test_flag_helpers_keep_other_meta() -> None:
    prop = {"type": "string", "enum": ["a"], "_meta": {"other/key": 1}}
    flagged = allow_custom_answer(prop)
    assert flagged["_meta"] == {"other/key": 1, CUSTOM_ANSWER_KEY: True}
    assert "_meta" not in allow_custom_answer({"type": "string", "enum": ["a"]}, allow=False)
    assert allow_custom_answer(flagged, allow=False)["_meta"] == {"other/key": 1}
    assert not allows_custom_answer({"_meta": {CUSTOM_ANSWER_KEY: "yes"}})


def test_enum_options_reads_every_enum_form() -> None:
    def labels(schema: dict[str, Any]) -> list[tuple[str, str]]:
        return [(o.value, o.title) for o in enum_options(schema) or []]

    assert labels({"type": "string", "enum": ["a", "b"], "enumNames": ["A", "B"]}) == [
        ("a", "A"),
        ("b", "B"),
    ]
    assert labels({"type": "string", "oneOf": [{"const": "a", "title": "A"}]}) == [("a", "A")]
    assert labels({"type": "array", "items": {"enum": ["x"]}}) == [("x", "x")]
    assert labels({"type": "array", "items": {"anyOf": [{"const": "x", "title": "X"}]}}) == [
        ("x", "X")
    ]
    assert enum_options({"type": "string"}) is None


def test_internal_choice_round_trips_the_flag() -> None:
    schema = to_mcp_schema(
        ElicitChoice(title="T", options=enum_options({"enum": ["a"]}) or [], allow_custom=True)
    )
    assert allows_custom_answer(schema)
    parsed = from_mcp_schema(schema)
    assert isinstance(parsed, ElicitChoice)
    assert parsed.allow_custom
