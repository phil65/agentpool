"""Elicitation forms as OpenCode question forms (``serve-opencode``), both directions."""

import asyncio
from typing import TYPE_CHECKING, Any

from mcp import types
import pytest

from agentpool.tool_impls.question import Question, QuestionOption
from agentpool.tool_impls.question.tool import questions_form
from agentpool.ui.elicitation import CUSTOM_ANSWER_KEY
from agentpool_server.opencode_v2_server.interactions import (
    SessionInputProvider,
    schema_to_field,
)
from opencode_v2_sdk.models import FormMultiselectField, FormStringField
from tests.servers.opencode_v2_server.conftest import create_session, messages, wait_for


if TYPE_CHECKING:
    from httpx2 import AsyncClient

    from agentpool_server.opencode_v2_server.state import ServerState


FLAG = {"_meta": {CUSTOM_ANSWER_KEY: True}}
TITLED = {
    "type": "string",
    "title": "Database",
    "description": "Which database should I use?",
    "oneOf": [
        {"const": "pg", "title": "Postgres", "description": "Relational"},
        {"const": "sqlite", "title": "SQLite"},
    ],
}
MULTI = {
    "type": "array",
    "title": "Features",
    "description": "Which features?",
    "items": {
        "anyOf": [{"const": "auth", "title": "Auth"}, {"const": "billing", "title": "Billing"}]
    },
}


# --- schema -> fields ----------------------------------------------------------------------


def test_titled_single_select_becomes_a_question() -> None:
    field = schema_to_field("q0", TITLED | FLAG, required=True)
    assert isinstance(field, FormStringField)
    assert field.title == "Database"
    assert field.description == "Which database should I use?"
    assert field.custom is True
    assert field.options is not None
    assert [(o.value, o.label, o.description) for o in field.options] == [
        ("pg", "Postgres", "Relational"),
        ("sqlite", "SQLite", None),
    ]


def test_multi_select_with_flag() -> None:
    field = schema_to_field("q1", MULTI | FLAG, required=True)
    assert isinstance(field, FormMultiselectField)
    assert field.custom is True
    assert [(o.value, o.label) for o in field.options] == [("auth", "Auth"), ("billing", "Billing")]


def test_closed_enums_without_flag() -> None:
    single = schema_to_field("a", {"type": "string", "enum": ["x", "y"]}, required=False)
    multi = schema_to_field("b", MULTI, required=False)
    assert isinstance(single, FormStringField)
    assert single.custom is False
    assert isinstance(multi, FormMultiselectField)
    assert not multi.custom


def test_enum_names_are_labels() -> None:
    schema = {"type": "string", "enum": ["x"], "enumNames": ["Ex"]}
    field = schema_to_field("a", schema, required=False)
    assert isinstance(field, FormStringField)
    assert field.options is not None
    assert (field.options[0].value, field.options[0].label) == ("x", "Ex")


# --- provider + HTTP -----------------------------------------------------------------------


async def _ask(
    client: AsyncClient,
    state: ServerState,
    params: types.ElicitRequestParams,
    tool_call_id: str | None = None,
) -> tuple[str, dict[str, Any], asyncio.Task[types.ElicitResult | types.ErrorData]]:
    sid = await create_session(client)
    session = state.sessions[sid]
    provider = SessionInputProvider(
        session_id=sid,
        project_id=session.info.project_id,
        directory=session.directory,
        permissions=state.permissions,
        forms=state.forms,
        tool_message_id=lambda call_id: "msg_1" if call_id == "call_1" else None,
    )
    task = asyncio.create_task(provider.get_elicitation(params, tool_call_id=tool_call_id))

    async def pending() -> bool:
        return bool((await client.get(f"/api/session/{sid}/form")).json()["data"])

    await wait_for(pending)
    form: dict[str, Any] = (await client.get(f"/api/session/{sid}/form")).json()["data"][0]
    return sid, form, task


def _form(*props: dict[str, Any]) -> types.ElicitRequestFormParams:
    properties = {f"q{i}": p for i, p in enumerate(props)}
    schema = {"type": "object", "properties": properties, "required": list(properties)}
    return types.ElicitRequestFormParams(message="Questions", requested_schema=schema)


async def test_question_tool_form_is_an_opencode_question(
    client: AsyncClient, state: ServerState
) -> None:
    questions = [
        Question(
            question="Which database?",
            header="Database",
            options=[QuestionOption(label="Postgres", description="Relational")],
        ),
        Question(
            question="Which features?",
            header="Features",
            options=[QuestionOption(label="Auth"), QuestionOption(label="Billing")],
            multiple=True,
        ),
    ]
    sid, form, task = await _ask(client, state, questions_form(questions), "call_1")

    assert form["title"] == "Questions"
    assert form["metadata"]["kind"] == "question"
    assert form["metadata"]["tool"] == {"messageID": "msg_1", "id": "call_1"}
    assert form["metadata"]["message"] == "Please answer these questions."
    first, second = form["fields"]
    assert first["type"] == "string"
    assert first["title"] == "Database"
    assert first["description"] == "Which database?"
    assert first["custom"] is True
    assert first["options"] == [
        {"value": "Postgres", "label": "Postgres", "description": "Relational"}
    ]
    assert second["type"] == "multiselect"
    assert second["custom"] is True

    answer = {"q0": "MariaDB", "q1": ["Auth", "Payments"]}  # custom text in both
    reply = await client.post(
        f"/api/session/{sid}/form/{form['id']}/reply", json={"answer": answer}
    )
    assert reply.status_code == 204, reply.text
    result = await task
    assert result == types.ElicitResult(action="accept", content=answer)


async def test_single_and_multi_option_answers(client: AsyncClient, state: ServerState) -> None:
    sid, form, task = await _ask(client, state, _form(TITLED | FLAG, MULTI | FLAG))
    answer = {"q0": "pg", "q1": ["auth", "billing"]}
    reply = await client.post(
        f"/api/session/{sid}/form/{form['id']}/reply", json={"answer": answer}
    )
    assert reply.status_code == 204, reply.text
    assert await task == types.ElicitResult(action="accept", content=answer)


@pytest.mark.parametrize(
    "answer",
    [{"q0": "MariaDB", "q1": ["auth"]}, {"q0": "pg", "q1": ["auth", "payments"]}],
)
async def test_custom_answer_rejected_without_flag(
    client: AsyncClient, state: ServerState, answer: dict[str, Any]
) -> None:
    sid, form, task = await _ask(client, state, _form(TITLED, MULTI))
    assert form["metadata"]["kind"] == "mcp-elicitation"  # closed lists: not a question
    assert form["title"] == "Questions"  # the message
    url = f"/api/session/{sid}/form/{form['id']}/reply"

    reply = await client.post(url, json={"answer": answer})
    assert reply.status_code == 400, reply.text
    assert reply.json()["_tag"] == "FormInvalidAnswerError"
    assert not task.done()  # still pending: the user can answer properly

    valid = {"q0": "sqlite", "q1": ["auth"]}
    assert (await client.post(url, json={"answer": valid})).status_code == 204
    assert await task == types.ElicitResult(action="accept", content=valid)


async def test_missing_required_answer_rejected(client: AsyncClient, state: ServerState) -> None:
    sid, form, task = await _ask(client, state, _form(TITLED | FLAG))
    url = f"/api/session/{sid}/form/{form['id']}/reply"
    assert (await client.post(url, json={"answer": {}})).status_code == 400
    assert (await client.post(url, json={"answer": {"q0": ""}})).status_code == 400
    assert (await client.post(url, json={"answer": {"q9": "x"}})).status_code == 400
    await client.delete(f"/api/session/{sid}/form/{form['id']}")
    await task


async def test_dismissed_question_is_cancelled(client: AsyncClient, state: ServerState) -> None:
    sid, form, task = await _ask(client, state, _form(TITLED | FLAG))
    response = await client.delete(f"/api/session/{sid}/form/{form['id']}")
    assert response.status_code == 204
    assert await task == types.ElicitResult(action="cancel")


async def test_single_question_message_is_not_repeated(
    client: AsyncClient, state: ServerState
) -> None:
    question = Question(
        question="Which database?", header="DB", options=[QuestionOption(label="A")]
    )
    sid, form, task = await _ask(client, state, questions_form([question]))
    assert form["title"] == "Questions"
    assert "message" not in form["metadata"]  # the question says it already
    assert "tool" not in form["metadata"]  # not asked from a tool call
    await client.delete(f"/api/session/{sid}/form/{form['id']}")
    assert await task == types.ElicitResult(action="cancel")


# --- the question tool's part --------------------------------------------------------------


async def test_answered_question_part_carries_the_answers(client: AsyncClient, pool: Any) -> None:
    """OpenCode's TUI lists the answers (``metadata.answers``), else "Asked 2 questions"."""
    import json

    from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

    from agentpool.tool_impls.question import create_question_tool

    questions = [
        {"question": "Which database?", "header": "Database", "options": [{"label": "Postgres"}]},
        {
            "question": "Which features?",
            "header": "Features",
            "options": [{"label": "Auth"}, {"label": "Billing"}],
            "multiple": True,
        },
    ]

    async def stream(messages: list[Any], info: AgentInfo) -> Any:
        if len(messages) == 1:
            args = json.dumps({"questions": questions})
            yield {0: DeltaToolCall(name="question", json_args=args, tool_call_id="c1")}
        else:
            yield "done"

    agent = pool.all_agents["other"]
    agent.tools.register_tool(create_question_tool())
    agent._model = FunctionModel(stream_function=stream)
    sid = await create_session(client, agent="other")
    await client.post(f"/api/session/{sid}/prompt", json={"text": "ask"})

    async def asked() -> bool:
        return bool((await client.get(f"/api/session/{sid}/form")).json()["data"])

    await wait_for(asked)
    form = (await client.get(f"/api/session/{sid}/form")).json()["data"][0]
    answer = {"q0": "MariaDB", "q1": ["Auth", "Payments"]}
    reply = await client.post(
        f"/api/session/{sid}/form/{form['id']}/reply", json={"answer": answer}
    )
    assert reply.status_code == 204, reply.text
    await client.post(f"/api/experimental/session/{sid}/wait")

    parts = [
        part
        for item in await messages(client, sid)
        if item["type"] == "assistant"
        for part in item["content"]
        if part["type"] == "tool" and part["name"] == "question"
    ]
    (part,) = parts
    assert part["state"]["status"] == "completed"
    assert [q["question"] for q in part["state"]["input"]["questions"]] == [
        "Which database?",
        "Which features?",
    ]
    assert part["state"]["metadata"]["answers"] == [["MariaDB"], ["Auth", "Payments"]]
