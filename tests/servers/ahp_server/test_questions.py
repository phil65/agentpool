"""What agents ask the user: elicitations as input requests of the chat."""

from typing import TYPE_CHECKING, Any

from mcp.types import ElicitRequestFormParams, ElicitRequestURLParams, ElicitResult

from agentpool.agents.context import AgentContext  # noqa: TC001
from agentpool_server.ahp_server.interactions import to_questions
from agentpool_server.ahp_server.models import InputRequestResponsePart
from agentpool_server.ahp_server.wire import default_chat_uri


if TYPE_CHECKING:
    from tests.servers.ahp_server.conftest import Client, Served


SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "color": {"type": "string", "enum": ["red", "blue"], "title": "Color"},
        "count": {"type": "integer", "minimum": 1},
        "sure": {"type": "boolean"},
        "note": {"type": "string"},
    },
    "required": ["color", "count"],
}


async def ask_form(ctx: AgentContext) -> str:
    """Ask the user to fill in a form."""
    return await _ask(ctx, ElicitRequestFormParams(message="Order", requested_schema=SCHEMA))


async def ask_value(ctx: AgentContext) -> str:
    """Ask the user one question."""
    schema = {"type": "string"}
    return await _ask(ctx, ElicitRequestFormParams(message="Name?", requested_schema=schema))


async def ask_url(ctx: AgentContext) -> str:
    """Ask the user to open a page."""
    params = ElicitRequestURLParams(
        message="Sign in", url="https://example.com/login", elicitation_id="1"
    )
    return await _ask(ctx, params)


async def _ask(ctx: AgentContext, params: Any) -> str:
    result = await ctx.handle_elicitation(params)
    assert isinstance(result, ElicitResult)
    return f"{result.action} {result.content}"


async def start(served: Served, client: Client, tool: str) -> tuple[str, Any]:
    """Have the agent ask, and wait for its request."""
    agent = served.pool.all_agents["helper"]
    for function in (ask_form, ask_value, ask_url):
        agent.tools.register_tool(function)
    uri = await client.create()
    await client.start(uri, f"call {tool}")
    await client.until(lambda: client.session(uri).input_needed)
    (needed,) = client.session(uri).input_needed or []
    return uri, needed.request


async def answer(client: Client, uri: str, request: Any, **fields: Any) -> dict[str, Any]:
    """Complete a request, and return the echo."""
    action = {"type": "chat/inputCompleted", "requestId": request.id, **fields}
    return await client.dispatch(default_chat_uri(uri), action)


def submitted(kind: str, value: Any) -> dict[str, Any]:
    return {"state": "submitted", "value": {"kind": kind, "value": value}}


def result_of(client: Client, uri: str) -> str:
    """What the agent said its tool returned."""
    return str(client.chat(uri).turns[-1].response_parts[-1])


async def test_a_form_is_answered(served: Served) -> None:
    client = await served.connect()
    uri, request = await start(served, client, "ask_form")
    assert [q.kind for q in request.questions] == ["single-select", "integer", "boolean", "text"]
    incomplete = await answer(client, uri, request, response="accept", answers={})
    assert "needs an answer" in incomplete["rejectionReason"]
    wrong = {"color": submitted("selected", "green"), "count": submitted("number", 2)}
    refused = await answer(client, uri, request, response="accept", answers=wrong)
    assert "no such option" in refused["rejectionReason"]
    draft = {
        "type": "chat/inputAnswerChanged",
        "requestId": request.id,
        "questionId": "color",
        "answer": submitted("selected", "blue"),
    }
    assert "rejectionReason" not in await client.dispatch(default_chat_uri(uri), draft)
    answers = {"count": submitted("number", 2)}
    echo = await answer(client, uri, request, response="accept", answers=answers)
    assert "rejectionReason" not in echo
    await client.ended(uri, 1)
    assert "accept {'color': 'blue', 'count': 2}" in result_of(client, uri)
    assert not client.session(uri).input_needed
    parts = client.chat(uri).turns[0].response_parts
    (part,) = [p for p in parts if isinstance(p, InputRequestResponsePart)]
    assert part.response == "accept"
    served.assert_in_sync(client)


async def test_one_question_has_the_message(served: Served) -> None:
    client = await served.connect()
    uri, request = await start(served, client, "ask_value")
    (question,) = request.questions
    assert question.message == "Name?"
    answers = {question.id: submitted("text", "Ada")}
    await answer(client, uri, request, response="accept", answers=answers)
    await client.ended(uri, 1)
    assert "accept {'value': 'Ada'}" in result_of(client, uri)


async def test_a_declined_question(served: Served) -> None:
    client = await served.connect()
    uri, request = await start(served, client, "ask_value")
    await answer(client, uri, request, response="decline")
    await client.ended(uri, 1)
    assert "decline None" in result_of(client, uri)
    assert "rejectionReason" in await answer(client, uri, request, response="decline")
    served.assert_in_sync(client)


async def test_a_page_to_open(served: Served) -> None:
    client = await served.connect()
    uri, request = await start(served, client, "ask_url")
    assert request.url == "https://example.com/login"
    await answer(client, uri, request, response="accept")
    await client.ended(uri, 1)
    assert "accept None" in result_of(client, uri)


def test_forms_that_cannot_be_asked() -> None:
    nested = {"type": "object", "properties": {"a": {"type": "object", "properties": {}}}}
    assert to_questions(nested) is None
    assert to_questions({"type": "object", "properties": {}}) is None
