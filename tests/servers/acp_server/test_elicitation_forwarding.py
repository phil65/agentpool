"""Tests for forwarding MCP elicitation to ACP v2 clients."""

from typing import Any
from unittest.mock import AsyncMock, Mock

from aclientp.schema import v2
from mcp import types

from agentpool import Agent, AgentPool
from agentpool_server.acp_server.session import ACPSession


FORM_SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "count": {"type": "integer"}},
    "required": ["name"],
}


def _provider(
    caps: v2.ClientCapabilities, response: v2.CreateElicitationResponse | None = None
) -> Any:
    """An input provider whose session has one client with ``caps`` (``provider.client``)."""
    client: Any = Mock(closed=False, debug_commands=False, client_info=None)
    client.client_capabilities = caps
    client.send_update = AsyncMock()
    client.create_elicitation = AsyncMock(return_value=response)
    client.request_permission = AsyncMock(
        return_value=v2.RequestPermissionResponse(
            outcome=v2.SelectedPermissionOutcome(option_id="false")
        )
    )
    client.complete_elicitation = AsyncMock()
    pool = AgentPool()
    agent = Agent(name="a", model="test", agent_pool=pool)
    pool.register("a", agent)
    session = ACPSession(session_id="sess-1", agent=agent, cwd="/tmp", acp_agent=client)
    provider: Any = session.input_provider
    provider.client = client
    return provider


def _form_caps() -> v2.ClientCapabilities:
    elicitation = v2.ElicitationCapabilities(form=v2.ElicitationFormCapabilities())
    return v2.ClientCapabilities(elicitation=elicitation)


async def test_form_elicitation_is_forwarded() -> None:
    response = v2.AcceptElicitationResponse(content={"name": "x", "count": 2})
    provider = _provider(_form_caps(), response)
    params = types.ElicitRequestFormParams(message="Who?", requested_schema=FORM_SCHEMA)

    result = await provider.get_elicitation(params, tool_call_id="tc1")

    assert result == types.ElicitResult(action="accept", content={"name": "x", "count": 2})
    request: v2.FormElicitationRequest = provider.client.create_elicitation.call_args.args[0]
    assert isinstance(request, v2.FormElicitationRequest)
    assert request.mode == "form"
    assert request.tool_call_id == "tc1"
    assert set(request.requested_schema.properties) == {"name", "count"}
    provider.client.request_permission.assert_not_called()


async def test_single_value_schema_is_forwarded_as_a_value_field() -> None:
    """The question tool asks for one value: a form with a "value" field, not accept/decline."""
    provider = _provider(_form_caps(), v2.AcceptElicitationResponse(content={"value": "blue"}))
    params = types.ElicitRequestFormParams(message="Colour?", requested_schema={"type": "string"})

    result = await provider.get_elicitation(params, tool_call_id="tc1")

    assert result == types.ElicitResult(action="accept", content={"value": "blue"})
    request: v2.FormElicitationRequest = provider.client.create_elicitation.call_args.args[0]
    assert list(request.requested_schema.properties) == ["value"]
    assert request.requested_schema.required == ["value"]
    provider.client.request_permission.assert_not_called()


async def test_url_elicitation_needs_url_capability() -> None:
    params = types.ElicitRequestURLParams(
        message="Log in", url="https://example.com", elicitation_id="e1"
    )
    provider = _provider(_form_caps(), v2.DeclineElicitationResponse())
    assert await provider.get_elicitation(params) == types.ElicitResult(action="decline")
    provider.client.create_elicitation.assert_not_called()

    caps = v2.ClientCapabilities(
        elicitation=v2.ElicitationCapabilities(url=v2.ElicitationUrlCapabilities())
    )
    provider = _provider(caps, v2.DeclineElicitationResponse())
    result = await provider.get_elicitation(params)
    assert result == types.ElicitResult(action="decline")
    request: v2.UrlElicitationRequest = provider.client.create_elicitation.call_args.args[0]
    assert isinstance(request, v2.UrlElicitationRequest)
    assert (request.mode, request.elicitation_id, request.url) == (
        "url",
        "e1",
        "https://example.com",
    )


async def test_url_elicitation_completion_is_relayed() -> None:
    caps = v2.ClientCapabilities(
        elicitation=v2.ElicitationCapabilities(url=v2.ElicitationUrlCapabilities())
    )
    provider = _provider(caps, v2.AcceptElicitationResponse())
    params = types.ElicitRequestURLParams(
        message="Log in", url="https://example.com", elicitation_id="e1"
    )
    await provider.get_elicitation(params)

    await provider.elicitation_complete("unknown")
    await provider.elicitation_complete("e1")
    await provider.elicitation_complete("e1")

    await provider.session.flushed(provider.client)
    complete = provider.client.complete_elicitation
    assert complete.call_count == 1
    assert complete.call_args.args[0].elicitation_id == "e1"


async def test_url_elicitation_without_client_support_is_declined() -> None:
    provider = _provider(v2.ClientCapabilities())
    params = types.ElicitRequestURLParams(
        message="Log in", url="https://example.com", elicitation_id="e1"
    )
    assert await provider.get_elicitation(params) == types.ElicitResult(action="decline")
    provider.client.request_permission.assert_not_called()


async def test_unsupported_schema_falls_back_to_permission_options() -> None:
    nested = {"type": "object", "properties": {"a": {"type": "object"}}}
    provider = _provider(_form_caps())
    params = types.ElicitRequestFormParams(message="Nested?", requested_schema=nested)

    result = await provider.get_elicitation(params)

    assert result == types.ElicitResult(action="decline")  # Accept / decline, not "accept"
    provider.client.create_elicitation.assert_not_called()
    provider.client.request_permission.assert_awaited_once()


async def test_fallback_boolean_reports_declined_value() -> None:
    provider = _provider(v2.ClientCapabilities())
    params = types.ElicitRequestFormParams(message="Ok?", requested_schema={"type": "boolean"})

    result = await provider.get_elicitation(params)

    assert result == types.ElicitResult(action="accept", content={"value": False})
    provider.client.create_elicitation.assert_not_called()


QUESTION_SCHEMA = {
    "type": "object",
    "properties": {
        "q0": {
            "type": "string",
            "title": "Database",
            "description": "Which database?",
            "oneOf": [
                {"const": "pg", "title": "Postgres", "description": "Relational"},
                {"const": "sqlite", "title": "SQLite"},
            ],
            "_meta": {"agentpool/allowCustom": True},
        }
    },
    "required": ["q0"],
}


async def test_custom_answer_flag_reaches_the_client_and_custom_text_comes_back() -> None:
    """The flag goes out in the property's ``_meta``; a client's own text is passed on."""
    response = v2.AcceptElicitationResponse(content={"q0": "MariaDB"})
    provider = _provider(_form_caps(), response)
    params = types.ElicitRequestFormParams(message="Question", requested_schema=QUESTION_SCHEMA)

    result = await provider.get_elicitation(params)

    assert result == types.ElicitResult(action="accept", content={"q0": "MariaDB"})
    request: v2.FormElicitationRequest = provider.client.create_elicitation.call_args.args[0]
    wire = v2.to_wire(request)["requestedSchema"]["properties"]["q0"]
    assert wire["_meta"] == {"agentpool/allowCustom": True}
    assert wire["oneOf"][0] == {"const": "pg", "title": "Postgres", "description": "Relational"}


async def test_titled_enum_falls_back_to_permission_options() -> None:
    """Clients without elicitation pick a titled option (``oneOf``) as a permission choice."""
    provider = _provider(v2.ClientCapabilities())
    provider.client.request_permission.return_value = v2.RequestPermissionResponse(
        outcome=v2.SelectedPermissionOutcome(option_id="enum_1_sqlite")
    )
    params = types.ElicitRequestFormParams(message="Question", requested_schema=QUESTION_SCHEMA)

    result = await provider.get_elicitation(params)

    assert result == types.ElicitResult(action="accept", content={"q0": "sqlite"})
    options = provider.client.request_permission.call_args.args[0].options
    assert [o.name for o in options] == ["Postgres", "SQLite", "Cancel"]
