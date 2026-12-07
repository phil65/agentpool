"""Tests for forwarding MCP elicitation to ACP v2 clients."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

from aclientp.schema import v2
from mcp import types

from agentpool_server.acp_server.input_provider import ACPInputProvider


FORM_SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "count": {"type": "integer"}},
    "required": ["name"],
}


def _provider(
    caps: v2.ClientCapabilities, response: v2.CreateElicitationResponse | None = None
) -> Any:
    acp_agent = SimpleNamespace(
        create_elicitation=AsyncMock(return_value=response),
        request_permission=AsyncMock(
            return_value=v2.RequestPermissionResponse(
                outcome=v2.SelectedPermissionOutcome(option_id="false")
            )
        ),
        complete_elicitation=AsyncMock(),
    )
    session: Any = SimpleNamespace(
        session_id="sess-1", client_capabilities=caps, acp_agent=acp_agent
    )
    return ACPInputProvider(session)


def _form_caps() -> v2.ClientCapabilities:
    elicitation = v2.ElicitationCapabilities(form=v2.ElicitationFormCapabilities())
    return v2.ClientCapabilities(elicitation=elicitation)


async def test_form_elicitation_is_forwarded() -> None:
    response = v2.AcceptElicitationResponse(content={"name": "x", "count": 2})
    provider = _provider(_form_caps(), response)
    params = types.ElicitRequestFormParams(message="Who?", requested_schema=FORM_SCHEMA)

    result = await provider.get_elicitation(params, tool_call_id="tc1")

    assert result == types.ElicitResult(action="accept", content={"name": "x", "count": 2})
    request: v2.FormElicitationRequest = (
        provider.session.acp_agent.create_elicitation.call_args.args[0]
    )
    assert isinstance(request, v2.FormElicitationRequest)
    assert request.mode == "form"
    assert request.tool_call_id == "tc1"
    assert set(request.requested_schema.properties) == {"name", "count"}
    provider.session.acp_agent.request_permission.assert_not_called()


async def test_single_value_schema_is_forwarded_as_a_value_field() -> None:
    """The question tool asks for one value: a form with a "value" field, not accept/decline."""
    provider = _provider(_form_caps(), v2.AcceptElicitationResponse(content={"value": "blue"}))
    params = types.ElicitRequestFormParams(message="Colour?", requested_schema={"type": "string"})

    result = await provider.get_elicitation(params, tool_call_id="tc1")

    assert result == types.ElicitResult(action="accept", content={"value": "blue"})
    request: v2.FormElicitationRequest = (
        provider.session.acp_agent.create_elicitation.call_args.args[0]
    )
    assert list(request.requested_schema.properties) == ["value"]
    assert request.requested_schema.required == ["value"]
    provider.session.acp_agent.request_permission.assert_not_called()


async def test_url_elicitation_needs_url_capability() -> None:
    params = types.ElicitRequestURLParams(
        message="Log in", url="https://example.com", elicitation_id="e1"
    )
    provider = _provider(_form_caps(), v2.DeclineElicitationResponse())
    assert provider._to_acp_elicitation(params) is None

    caps = v2.ClientCapabilities(
        elicitation=v2.ElicitationCapabilities(url=v2.ElicitationUrlCapabilities())
    )
    provider = _provider(caps, v2.DeclineElicitationResponse())
    result = await provider.get_elicitation(params)
    assert result == types.ElicitResult(action="decline")
    request: v2.UrlElicitationRequest = (
        provider.session.acp_agent.create_elicitation.call_args.args[0]
    )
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

    complete = provider.session.acp_agent.complete_elicitation
    assert complete.call_count == 1
    assert complete.call_args.args[0].elicitation_id == "e1"


async def test_url_elicitation_without_client_support_is_declined() -> None:
    provider = _provider(v2.ClientCapabilities())
    params = types.ElicitRequestURLParams(
        message="Log in", url="https://example.com", elicitation_id="e1"
    )
    assert await provider.get_elicitation(params) == types.ElicitResult(action="decline")
    provider.session.acp_agent.request_permission.assert_not_called()


async def test_unsupported_schema_falls_back_to_permission_options() -> None:
    nested = {"type": "object", "properties": {"a": {"type": "object"}}}
    provider = _provider(_form_caps())
    params = types.ElicitRequestFormParams(message="Nested?", requested_schema=nested)
    assert provider._to_acp_elicitation(params) is None


async def test_fallback_boolean_reports_declined_value() -> None:
    provider = _provider(v2.ClientCapabilities())
    params = types.ElicitRequestFormParams(message="Ok?", requested_schema={"type": "boolean"})

    result = await provider.get_elicitation(params)

    assert result == types.ElicitResult(action="accept", content={"value": False})
    provider.session.acp_agent.create_elicitation.assert_not_called()
