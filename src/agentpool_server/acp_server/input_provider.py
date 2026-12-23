"""ACP v2 input provider for agent interactions (permissions and elicitation)."""

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, assert_never
import uuid

from aclientp.schema import v2
from mcp import types
from pydantic import MISSING, ValidationError

from agentpool.log import get_logger
from agentpool.tools.decisions import Approve, Deny, offers_whole_tool, whole_tool_label
from agentpool.ui.base import InputProvider
from agentpool.ui.elicitation import enum_options
from agentpool_server.acp_server.client_link import ElicitationFallback
from agentpool_server.acp_server.converters import given


if TYPE_CHECKING:
    from agentpool import AgentContext
    from agentpool.tools.decisions import ToolDecision
    from agentpool_server.acp_server.session import ACPSession

logger = get_logger(__name__)


def _create_enum_elicitation_options(schema: dict[str, Any]) -> list[v2.PermissionOption] | None:
    """Create permission options for enum elicitation (``enum`` or titled ``oneOf``).

    max 4 options (not more ids available)
    """
    choices = enum_options(schema) or []
    # Limit to 3 choices + cancel to keep ACP UI reasonable
    if len(choices) > 3:  # noqa: PLR2004
        logger.warning("Enum truncated for UI", enum_count=len(choices), showing_count=3)
        choices = choices[:3]

    if not choices:
        return None

    options = []
    for i, choice in enumerate(choices):
        opt_id = f"enum_{i}_{choice.value}"
        option = v2.PermissionOption(option_id=opt_id, name=choice.title, kind="allow_once")
        options.append(option)
    # Add cancel option
    options.append(v2.PermissionOption(option_id="cancel", name="Cancel", kind="reject_always"))

    return options


def _is_boolean_schema(schema: dict[str, Any]) -> bool:
    """Check if the elicitation schema is requesting a boolean value."""
    match schema:
        case {"type": "boolean"}:
            return True
        case {"type": "object", "properties": dict() as props} if len(props) == 1:
            prop_schema = next(iter(props.values()))
            return bool(prop_schema.get("type") == "boolean")
        case _:
            return False


def _enum_field(schema: dict[str, Any]) -> tuple[str | None, dict[str, Any]] | None:
    """The string enum an elicitation asks for: (property name, its schema), or None.

    MCP forms are objects; one with a single string enum property asks for that
    property (name returned). A bare string enum schema is accepted too (name None).
    """
    match schema:
        case {"type": "string", "enum": list()} | {"type": "string", "oneOf": list()}:
            return None, schema
        case {"type": "object", "properties": dict() as props} if len(props) == 1:
            name, prop = next(iter(props.items()))
            if isinstance(prop, dict) and prop.get("type") == "string" and enum_options(prop):
                return name, prop
            return None
        case _:
            return None


def _create_boolean_elicitation_options() -> list[v2.PermissionOption]:
    """Create permission options for boolean elicitation (Yes/No)."""
    return [
        v2.PermissionOption(option_id="true", name="Yes", kind="allow_once"),
        v2.PermissionOption(option_id="false", name="No", kind="reject_once"),
        v2.PermissionOption(option_id="cancel", name="Cancel", kind="reject_always"),
    ]


@dataclass(frozen=True)
class _Choice:
    """An option of a permission request, and the decision it stands for."""

    option: v2.PermissionOption
    decision: ToolDecision


def _choices(context: AgentContext[Any]) -> list[_Choice]:
    """What the user can answer to a tool call: the proposed rules between once and never.

    The labels say what an option covers and for how long: ACP's ``allow_always`` only says
    that it is more than this call.
    """

    def choice(
        option_id: str, name: str, kind: v2.PermissionOptionKind, decision: ToolDecision
    ) -> _Choice:
        return _Choice(v2.PermissionOption(option_id=option_id, name=name, kind=kind), decision)

    tool = context.tool_name or "unknown"
    choices = [
        choice("allow_once", "Allow once", "allow_once", Approve()),
        choice("deny_once", "Deny once", "reject_once", Deny()),
    ]
    if offers_whole_tool(context.rules, once_only=context.once_only):
        label = whole_tool_label(tool)
        choices.append(choice("allow_always", label, "allow_always", Approve(scope="session")))
    choices.extend(
        choice(f"rule_{index}", rule.label, "allow_always", Approve(rule=rule))
        for index, rule in enumerate(context.rules)
    )
    label = f"Deny every `{tool}` call for this session"
    choices.append(choice("deny_always", label, "reject_always", Deny(scope="session")))
    return choices


def _parse_elicitation_schema(schema: dict[str, Any]) -> v2.ElicitationSchema | None:
    """Validate an MCP form schema as an ACP v2 flat elicitation schema, or None."""
    if schema.get("type") != "object":
        # A single value (e.g. the question tool's answer): one field named
        # "value", whose content then is {"value": ...} (like the OpenCode server)
        schema = {
            "type": "object",
            "properties": {"value": {"title": "Answer", **schema}},
            "required": ["value"],
        }
    try:
        acp_schema = v2.ElicitationSchema.model_validate(schema)
    except ValidationError:
        logger.debug("Schema not expressible as ACP elicitation", schema=schema)
        return None
    if any(isinstance(prop, v2.UnknownPropertySchema) for prop in acp_schema.properties.values()):
        logger.debug("Schema not expressible as ACP elicitation", schema=schema)
        return None
    return acp_schema


class ACPInputProvider(InputProvider):
    """Input provider that uses ACP v2 session requests for user interactions.

    This provider enables tool confirmation and elicitation requests
    through the ACP v2 protocol, allowing clients to interact with agents
    for permission requests and additional input.
    """

    def __init__(self, session: ACPSession) -> None:
        """Initialize ACP input provider.

        Args:
            session: Active ACP session for handling requests
        """
        self.session = session
        # URL elicitations forwarded to the client, awaiting `elicitation/complete`
        self._pending_url_elicitations: set[str] = set()

    def _permission_request(
        self,
        *,
        tool_call_id: str,
        title: str,
        options: list[v2.PermissionOption],
        tool_name: str | None = None,
        raw_input: dict[str, Any] | None = None,
    ) -> v2.RequestPermissionRequest:
        return v2.RequestPermissionRequest(
            session_id=self.session.session_id,
            title=title,
            subject=v2.ToolCallPermissionSubject(
                tool_call=v2.ToolCallUpdate(
                    tool_call_id=tool_call_id,
                    name=given(tool_name),
                    title=title,
                    raw_input=raw_input if raw_input is not None else MISSING,
                )
            ),
            options=options,
        )

    async def get_tool_confirmation(
        self,
        context: AgentContext[Any],
        tool_description: str = "",
    ) -> ToolDecision:
        """Ask the ACP client whether to run a tool call (``session/request_permission``).

        Besides this call, the user can decide for the session, which then answers the
        tool's later calls without asking, or pick a rule the agent's backend proposes. A
        cancelled request (the client cancelled the prompt turn) stops the turn.

        Args:
            context: Current node context with tool_name, tool_call_id, tool_input set
            tool_description: Human-readable description of the tool
        """
        from agentpool.acp_utils import generate_tool_title

        tool_name = context.tool_name or "unknown"
        args = context.tool_input
        # The streaming loop has sent the tool call's start already, so the permission
        # request refers to a call the client knows (its tool_call_id must match).
        if not (tc_id := context.tool_call_id):
            logger.error("No tool_call_id for a permission request", tool_name=tool_name)
            return Deny(stop=True)
        logger.debug("Requesting permission", tool_name=tool_name, tool_call_id=tc_id)
        choices = _choices(context)
        try:
            request = self._permission_request(
                tool_call_id=tc_id,
                tool_name=tool_name,
                title=generate_tool_title(tool_name, args),
                raw_input=args,
                options=[choice.option for choice in choices],
            )
            response = await self.session.request_permission(request)
        except Exception:
            logger.exception("Failed to get tool confirmation")
            return Deny(stop=True)  # Stop rather than run on unasked
        logger.info("Permission response", tool_name=tool_name, outcome=response.outcome.outcome)
        match response.outcome:
            case v2.SelectedPermissionOutcome(option_id=option_id):
                for choice in choices:
                    if choice.option.option_id == option_id:
                        return choice.decision
                logger.warning("Unknown permission option", option_id=option_id)
                return Deny()
            case v2.CancelledPermissionOutcome() | v2.UnknownPermissionOutcome():
                return Deny(stop=True)
            case _ as unreachable:
                assert_never(unreachable)

    def _to_acp_elicitation(
        self, params: types.ElicitRequestParams, tool_call_id: str | None = None
    ) -> v2.CreateElicitationRequest | None:
        """Translate an MCP elicitation into an ACP v2 one, if ACP can express it."""
        match params:
            case types.ElicitRequestURLParams(elicitation_id=elicit_id, message=msg, url=url):
                return v2.UrlElicitationRequest(
                    session_id=self.session.session_id,
                    message=msg,
                    elicitation_id=elicit_id or str(uuid.uuid4()),
                    url=url,
                    tool_call_id=given(tool_call_id),
                )
            case types.ElicitRequestFormParams(requested_schema=schema, message=msg):
                if (acp_schema := _parse_elicitation_schema(schema)) is None:
                    return None
                return v2.FormElicitationRequest(
                    session_id=self.session.session_id,
                    message=msg,
                    requested_schema=acp_schema,
                    tool_call_id=given(tool_call_id),
                )
            case _ as unreachable:
                assert_never(unreachable)

    def _elicitation_fallback(
        self, params: types.ElicitRequestParams
    ) -> ElicitationFallback | None:
        """A form elicitation as a permission request, for clients without elicitation.

        Boolean and enum schemas become options, others accept / decline. A URL has no
        fallback: opening a browser here would happen on the server machine, which is
        not where the user is for remote clients.
        """
        if not isinstance(params, types.ElicitRequestFormParams):
            return None
        schema, message = params.requested_schema, params.message
        if _is_boolean_schema(schema):
            options = _create_boolean_elicitation_options()
            answer = partial(_boolean_answer, schema=schema)
        elif (field := _enum_field(schema)) and (
            enum_choices := _create_enum_elicitation_options(field[1])
        ):
            options = enum_choices
            answer = partial(_enum_answer, name=field[0], schema=field[1])
        else:
            options = [
                v2.PermissionOption(option_id="accept", name="Accept", kind="allow_once"),
                v2.PermissionOption(option_id="decline", name="Decline", kind="reject_once"),
            ]
            answer = _confirmation_answer
        request = self._permission_request(
            tool_call_id=f"elicit_{hash(message)}", title=f"Elicitation: {message}", options=options
        )
        return ElicitationFallback(request, answer)

    async def get_elicitation(
        self,
        params: types.ElicitRequestParams,
        *,
        tool_call_id: str | None = None,
    ) -> types.ElicitResult | types.ErrorData:
        """Get user response to elicitation request.

        Forwarded as ACP ``elicitation/create`` to the clients that support the mode, as
        a permission request to the others (see ``_elicitation_fallback``).

        Args:
            params: MCP elicit request parameters
            tool_call_id: ID of the tool call requesting input, if any

        Returns:
            Elicit result with user's response or error data
        """
        logger.info("Elicitation request", message=params.message)
        try:
            request = self._to_acp_elicitation(params, tool_call_id)
            response = await self.session.create_elicitation(
                request, fallback=self._elicitation_fallback(params)
            )
        except Exception as e:
            logger.exception("Failed to handle elicitation")
            return types.ErrorData(code=types.INTERNAL_ERROR, message=f"Elicitation failed: {e}")
        match response:
            case v2.AcceptElicitationResponse(content=raw_content):
                if isinstance(request, v2.UrlElicitationRequest):
                    self._pending_url_elicitations.add(request.elicitation_id)
                content = raw_content if v2.is_set(raw_content) else None
                return types.ElicitResult(action="accept", content=content)
            case v2.DeclineElicitationResponse():
                return types.ElicitResult(action="decline")
            case v2.CancelElicitationResponse() | v2.UnknownElicitationResponse():
                return types.ElicitResult(action="cancel")
            case _ as unreachable:
                assert_never(unreachable)

    async def elicitation_complete(self, elicitation_id: str) -> None:
        """Tell the client a forwarded URL elicitation finished (``elicitation/complete``)."""
        if elicitation_id not in self._pending_url_elicitations:
            return
        self._pending_url_elicitations.discard(elicitation_id)
        notification = v2.CompleteElicitationNotification(elicitation_id=elicitation_id)
        await self.session.complete_elicitation(notification)


def _confirmation_answer(response: v2.RequestPermissionResponse) -> v2.CreateElicitationResponse:
    """The elicitation's answer for an accept / decline choice."""
    match response.outcome:
        case v2.SelectedPermissionOutcome(option_id="accept"):
            return v2.AcceptElicitationResponse(content={})
        case v2.SelectedPermissionOutcome():
            return v2.DeclineElicitationResponse()
        case v2.CancelledPermissionOutcome() | v2.UnknownPermissionOutcome():
            return v2.CancelElicitationResponse()
        case _ as unreachable:
            assert_never(unreachable)


def _boolean_answer(
    response: v2.RequestPermissionResponse, schema: dict[str, Any]
) -> v2.CreateElicitationResponse:
    """The elicitation's answer for a yes / no choice."""
    match response.outcome:
        case v2.SelectedPermissionOutcome(option_id="false" | "true" as option_id):
            properties = schema.get("properties", {}) if schema.get("type") == "object" else {}
            name = next(iter(properties)) if len(properties) == 1 else "value"
            return v2.AcceptElicitationResponse(content={name: option_id == "true"})
        case _:
            return v2.CancelElicitationResponse()


def _enum_answer(
    response: v2.RequestPermissionResponse, name: str | None, schema: dict[str, Any]
) -> v2.CreateElicitationResponse:
    """The elicitation's answer for a choice between the values of an enum.

    Args:
        response: The client's choice
        name: Property the form asks for (the answer's key), None for a bare enum
        schema: Schema of the enum (``enum`` or ``oneOf`` hold the values)
    """
    match response.outcome:
        case v2.SelectedPermissionOutcome(option_id="cancel"):
            return v2.CancelElicitationResponse()
        case v2.SelectedPermissionOutcome(option_id=option_id):
            values = [choice.value for choice in enum_options(schema) or []]
            match option_id.split("_", 2):  # "enum", index, value
                case ["enum", index, _] if index.isdecimal() and int(index) < len(values):
                    return v2.AcceptElicitationResponse(
                        content={name or "value": values[int(index)]}
                    )
            logger.warning("Failed to parse enum option_id", option_id=option_id)
            return v2.CancelElicitationResponse()
        case v2.CancelledPermissionOutcome() | v2.UnknownPermissionOutcome():
            return v2.CancelElicitationResponse()
        case _ as unreachable:
            assert_never(unreachable)
