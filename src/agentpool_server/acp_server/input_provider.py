"""ACP v2 input provider for agent interactions (permissions and elicitation)."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, assert_never
import uuid

from aclientp.schema import v2
from mcp import types
from pydantic import MISSING, ValidationError

from agentpool.log import get_logger
from agentpool.tools.decisions import Approve, Deny, offers_whole_tool, whole_tool_label
from agentpool.ui.base import InputProvider
from agentpool.ui.elicitation import enum_options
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


_NOT_ANSWERED = v2.RequestPermissionResponse(outcome=v2.CancelledPermissionOutcome())
"""An elicitation asked as a permission request that nobody answered: not an answer."""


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

    async def _request_permission(
        self,
        *,
        tool_call_id: str,
        title: str,
        options: list[v2.PermissionOption],
        tool_name: str | None = None,
        raw_input: dict[str, Any] | None = None,
        unanswered: v2.RequestPermissionResponse | None = None,
    ) -> v2.RequestPermissionResponse:
        """Ask the user; ``unanswered``: the answer if no connection answers in time."""
        request = v2.RequestPermissionRequest(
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
        return await self.session.request_permission(request, refusal=unanswered)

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
            response = await self._request_permission(
                tool_call_id=tc_id,
                tool_name=tool_name,
                title=generate_tool_title(tool_name, args),
                raw_input=args,
                options=[choice.option for choice in choices],
            )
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
        """Translate an MCP elicitation into an ACP v2 one, if the client supports that mode."""
        caps = self.session.client_capabilities.elicitation
        if not v2.is_set(caps) or caps is None:
            return None
        match params:
            case types.ElicitRequestURLParams(elicitation_id=elicit_id, message=msg, url=url):
                if not v2.is_set(caps.url) or caps.url is None:
                    return None
                elicit_id = elicit_id or str(uuid.uuid4())
                return v2.UrlElicitationRequest(
                    session_id=self.session.session_id,
                    message=msg,
                    elicitation_id=elicit_id,
                    url=url,
                    tool_call_id=given(tool_call_id),
                )
            case types.ElicitRequestFormParams(requested_schema=schema, message=msg):
                if not v2.is_set(caps.form) or caps.form is None:
                    return None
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

    async def get_elicitation(  # noqa: PLR0911
        self,
        params: types.ElicitRequestParams,
        *,
        tool_call_id: str | None = None,
    ) -> types.ElicitResult | types.ErrorData:
        """Get user response to elicitation request.

        Forwarded as ACP ``elicitation/create`` if the client supports the mode.
        Otherwise boolean and enum schemas are approximated via permission options,
        and other schemas fall back to accept/decline.

        Args:
            params: MCP elicit request parameters
            tool_call_id: ID of the tool call requesting input, if any

        Returns:
            Elicit result with user's response or error data
        """
        try:
            if request := self._to_acp_elicitation(params, tool_call_id):
                acp_response = await self.session.create_elicitation(request)
                match acp_response:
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
            # Handle URL mode elicitation (OAuth, credentials, payments)
            match params:
                case types.ElicitRequestURLParams(message=message, url=url):
                    # Opening a browser here would happen on the server machine, which
                    # is not where the user is for remote clients.
                    msg = "Declining URL elicitation: client does not support URL elicitation"
                    logger.info(msg, message=message, url=url)
                    return types.ElicitResult(action="decline")
                case types.ElicitRequestFormParams(requested_schema=schema, message=message):
                    logger.info("Elicitation request", message=message, schema=schema)
                    tc_id = f"elicit_{hash(message)}"
                    title = f"Elicitation: {message}"
                    if _is_boolean_schema(schema):
                        options: list[v2.PermissionOption] | None = (
                            _create_boolean_elicitation_options()
                        )
                        response = await self._request_permission(
                            tool_call_id=tc_id,
                            title=title,
                            options=options,
                            unanswered=_NOT_ANSWERED,
                        )
                        return self._handle_boolean_elicitation_response(response, schema)
                    if (field := _enum_field(schema)) and (
                        options := _create_enum_elicitation_options(field[1])
                    ):
                        response = await self._request_permission(
                            tool_call_id=tc_id,
                            title=title,
                            options=options,
                            unanswered=_NOT_ANSWERED,
                        )
                        return _handle_enum_elicitation_response(response, *field)

                    options = [
                        v2.PermissionOption(option_id="accept", name="Accept", kind="allow_once"),
                        v2.PermissionOption(
                            option_id="decline", name="Decline", kind="reject_once"
                        ),
                    ]
                    response = await self._request_permission(
                        tool_call_id=tc_id,
                        title=title,
                        options=options,
                        unanswered=_NOT_ANSWERED,
                    )

                    match response.outcome:
                        case v2.SelectedPermissionOutcome(option_id="accept"):
                            return types.ElicitResult(action="accept", content={})
                        case v2.SelectedPermissionOutcome():
                            return types.ElicitResult(action="decline")
                        case v2.CancelledPermissionOutcome() | v2.UnknownPermissionOutcome():
                            return types.ElicitResult(action="cancel")
                        case _ as unreachable:
                            assert_never(unreachable)
                case _ as unreachable:
                    assert_never(unreachable)

        except Exception as e:
            logger.exception("Failed to handle elicitation")
            return types.ErrorData(code=types.INTERNAL_ERROR, message=f"Elicitation failed: {e}")

    async def elicitation_complete(self, elicitation_id: str) -> None:
        """Tell the client a forwarded URL elicitation finished (``elicitation/complete``)."""
        if elicitation_id not in self._pending_url_elicitations:
            return
        self._pending_url_elicitations.discard(elicitation_id)
        notification = v2.CompleteElicitationNotification(elicitation_id=elicitation_id)
        await self.session.complete_elicitation(notification)

    def _handle_boolean_elicitation_response(
        self, response: v2.RequestPermissionResponse, schema: dict[str, Any]
    ) -> types.ElicitResult | types.ErrorData:
        """Handle ACP response for boolean elicitation."""
        match response.outcome:
            case v2.SelectedPermissionOutcome(option_id="false" | "true" as option_id):
                val = option_id == "true"
                if schema.get("type") == "object":
                    properties = schema.get("properties", {})
                    if len(properties) == 1:
                        prop_name = next(iter(properties.keys()))
                        return types.ElicitResult(action="accept", content={prop_name: val})
                return types.ElicitResult(action="accept", content={"value": val})
            case _:
                return types.ElicitResult(action="cancel")


def _handle_enum_elicitation_response(
    response: v2.RequestPermissionResponse, name: str | None, schema: dict[str, Any]
) -> types.ElicitResult | types.ErrorData:
    """Handle ACP response for enum elicitation.

    Args:
        response: The client's choice
        name: Property the form asks for (the answer's key), None for a bare enum
        schema: Schema of the enum (``enum`` or ``oneOf`` hold the values)
    """
    match response.outcome:
        case v2.SelectedPermissionOutcome(option_id="cancel"):
            return types.ElicitResult(action="cancel")
        case v2.SelectedPermissionOutcome(option_id=option_id) if option_id.startswith("enum_"):
            try:
                parts = option_id.split("_", 2)  # Split into ["enum", index, value]
                if len(parts) >= 3:  # noqa: PLR2004
                    enum_index = int(parts[1])
                    enum_values = [choice.value for choice in enum_options(schema) or []]
                    if 0 <= enum_index < len(enum_values):
                        selected_value = enum_values[enum_index]
                        return types.ElicitResult(
                            action="accept", content={name or "value": selected_value}
                        )
            except ValueError, IndexError:
                pass
            logger.warning("Failed to parse enum option_id", option_id=option_id)
            return types.ElicitResult(action="cancel")
        case v2.SelectedPermissionOutcome(option_id=option_id):
            logger.warning("Failed to parse enum option_id", option_id=option_id)
            return types.ElicitResult(action="cancel")
        case v2.CancelledPermissionOutcome() | v2.UnknownPermissionOutcome():
            return types.ElicitResult(action="cancel")
        case _ as unreachable:
            assert_never(unreachable)
