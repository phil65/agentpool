"""Permissions and forms: user interactions requested by running agents.

* Tool confirmations become V2 permission requests (``permission.asked``), answered via
  ``POST /api/session/{id}/permission/{requestID}/reply``. "always" replies are saved as
  project-level rules (``/api/permission/saved``) and auto-approve later requests.
* MCP elicitations and structured/text input requests become V2 forms (``form.created``),
  answered via ``POST /api/session/{id}/form/{formID}/reply``. One field per property:
  ``title`` / ``description`` as given, enums (``enum``, titled ``oneOf``, arrays of
  ``enum`` / ``anyOf``) as options. The ``agentpool/allowCustom`` flag becomes the field's
  ``custom`` (pick an option or type your own answer). Forms of choices that all allow a
  custom answer are OpenCode questions (``metadata.kind == "question"``, the question tool's
  picker), others MCP elicitations (``"mcp-elicitation"``). Replies are validated like
  OpenCode does: an answer outside a closed option list is rejected (400), the form stays
  pending.
"""

import asyncio
from dataclasses import dataclass, field
import fnmatch
import json
from typing import TYPE_CHECKING, Any, Literal, assert_never

import anyio
from mcp import types
from pydantic import BaseModel, TypeAdapter, ValidationError

from agentpool.log import get_logger
from agentpool.tools.decisions import Approve, Deny
from agentpool.ui.base import InputProvider
from agentpool.ui.elicitation import allows_custom_answer, enum_options
from agentpool.utils import identifiers
from agentpool.utils.time_utils import now_ms
from agentpool_config.storage import DATA_DIR
from agentpool_server.opencode_v2_server.diffs import file_diff
from agentpool_server.opencode_v2_server.events import build_event
from agentpool_server.opencode_v2_server.tool_display import (
    display_input,
    display_name,
    permission_action,
)
from opencode_v2_sdk.models import (
    FormBooleanField,
    FormCancelled,
    FormCancelledData,
    FormCreated,
    FormCreatedData,
    FormDetail,
    FormExternalField,
    FormInfo,
    FormInfo1,
    FormIntegerField,
    FormMultiselectField,
    FormNumberField,
    FormOption,
    FormReplied,
    FormRepliedData,
    FormStateVariant0,
    FormStateVariant1,
    FormStateVariant2,
    FormStringField,
    PermissionAsked,
    PermissionAskedData,
    PermissionReplied,
    PermissionRepliedData,
    PermissionRequest,
    PermissionSavedInfo,
    PermissionSavedInfoTime,
    PermissionSourceTool,
)


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from agentpool.agents.context import AgentContext
    from agentpool.messaging.context import NodeContext
    from agentpool.tools.decisions import ToolDecision


logger = get_logger(__name__)

type FormField = (
    FormStringField
    | FormNumberField
    | FormIntegerField
    | FormBooleanField
    | FormMultiselectField
    | FormExternalField
)
type FormAnswerValue = str | float | bool | list[str]
type FormAnswer = dict[str, FormAnswerValue]
type PermissionDecision = Literal["once", "always", "reject"]
type Publisher = Callable[[BaseModel, str], None]
"""Publishes a (non-session) event: ``(event, event_type)``."""

DEFAULT_SAVED_PERMISSIONS_FILE = DATA_DIR / "opencode-v2" / "permissions.json"
_SAVED_ADAPTER: TypeAdapter[list[PermissionSavedInfo]] = TypeAdapter(list[PermissionSavedInfo])


class InteractionError(Exception):
    """A permission or form could not be found or answered."""


class FormSettledError(InteractionError):
    """The form was already answered or cancelled."""


class InvalidFormAnswerError(InteractionError):
    """The answer doesn't fit the form (unknown field, missing value, closed option list)."""


class InteractionCancelledError(Exception):
    """A pending form was cancelled by the user."""


# --- permissions ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PermissionAnswer:
    """The answer to a permission request."""

    decision: PermissionDecision
    message: str | None = None
    """The user's word to the model (with a ``reject``)."""
    cancelled: bool = False
    """Rejected because the session's turn was interrupted, not by the user."""
    from_rule: bool = False
    """Given by a saved rule, without asking."""


@dataclass
class PendingPermission:
    """A permission request awaiting a decision."""

    request: PermissionRequest
    project_id: str
    future: asyncio.Future[PermissionAnswer]
    agent_rule: bool = False
    """``save`` describes a rule the agent's backend keeps itself: none is saved here."""


@dataclass
class PermissionRegistry:
    """Pending permission requests and saved (always-allow) rules."""

    publish: Publisher
    saved_file: Path = DEFAULT_SAVED_PERMISSIONS_FILE
    pending: dict[str, PendingPermission] = field(default_factory=dict)
    saved: list[PermissionSavedInfo] = field(default_factory=list)
    _loaded: bool = False
    _file_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)
    """Guards the rules file: a load completes before anyone reads or writes the rules,
    and writes don't interleave."""

    async def load(self) -> None:
        """Load saved rules from disk (once; concurrent callers wait for it)."""
        async with self._file_lock:
            if self._loaded:
                return
            path = anyio.Path(self.saved_file)
            if await path.exists():
                try:
                    text = await path.read_text(encoding="utf-8")
                    self.saved = _SAVED_ADAPTER.validate_json(text)
                except ValidationError, OSError:
                    logger.warning("Could not read saved permissions", path=str(self.saved_file))
            self._loaded = True

    async def _store(self) -> None:
        async with self._file_lock:
            path = anyio.Path(self.saved_file)
            await path.parent.mkdir(parents=True, exist_ok=True)
            # The rules as they are when this write runs (a later change writes again)
            data = _SAVED_ADAPTER.dump_json(self.saved, by_alias=True, exclude_none=True)
            await path.write_bytes(data)

    def is_saved(self, project_id: str, action: str, resources: list[str]) -> bool:
        """Whether a saved rule allows the action on all resources."""
        rules = [r for r in self.saved if r.project_id == project_id and r.action == action]
        return bool(rules) and all(
            any(fnmatch.fnmatch(res, rule.resource) for rule in rules) for res in resources
        )

    async def ask(
        self,
        *,
        session_id: str,
        project_id: str,
        directory: str,
        action: str,
        resources: list[str],
        save: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        source: PermissionSourceTool | None = None,
        message: str | None = None,
        request_id: str | None = None,
        agent_rule: bool = False,
    ) -> PermissionAnswer:
        """Create a permission request and wait for the decision.

        With ``agent_rule``, ``save`` describes what "always" allows, and the caller has the
        agent's backend keep that rule.
        """
        await self.load()
        if self.is_saved(project_id, action, resources):
            return PermissionAnswer("always", from_rule=True)
        request = self.create(
            session_id=session_id,
            project_id=project_id,
            directory=directory,
            action=action,
            resources=resources,
            save=save,
            metadata=metadata,
            source=source,
            message=message,
            request_id=request_id,
        )
        pending = self.pending[request.id]
        pending.agent_rule = agent_rule
        try:
            return await pending.future
        finally:
            self.pending.pop(request.id, None)

    def create(
        self,
        *,
        session_id: str,
        project_id: str,
        directory: str,
        action: str,
        resources: list[str],
        save: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        source: PermissionSourceTool | None = None,
        message: str | None = None,
        request_id: str | None = None,
    ) -> PermissionRequest:
        """Register a permission request and publish ``permission.asked``."""
        request = PermissionRequest(
            id=request_id or identifiers.ascending("permission"),
            session_id=session_id,
            action=action,
            resources=resources,
            save=save,
            metadata=metadata,
            source=source,
            message=message,
        )
        future: asyncio.Future[PermissionAnswer] = asyncio.get_running_loop().create_future()
        self.pending[request.id] = PendingPermission(
            request=request, project_id=project_id, future=future
        )
        data = PermissionAskedData.model_validate(request.model_dump(by_alias=True))
        self.publish(_event(PermissionAsked, data, directory), "permission.asked")
        return request

    async def reply(
        self,
        session_id: str,
        request_id: str,
        decision: PermissionDecision,
        directory: str,
        message: str | None = None,
    ) -> None:
        """Answer a pending permission request.

        Raises:
            InteractionError: If the request is unknown or already answered
        """
        await self.load()
        # No await from here until the request is answered and removed: a concurrent
        # reply finds it gone instead of answering it twice.
        pending = self.pending.get(request_id)
        if pending is None or pending.request.session_id != session_id:
            msg = f"Permission request {request_id} not found"
            raise InteractionError(msg)
        if pending.future.done():
            msg = f"Permission request {request_id} was already answered"
            raise InteractionError(msg)
        del self.pending[request_id]
        saves = decision == "always" and not pending.agent_rule
        if saves:
            self._add_rules(pending)
        pending.future.set_result(PermissionAnswer(decision, message))
        data = PermissionRepliedData(session_id=session_id, request_id=request_id, reply=decision)
        self.publish(_event(PermissionReplied, data, directory), "permission.replied")
        if saves:
            await self._store()

    def _add_rules(self, pending: PendingPermission) -> None:
        now = now_ms()
        for resource in pending.request.save or pending.request.resources:
            exists = any(
                r.project_id == pending.project_id
                and r.action == pending.request.action
                and r.resource == resource
                for r in self.saved
            )
            if not exists:
                self.saved.append(
                    PermissionSavedInfo(
                        id=identifiers.ascending("permission"),
                        project_id=pending.project_id,
                        action=pending.request.action,
                        resource=resource,
                        time=PermissionSavedInfoTime(created=now, updated=now),
                    )
                )

    async def update_saved(
        self, rule_id: str, *, action: str | None, resource: str | None
    ) -> PermissionSavedInfo:
        """Update a saved rule.

        Raises:
            InteractionError: If the rule does not exist
        """
        await self.load()
        for index, rule in enumerate(self.saved):
            if rule.id == rule_id:
                time = rule.time.model_copy(update={"updated": now_ms()})
                updated = rule.model_copy(
                    update={
                        "action": action if action is not None else rule.action,
                        "resource": resource if resource is not None else rule.resource,
                        "time": time,
                    }
                )
                self.saved[index] = updated
                await self._store()
                return updated
        msg = f"Saved permission {rule_id} not found"
        raise InteractionError(msg)

    async def remove_saved(self, rule_id: str) -> None:
        """Remove a saved rule (no-op if unknown)."""
        await self.load()
        self.saved = [r for r in self.saved if r.id != rule_id]
        await self._store()

    def for_session(self, session_id: str) -> list[PermissionRequest]:
        """Pending requests of one session."""
        return [p.request for p in self.pending.values() if p.request.session_id == session_id]

    def cancel_session(self, session_id: str) -> None:
        """Reject all pending requests of a session (e.g. on interrupt) and drop them."""
        for request_id, pending in list(self.pending.items()):
            if pending.request.session_id != session_id:
                continue
            del self.pending[request_id]
            if not pending.future.done():
                pending.future.set_result(PermissionAnswer("reject", cancelled=True))


# --- forms ---------------------------------------------------------------------------------


@dataclass
class PendingForm:
    """A form awaiting an answer."""

    form: FormInfo
    directory: str
    future: asyncio.Future[FormAnswer]


MAX_SETTLED_FORMS = 256
"""Number of answered/cancelled forms kept for ``GET .../form/{id}``."""


@dataclass
class FormRegistry:
    """Pending forms (and recently settled ones)."""

    publish: Publisher
    pending: dict[str, PendingForm] = field(default_factory=dict)
    settled: dict[str, FormDetail] = field(default_factory=dict)

    def _settle(self, form: FormInfo, state: FormStateVariant1 | FormStateVariant2) -> None:
        detail = FormDetail.model_validate({
            **form.model_dump(by_alias=True, exclude_none=True),
            "state": state.model_dump(),
        })
        self.settled[form.id] = detail
        while len(self.settled) > MAX_SETTLED_FORMS:
            self.settled.pop(next(iter(self.settled)))

    def detail(self, session_id: str, form_id: str) -> FormDetail | None:
        """Form with its state (pending, answered or cancelled)."""
        if (pending := self.pending.get(form_id)) is not None:
            if pending.form.session_id != session_id:
                return None
            return FormDetail.model_validate({
                **pending.form.model_dump(by_alias=True, exclude_none=True),
                "state": FormStateVariant0().model_dump(),
            })
        detail = self.settled.get(form_id)
        return detail if detail is not None and detail.session_id == session_id else None

    def create(
        self,
        *,
        session_id: str,
        directory: str,
        title: str,
        fields: list[FormField],
        metadata: dict[str, Any] | None = None,
        form_id: str | None = None,
    ) -> PendingForm:
        """Register a form and publish ``form.created``."""
        form = FormInfo(
            id=form_id or identifiers.ascending("form"),
            session_id=session_id,
            title=title,
            metadata=metadata,
            fields=fields,
        )
        future: asyncio.Future[FormAnswer] = asyncio.get_running_loop().create_future()
        # Forms created through the API have no awaiting caller: mark exceptions retrieved.
        future.add_done_callback(lambda f: None if f.cancelled() else f.exception())
        pending = PendingForm(form=form, directory=directory, future=future)
        self.pending[form.id] = pending
        event_form = FormInfo1.model_validate(form.model_dump(by_alias=True, exclude_none=True))
        self.publish(
            _event(FormCreated, FormCreatedData(form=event_form), directory), "form.created"
        )
        return pending

    async def ask(
        self,
        *,
        session_id: str,
        directory: str,
        title: str,
        fields: list[FormField],
        metadata: dict[str, Any] | None = None,
    ) -> FormAnswer:
        """Create a form and wait for the answer.

        Raises:
            InteractionCancelledError: If the form gets cancelled
        """
        pending = self.create(
            session_id=session_id,
            directory=directory,
            title=title,
            fields=fields,
            metadata=metadata,
        )
        try:
            return await pending.future
        finally:
            self.pending.pop(pending.form.id, None)

    def reply(self, session_id: str, form_id: str, answer: FormAnswer) -> None:
        """Answer a pending form.

        Raises:
            InvalidFormAnswerError: If the answer doesn't fit the form (it stays pending)
            InteractionError: If the form is unknown or already answered
        """
        pending = self._get(session_id, form_id)
        if (problem := validate_answer(pending.form.fields, answer)) is not None:
            raise InvalidFormAnswerError(problem)
        pending.future.set_result(answer)
        self.pending.pop(form_id, None)
        self._settle(pending.form, FormStateVariant1(answer=answer))
        data = FormRepliedData(id=form_id, session_id=session_id, answer=answer)
        self.publish(_event(FormReplied, data, pending.directory), "form.replied")

    def cancel(self, session_id: str, form_id: str) -> None:
        """Cancel a pending form.

        Raises:
            InteractionError: If the form is unknown or already answered
        """
        pending = self._get(session_id, form_id)
        pending.future.set_exception(InteractionCancelledError(form_id))
        self.pending.pop(form_id, None)
        self._settle(pending.form, FormStateVariant2())
        data = FormCancelledData(id=form_id, session_id=session_id)
        self.publish(_event(FormCancelled, data, pending.directory), "form.cancelled")

    def _get(self, session_id: str, form_id: str) -> PendingForm:
        pending = self.pending.get(form_id)
        if pending is None and form_id in self.settled:
            msg = f"Form {form_id} was already settled"
            raise FormSettledError(msg)
        if pending is None or pending.form.session_id != session_id:
            msg = f"Form {form_id} not found"
            raise InteractionError(msg)
        if pending.future.done():
            msg = f"Form {form_id} was already answered"
            raise InteractionError(msg)
        return pending

    def for_session(self, session_id: str) -> list[FormInfo]:
        """Pending forms of one session."""
        return [p.form for p in self.pending.values() if p.form.session_id == session_id]

    def cancel_session(self, session_id: str) -> None:
        """Cancel all pending forms of a session."""
        for form_id, pending in list(self.pending.items()):
            if pending.form.session_id == session_id and not pending.future.done():
                self.cancel(session_id, form_id)


def _event[E: BaseModel](event_cls: type[E], data: BaseModel, directory: str) -> E:
    return build_event(event_cls, data, directory=directory)


# --- JSON schema <-> form fields -----------------------------------------------------------


def _options(schema: dict[str, Any]) -> list[FormOption] | None:
    options = enum_options(schema)
    if options is None:
        return None
    return [
        FormOption(value=o.value, label=o.title, description=o.description or None) for o in options
    ]


def schema_to_field(key: str, schema: dict[str, Any], *, required: bool) -> FormField | None:  # noqa: PLR0911
    """Convert one JSON schema property into a form field (None if unsupported).

    ``title`` is the question's header, ``description`` the question; enum options keep
    their titles and descriptions; the ``agentpool/allowCustom`` flag becomes ``custom``.
    """
    title = schema.get("title")
    description = schema.get("description")
    custom = allows_custom_answer(schema)
    match schema:
        case {"type": "array"}:
            if (options := _options(schema)) is None:
                return None
            default = schema.get("default")
            return FormMultiselectField(
                key=key,
                title=title,
                description=description,
                required=required,
                options=options,
                custom=custom,
                min_items=schema.get("minItems"),
                max_items=schema.get("maxItems"),
                default=[str(v) for v in default] if isinstance(default, list) else None,
            )
        case _ if schema.get("type", "string") == "string" and (options := _options(schema)):
            return FormStringField(
                key=key,
                title=title,
                description=description,
                required=required,
                options=options,
                custom=custom,
                default=str(schema["default"]) if "default" in schema else None,
            )
        case {"type": "string"}:
            fmt = schema.get("format")
            return FormStringField(
                key=key,
                title=title,
                description=description,
                required=required,
                format=fmt if fmt in {"email", "uri", "date", "date-time"} else None,
                min_length=schema.get("minLength"),
                max_length=schema.get("maxLength"),
                pattern=schema.get("pattern"),
                default=schema.get("default"),
            )
        case {"type": "number"}:
            return FormNumberField(
                key=key,
                title=title,
                description=description,
                required=required,
                minimum=schema.get("minimum"),
                maximum=schema.get("maximum"),
                default=schema.get("default"),
            )
        case {"type": "integer"}:
            return FormIntegerField(
                key=key,
                title=title,
                description=description,
                required=required,
                minimum=schema.get("minimum"),
                maximum=schema.get("maximum"),
                default=schema.get("default"),
            )
        case {"type": "boolean"}:
            return FormBooleanField(
                key=key,
                title=title,
                description=description,
                required=required,
                default=schema.get("default"),
            )
        case _:
            return None


def object_schema_to_fields(schema: dict[str, Any]) -> list[FormField] | None:
    """Convert an object JSON schema into form fields (None if any property is unsupported)."""
    properties: dict[str, Any] = schema.get("properties", {})
    required = set(schema.get("required", []))
    fields: list[FormField] = []
    for key, prop in properties.items():
        if not isinstance(prop, dict):
            return None
        converted = schema_to_field(key, prop, required=key in required)
        if converted is None:
            return None
        fields.append(converted)
    return fields or None


# --- answers -------------------------------------------------------------------------------


def _active(field: FormField, answer: FormAnswer) -> bool:
    """Whether a field's ``when`` conditions hold (an unanswered reference: they don't)."""
    if isinstance(field, FormExternalField) or not field.when:
        return True
    for when in field.when:
        value = answer.get(when.key)
        if value is None:
            return False
        hit = when.value in value if isinstance(value, list) else value == when.value
        if hit != (when.op == "eq"):
            return False
    return True


def _field_problem(field: FormField, value: FormAnswerValue) -> str | None:  # noqa: PLR0911
    """What is wrong with one answer value (None: fine)."""
    key = field.key
    match field:
        case FormStringField():
            if not isinstance(value, str):
                return f"Expected string for form field: {key}"
            if field.required and not value:
                return f"Missing required form field: {key}"
            if field.min_length is not None and len(value) < field.min_length:
                return f"Form field is too short: {key}"
            if field.max_length is not None and len(value) > field.max_length:
                return f"Form field is too long: {key}"
            closed = field.options is not None and not field.custom
            if closed and value not in {o.value for o in field.options or []}:
                return f"Invalid option for form field: {key}"
        case FormMultiselectField():
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                return f"Expected string array for form field: {key}"
            if field.required and not value:
                return f"Missing required form field: {key}"
            if field.min_items is not None and len(value) < field.min_items:
                return f"Too few selections for form field: {key}"
            if field.max_items is not None and len(value) > field.max_items:
                return f"Too many selections for form field: {key}"
            if not field.custom and not set(value) <= {o.value for o in field.options}:
                return f"Invalid option for form field: {key}"
        case FormNumberField() | FormIntegerField():
            if isinstance(value, bool) or not isinstance(value, int | float):
                return f"Expected number for form field: {key}"
            if isinstance(field, FormIntegerField) and not float(value).is_integer():
                return f"Expected integer for form field: {key}"
        case FormBooleanField():
            if not isinstance(value, bool):
                return f"Expected boolean for form field: {key}"
        case FormExternalField():
            if value is not True:
                return f"External form field must be acknowledged: {key}"
    return None


def validate_answer(fields: list[FormField], answer: FormAnswer) -> str | None:
    """What is wrong with a form answer, None if it fits (OpenCode's ``validateAnswer``).

    Answers outside the options of a field without ``custom`` are rejected; with
    ``custom`` (the ``agentpool/allowCustom`` flag) any text is an answer.
    """
    by_key = {f.key: f for f in fields}
    if unknown := next((key for key in answer if key not in by_key), None):
        return f"Unknown form field: {unknown}"
    for form_field in fields:
        value = answer.get(form_field.key)
        active = _active(form_field, answer)
        if value is None:
            required = isinstance(form_field, FormExternalField) or bool(form_field.required)
            if required and active:
                return f"Missing required form field: {form_field.key}"
            continue
        if not active:
            return f"Form field is not active: {form_field.key}"
        if (problem := _field_problem(form_field, value)) is not None:
            return problem
    return None


def _is_question(fields: list[FormField]) -> bool:
    """Whether a form is a set of OpenCode questions: choices that allow own answers.

    OpenCode's question picker always offers "type your own answer", so forms with closed
    option lists, numbers, booleans or links go to the generic elicitation form instead.
    """
    return all(
        isinstance(f, FormStringField | FormMultiselectField) and f.options and f.custom
        for f in fields
    )


# --- input provider ------------------------------------------------------------------------


@dataclass
class SessionInputProvider(InputProvider):
    """Input provider routing a session's interactions to V2 permissions and forms."""

    session_id: str
    project_id: str
    directory: str
    permissions: PermissionRegistry
    forms: FormRegistry
    tool_message_id: Callable[[str], str | None] = field(default=lambda _call_id: None)
    """Resolves the assistant message ID of a tool call (for the permission source)."""

    async def get_tool_confirmation(
        self,
        context: AgentContext[Any],
        tool_description: str = "",
    ) -> ToolDecision:
        """Ask for tool confirmation via a V2 permission request.

        OpenCode's "Allow always" is for good, for the project: it applies the first rule
        for good the agent's backend proposes, else it allows the whole tool. Its clients
        have no choice for the session.
        """
        tool_name = context.tool_name or "unknown"
        args = context.tool_input
        preview = ", ".join(f"{k}={v!r}" for k, v in list(args.items())[:3])
        resource = _permission_resource(args)
        source = None
        if context.tool_call_id and (msg_id := self.tool_message_id(context.tool_call_id)):
            source = PermissionSourceTool(message_id=msg_id, id=context.tool_call_id)
        message = tool_description or f"{tool_name}({preview})"
        metadata = _json_safe(args)
        if (files := await _change_preview(tool_name, args, self.directory)) is not None:
            metadata["files"] = files
        rule = next((rule for rule in context.rules if rule.lifetime == "always"), None)
        try:
            answer = await self.permissions.ask(
                session_id=self.session_id,
                project_id=self.project_id,
                directory=self.directory,
                action=permission_action(tool_name),
                resources=[resource],
                save=(
                    None
                    if context.once_only
                    else ["*"]
                    if rule is None
                    else [f"{rule.subject} {rule.where}".rstrip()]
                ),
                agent_rule=rule is not None,
                metadata=metadata,
                source=source,
                message=message,
            )
        except asyncio.CancelledError:
            return Deny(stop=True)
        match answer:
            case PermissionAnswer(decision="reject", cancelled=True):
                return Deny(stop=True)
            case PermissionAnswer(decision="reject", message=reason):
                return Deny(message=reason)
            case PermissionAnswer(decision="always", from_rule=False) if rule is not None:
                return Approve(rule=rule)
            case _:  # "always" is kept as a rule by the registry (wider than the session)
                return Approve()

    async def get_elicitation(
        self,
        params: types.ElicitRequestParams,
        *,
        tool_call_id: str | None = None,
    ) -> types.ElicitResult | types.ErrorData:
        """Answer an MCP elicitation through a V2 form.

        Choice forms whose options all allow custom answers are shown as OpenCode questions
        (``kind: "question"``, linked to the tool call), other forms as MCP elicitations.
        A dismissed form is ``cancel``; values come back as answered (custom text included).
        """
        match params:
            case types.ElicitRequestURLParams(message=message, url=url):
                fields: list[FormField] = [
                    FormExternalField(key="url", url=url, title=message or "Open URL")
                ]
                single = False
            case types.ElicitRequestFormParams(requested_schema=schema, message=message):
                single = schema.get("type") != "object"
                converted = (
                    object_schema_to_fields(dict(schema))
                    if not single
                    else _single(schema_to_field("value", dict(schema), required=True))
                )
                if converted is None:
                    logger.info("Unsupported elicitation schema", schema=schema)
                    return types.ElicitResult(action="decline")
                fields = converted
            case _ as unreachable:
                assert_never(unreachable)
        title, metadata = self._form_head(params.message, fields, tool_call_id)
        try:
            answer = await self.forms.ask(
                session_id=self.session_id,
                directory=self.directory,
                title=title,
                fields=fields,
                metadata=metadata,
            )
        except InteractionCancelledError:
            return types.ElicitResult(action="cancel")
        except asyncio.CancelledError:
            return types.ElicitResult(action="cancel")
        if isinstance(params, types.ElicitRequestURLParams):
            return types.ElicitResult(action="accept")
        content = {"value": answer.get("value")} if single else dict(answer)
        return types.ElicitResult(action="accept", content=content)

    def _form_head(
        self, message: str, fields: list[FormField], tool_call_id: str | None
    ) -> tuple[str, dict[str, Any]]:
        """Title and metadata of an elicitation form.

        The metadata ``kind`` picks the client's picker (OpenCode's web app shows only
        known kinds). Questions are titled "Questions" like OpenCode's question tool, the
        message follows as ``metadata.message`` unless a question already says it.
        """
        metadata: dict[str, Any] = {"source": "elicitation"}
        if tool_call_id:
            metadata["toolCallID"] = tool_call_id
        if not _is_question(fields):
            return message, metadata | {"kind": "mcp-elicitation"}
        metadata["kind"] = "question"
        if tool_call_id and (message_id := self.tool_message_id(tool_call_id)):
            metadata["tool"] = {"messageID": message_id, "id": tool_call_id}
        asked = {f.description or f.title for f in fields if not isinstance(f, FormExternalField)}
        if message and message not in asked:
            metadata["message"] = message
        return "Questions", metadata

    async def get_text_input(self, context: NodeContext[Any], prompt: str) -> str:
        """Ask for free text through a single-field form."""
        answer = await self.forms.ask(
            session_id=self.session_id,
            directory=self.directory,
            title=prompt,
            fields=[FormStringField(key="value", required=True)],
        )
        return str(answer.get("value", ""))

    async def get_structured_input(
        self,
        context: NodeContext[Any],
        prompt: str,
        output_type: type[BaseModel],
    ) -> BaseModel:
        """Ask for structured input through a form built from the model's schema.

        Raises:
            ValueError: If the model schema can't be expressed as a form
        """
        fields = object_schema_to_fields(output_type.model_json_schema())
        if fields is None:
            msg = f"Cannot build a form for {output_type.__name__}"
            raise ValueError(msg)
        answer = await self.forms.ask(
            session_id=self.session_id, directory=self.directory, title=prompt, fields=fields
        )
        return output_type.model_validate(answer)


def _single(converted: FormField | None) -> list[FormField] | None:
    return [converted] if converted is not None else None


def _permission_resource(args: dict[str, Any]) -> str:
    """The most specific resource of a tool call (path, command, url, ...)."""
    keys = ("path", "file_path", "filePath", "notebook_path", "command", "url", "pattern", "query")
    for key in (*keys, "skill", "skill_name", "grant_root"):
        value = args.get(key)
        if isinstance(value, str) and value:
            return value
    return "*"


_PREVIEW_MAX_BYTES = 1_000_000


async def _change_preview(
    tool_name: str, args: dict[str, Any], directory: str
) -> list[dict[str, Any]] | None:
    """The change an edit or write would make, as OpenCode ``FileDiff`` records.

    OpenCode's permission prompt shows ``files[0].patch`` (else "No diff provided"). The
    edit is applied to the current file to diff it at its real lines; when the old text
    isn't found as is (the tool may match more loosely), the snippets are diffed.
    """
    kind = display_name(tool_name)
    if kind not in {"edit", "write"}:
        return None
    shown = display_input(tool_name, args)
    path = shown.get("path")
    if not isinstance(path, str) or not path:
        return None
    match shown:
        case {"oldString": str() as old, "newString": str() as new}:
            before = await _read_text(path, directory)
            if before is not None and old and old in before:
                after = before.replace(old, new, -1 if shown.get("replaceAll") else 1)
                diff = file_diff(path, before, after)
            else:
                diff = file_diff(path, old, new)
        case {"content": str() as content} if kind == "write":
            diff = file_diff(path, await _read_text(path, directory), content)
        case _:
            return None
    return [diff.model_dump(exclude_none=True)]


async def _read_text(path: str, directory: str) -> str | None:
    """A text file's content (None if missing, too large or unreadable)."""
    target = anyio.Path(path) if anyio.Path(path).is_absolute() else anyio.Path(directory) / path
    try:
        if not await target.is_file() or (await target.stat()).st_size > _PREVIEW_MAX_BYTES:
            return None
        return await target.read_text(errors="replace")
    except OSError:
        return None


def _json_safe(value: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(json.dumps(value, default=str))
    return result
