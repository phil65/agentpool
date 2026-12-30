"""Reducer of chat channels: turns, their response parts and tool calls, pending messages."""

from datetime import timedelta
from typing import TYPE_CHECKING, Any, assert_never

from agentpool.utils.time_utils import parse_iso_timestamp
from agentpool_server.ahp_server.models import (
    ActiveTurn,
    ChatActivityChangedAction,
    ChatBackgroundWorkRemovedAction,
    ChatBackgroundWorkSetAction,
    ChatCanvasesChangedAction,
    ChatChangesetsChangedAction,
    ChatConfigChangedAction,
    ChatConfigState,
    ChatDeltaAction,
    ChatDraftChangedAction,
    ChatErrorAction,
    ChatInputAnswerChangedAction,
    ChatInputCompletedAction,
    ChatInputRequestedAction,
    ChatIsArchivedChangedAction,
    ChatIsReadChangedAction,
    ChatMovableChangedAction,
    ChatMovedAction,
    ChatPendingMessageRemovedAction,
    ChatPendingMessageSetAction,
    ChatQueuedMessagesReorderedAction,
    ChatReasoningAction,
    ChatResponsePartAction,
    ChatToolCallApprovedAction,
    ChatToolCallAuthRequiredAction,
    ChatToolCallAuthResolvedAction,
    ChatToolCallCompleteAction,
    ChatToolCallContentChangedAction,
    ChatToolCallDeltaAction,
    ChatToolCallDeniedAction,
    ChatToolCallReadyAction,
    ChatToolCallResultConfirmedAction,
    ChatToolCallStartAction,
    ChatTruncatedAction,
    ChatTurnCancelledAction,
    ChatTurnCompleteAction,
    ChatTurnResumeAction,
    ChatTurnsLoadedAction,
    ChatTurnStartedAction,
    ChatUsageAction,
    ChatWorkingDirectoryRemovedAction,
    ChatWorkingDirectorySetAction,
    ErrorResponsePart,
    InputRequestResponsePart,
    MarkdownResponsePart,
    PendingMessage,
    ReasoningResponsePart,
    ToolCallAuthRequiredState,
    ToolCallCancelledState,
    ToolCallClientContributor,
    ToolCallCompletedState,
    ToolCallMcpContributor,
    ToolCallPendingConfirmationState,
    ToolCallPendingResultConfirmationState,
    ToolCallResponsePart,
    ToolCallRunningState,
    ToolCallStreamingState,
    Turn,
)
from agentpool_server.ahp_server.reducers.status import Status, with_activity, with_flag
from agentpool_server.ahp_server.wire import timestamp


if TYPE_CHECKING:
    from collections.abc import Callable

    from pydantic import BaseModel

    from agentpool_server.ahp_server.models import (
        ChatInputRequest,
        ChatState,
        ConfirmationOption,
        ResponsePart,
        ToolCallContributor,
        ToolCallState,
        TurnState,
    )


type _Confirmed = ToolCallRunningState | ToolCallAuthRequiredState


def reduce_chat(state: ChatState, action: BaseModel) -> ChatState:
    """The chat's state after ``action``."""
    match action:
        case (
            ChatToolCallStartAction()
            | ChatToolCallDeltaAction()
            | ChatToolCallReadyAction()
            | ChatToolCallApprovedAction()
            | ChatToolCallDeniedAction()
            | ChatToolCallCompleteAction()
            | ChatToolCallResultConfirmedAction()
            | ChatToolCallContentChangedAction()
            | ChatToolCallAuthRequiredAction()
            | ChatToolCallAuthResolvedAction()
        ):
            return _reduce_tool_call(state, action)
        case (
            ChatTurnStartedAction()
            | ChatTurnCompleteAction()
            | ChatTurnCancelledAction()
            | ChatErrorAction()
            | ChatTurnResumeAction()
            | ChatTruncatedAction()
            | ChatTurnsLoadedAction()
        ):
            return _reduce_turns(state, action)
        case (
            ChatDeltaAction() | ChatReasoningAction() | ChatResponsePartAction() | ChatUsageAction()
        ):
            return _reduce_response(state, action)
        case (
            ChatInputRequestedAction() | ChatInputAnswerChangedAction() | ChatInputCompletedAction()
        ):
            return _reduce_input(state, action)
        case (
            ChatPendingMessageSetAction()
            | ChatPendingMessageRemovedAction()
            | ChatQueuedMessagesReorderedAction()
        ):
            return _reduce_pending(state, action)
        case _:
            return _reduce_metadata(state, action)


# --- status --------------------------------------------------------------------------------


def _waits_for_user(part: ResponsePart) -> bool:
    match part:
        case InputRequestResponsePart(response=None):
            return True
        case ToolCallResponsePart(tool_call=call):
            return isinstance(
                call,
                ToolCallPendingConfirmationState
                | ToolCallPendingResultConfirmationState
                | ToolCallAuthRequiredState,
            )
        case _:
            return False


def _with_status(state: ChatState, **update: Any) -> ChatState:
    """``state`` with ``update``, and the status that follows from its turn."""
    state = state.model_copy(update=update)
    if (turn := state.active_turn) is None:
        activity = Status.IDLE
    elif any(_waits_for_user(part) for part in turn.response_parts):
        activity = Status.INPUT_NEEDED
    else:
        activity = Status.IN_PROGRESS
    return state.model_copy(update={"status": with_activity(state.status, activity)})


def _unread(state: ChatState) -> ChatState:
    status = with_flag(state.status, Status.IS_READ, on=False)
    return state.model_copy(update={"status": status})


# --- turns ---------------------------------------------------------------------------------


def _after(time: str, milliseconds: float) -> str:
    """The time ``milliseconds`` after ``time`` (both ISO 8601)."""
    return timestamp(parse_iso_timestamp(time) + timedelta(milliseconds=milliseconds))


def _reduce_turns(  # noqa: PLR0911
    state: ChatState,
    action: (
        ChatTurnStartedAction
        | ChatTurnCompleteAction
        | ChatTurnCancelledAction
        | ChatErrorAction
        | ChatTurnResumeAction
        | ChatTruncatedAction
        | ChatTurnsLoadedAction
    ),
) -> ChatState:
    match action:
        case ChatTurnStartedAction():
            return _start_turn(state, action)
        case ChatTurnCompleteAction(turn_id=turn_id, duration=duration):
            return _end_turn(state, turn_id, "complete", duration)
        case ChatTurnCancelledAction(turn_id=turn_id, duration=duration):
            return _end_turn(state, turn_id, "cancelled", duration)
        case ChatErrorAction(turn_id=turn_id, duration=duration, part=part):
            return _end_turn(state, turn_id, "error", duration, part)
        case ChatTurnResumeAction(turn_id=turn_id):
            return _resume_turn(state, turn_id)
        case ChatTruncatedAction(turn_id=None):
            return _with_status(state, turns=[], active_turn=None, turns_next_cursor=None)
        case ChatTruncatedAction(turn_id=turn_id):
            index = next((i for i, turn in enumerate(state.turns) if turn.id == turn_id), None)
            if index is None:
                return state
            return _with_status(state, turns=state.turns[: index + 1], active_turn=None)
        case ChatTurnsLoadedAction(turns=turns, turns_next_cursor=cursor):
            known = {turn.id for turn in state.turns}
            loaded = [turn for turn in turns if turn.id not in known]
            return state.model_copy(
                update={"turns": [*loaded, *state.turns], "turns_next_cursor": cursor}
            )
        case _ as unreachable:
            assert_never(unreachable)


def _start_turn(state: ChatState, action: ChatTurnStartedAction) -> ChatState:
    turn = ActiveTurn(
        id=action.turn_id, started_at=action.started_at, message=action.message, response_parts=[]
    )
    update: dict[str, Any] = {"active_turn": turn, "modified_at": action.started_at}
    if (message_id := action.queued_message_id) is not None:  # It was waiting for this turn
        if state.steering_message is not None and state.steering_message.id == message_id:
            update["steering_message"] = None
        queued = [m for m in state.queued_messages or [] if m.id != message_id]
        update["queued_messages"] = queued or None
    return _unread(_with_status(state, **update))


def _end_turn(
    state: ChatState,
    turn_id: str,
    outcome: TurnState,
    duration: float,
    error: ErrorResponsePart | None = None,
) -> ChatState:
    """Move the active turn to the finished ones; its unfinished tool calls are cancelled."""
    active = state.active_turn
    if active is None or active.id != turn_id:
        return state
    parts = [_settled(part) for part in active.response_parts]
    if error is not None:
        parts.append(error)
    duration = max(duration, 0)
    turn = Turn(
        id=active.id,
        started_at=active.started_at,
        duration=duration,
        message=active.message,
        response_parts=parts,
        usage=active.usage,
        state=outcome,
    )
    state = _with_status(
        state,
        turns=[*state.turns, turn],
        active_turn=None,
        modified_at=_after(active.started_at, duration),
    )
    if error is None:
        return state
    return state.model_copy(update={"status": with_activity(state.status, Status.ERROR)})


def _settled(part: ResponsePart) -> ResponsePart:
    if not isinstance(part, ToolCallResponsePart):
        return part
    match part.tool_call:
        case ToolCallCompletedState() | ToolCallCancelledState():
            return part
        case ToolCallStreamingState(invocation_message=message) as call:
            cancelled = ToolCallCancelledState(
                **_base(call), invocation_message=message or "", reason="skipped"
            )
        case call:
            cancelled = ToolCallCancelledState(
                **_base(call),
                invocation_message=call.invocation_message,
                tool_input=call.tool_input,
                reason="skipped",
            )
    return ToolCallResponsePart(tool_call=cancelled)


def _resume_turn(state: ChatState, turn_id: str) -> ChatState:
    """Reopen the last turn, which ended with an error it can go on after."""
    if state.active_turn is not None or not state.turns:
        return state
    turn = state.turns[-1]
    last = turn.response_parts[-1] if turn.response_parts else None
    resumable = isinstance(last, ErrorResponsePart) and last.resumable is True
    if turn.id != turn_id or turn.state != "error" or not resumable:
        return state
    active = ActiveTurn(
        id=turn.id,
        started_at=turn.started_at or state.modified_at,
        message=turn.message,
        response_parts=turn.response_parts,
        usage=turn.usage,
    )
    return _unread(_with_status(state, turns=state.turns[:-1], active_turn=active))


# --- response ------------------------------------------------------------------------------


def _with_parts(state: ChatState, turn: ActiveTurn, parts: list[ResponsePart]) -> ChatState:
    changed = turn.model_copy(update={"response_parts": parts})
    return state.model_copy(update={"active_turn": changed})


def _reduce_response(
    state: ChatState,
    action: ChatDeltaAction | ChatReasoningAction | ChatResponsePartAction | ChatUsageAction,
) -> ChatState:
    turn = state.active_turn
    if turn is None or turn.id != action.turn_id:
        return state
    match action:
        case ChatUsageAction(usage=usage):
            changed = turn.model_copy(update={"usage": usage})
            return state.model_copy(update={"active_turn": changed})
        case ChatResponsePartAction(part=ErrorResponsePart()):
            return state  # Errors come with ``chat/error`` only, which ends the turn
        case ChatResponsePartAction(part=part):
            return _with_parts(state, turn, [*turn.response_parts, part])
        case ChatDeltaAction() | ChatReasoningAction():
            return _append(state, turn, action)
        case _ as unreachable:
            assert_never(unreachable)


def _part_id(part: ResponsePart) -> str | None:
    match part:
        case MarkdownResponsePart(id=part_id) | ReasoningResponsePart(id=part_id):
            return part_id
        case ToolCallResponsePart(tool_call=call):
            return call.tool_call_id
        case _:
            return None


def _append(
    state: ChatState, turn: ActiveTurn, action: ChatDeltaAction | ChatReasoningAction
) -> ChatState:
    """Add streamed text to the first part with the action's ID, if it is of that kind."""
    parts = list(turn.response_parts)
    index = next((i for i, part in enumerate(parts) if _part_id(part) == action.part_id), None)
    if index is None:
        return state
    match parts[index], action:
        case MarkdownResponsePart(content=content) as part, ChatDeltaAction():
            update: dict[str, Any] = {"content": content + action.content}
            parts[index] = part.model_copy(update=update)
        case ReasoningResponsePart(content=content) as part, ChatReasoningAction():
            update = {"content": content + action.content}
            if action.started_at is not None:
                update["started_at"] = action.started_at
            if action.duration is not None:
                update["duration"] = action.duration
            parts[index] = part.model_copy(update=update)
        case _:
            return state
    return _with_parts(state, turn, parts)


# --- tool calls ----------------------------------------------------------------------------


def _base(call: ToolCallState, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """What a tool call keeps through all its states (``meta`` replaces its metadata)."""
    return {
        "tool_call_id": call.tool_call_id,
        "tool_name": call.tool_name,
        "display_name": call.display_name,
        "intention": call.intention,
        "contributor": call.contributor,
        "meta": call.meta if meta is None else meta,
    }


def _reduce_tool_call(  # noqa: PLR0911
    state: ChatState,
    action: (
        ChatToolCallStartAction
        | ChatToolCallDeltaAction
        | ChatToolCallReadyAction
        | ChatToolCallApprovedAction
        | ChatToolCallDeniedAction
        | ChatToolCallCompleteAction
        | ChatToolCallResultConfirmedAction
        | ChatToolCallContentChangedAction
        | ChatToolCallAuthRequiredAction
        | ChatToolCallAuthResolvedAction
    ),
) -> ChatState:
    turn = state.active_turn
    if turn is None or turn.id != action.turn_id:
        return state
    match action:
        case ChatToolCallStartAction():
            call = ToolCallStreamingState(
                tool_call_id=action.tool_call_id,
                tool_name=action.tool_name,
                display_name=action.display_name,
                intention=action.intention,
                contributor=action.contributor,
                meta=action.meta,
            )
            part = ToolCallResponsePart(tool_call=call)
            return _with_parts(state, turn, [*turn.response_parts, part])
        case ChatToolCallDeltaAction():
            return _update_call(state, turn, action, _stream_input)
        case ChatToolCallContentChangedAction():
            return _update_call(state, turn, action, _change_content)
        case ChatToolCallReadyAction():
            return _with_status(_update_call(state, turn, action, _ready))
        case ChatToolCallApprovedAction():
            return _with_status(_update_call(state, turn, action, _approve))
        case ChatToolCallDeniedAction():
            return _with_status(_update_call(state, turn, action, _deny))
        case ChatToolCallCompleteAction():
            return _with_status(_update_call(state, turn, action, _complete))
        case ChatToolCallResultConfirmedAction():
            return _with_status(_update_call(state, turn, action, _confirm_result))
        case ChatToolCallAuthRequiredAction():
            return _with_status(_update_call(state, turn, action, _require_auth))
        case ChatToolCallAuthResolvedAction():
            return _with_status(_update_call(state, turn, action, _resolve_auth))
        case _ as unreachable:
            assert_never(unreachable)


def _update_call[
    A: (
        ChatToolCallDeltaAction,
        ChatToolCallReadyAction,
        ChatToolCallApprovedAction,
        ChatToolCallDeniedAction,
        ChatToolCallCompleteAction,
        ChatToolCallResultConfirmedAction,
        ChatToolCallContentChangedAction,
        ChatToolCallAuthRequiredAction,
        ChatToolCallAuthResolvedAction,
    )
](
    state: ChatState,
    turn: ActiveTurn,
    action: A,
    update: Callable[[ToolCallState, A], ToolCallState],
) -> ChatState:
    parts = list(turn.response_parts)
    changed = False
    for i, part in enumerate(parts):
        if not isinstance(part, ToolCallResponsePart):
            continue
        if part.tool_call.tool_call_id != action.tool_call_id:
            continue
        if (call := update(part.tool_call, action)) is not part.tool_call:
            parts[i] = part.model_copy(update={"tool_call": call})
            changed = True
    return _with_parts(state, turn, parts) if changed else state


def _stream_input(call: ToolCallState, action: ChatToolCallDeltaAction) -> ToolCallState:
    if not isinstance(call, ToolCallStreamingState):
        return call
    update: dict[str, Any] = {}
    if action.meta is not None:
        update["meta"] = action.meta
    if action.content is not None:
        update["partial_input"] = (call.partial_input or "") + action.content
    if action.invocation_message is not None:
        update["invocation_message"] = action.invocation_message
    return call.model_copy(update=update)


def _change_content(call: ToolCallState, action: ChatToolCallContentChangedAction) -> ToolCallState:
    if not isinstance(call, ToolCallRunningState):
        return call
    update: dict[str, Any] = {"content": action.content}
    if action.meta is not None:
        update["meta"] = action.meta
    return call.model_copy(update=update)


def _refined(
    current: ToolCallContributor | None, new: ToolCallContributor | None
) -> ToolCallContributor | None:
    """The contributor once the call is ready: who runs it stays as it was at its start."""
    match current, new:
        case _, None:
            return current
        case (
            ToolCallClientContributor(client_id=owner),
            ToolCallClientContributor(client_id=client_id),
        ) if owner == client_id:
            return new
        case (ToolCallClientContributor(), _) | (_, ToolCallClientContributor()):
            return current
        case _:
            return new


def _ready(call: ToolCallState, action: ChatToolCallReadyAction) -> ToolCallState:
    match call:
        case ToolCallStreamingState():
            tool_input = action.tool_input
        case ToolCallRunningState() | ToolCallPendingConfirmationState():
            tool_input = call.tool_input if action.tool_input is None else action.tool_input
        case _:
            return call
    base = _base(call, action.meta)
    base["contributor"] = _refined(call.contributor, action.contributor)
    if action.intention is not None:
        base["intention"] = action.intention
    if action.confirmed is not None:
        return ToolCallRunningState(
            **base,
            invocation_message=action.invocation_message,
            tool_input=tool_input,
            confirmed=action.confirmed,
        )
    pending = ToolCallPendingConfirmationState(
        **base,
        invocation_message=action.invocation_message,
        tool_input=tool_input,
        confirmation_title=action.confirmation_title,
        risk_assessment=action.risk_assessment,
        edits=action.edits,
        editable=action.editable,
        options=action.options,
    )
    if not isinstance(call, ToolCallPendingConfirmationState):
        return pending
    # Asked again: what the new question leaves out stays as it was
    names = ("confirmation_title", "risk_assessment", "edits", "editable", "options")
    given = dict(pending)
    kept = {name: value for name, value in call if name in names and given[name] is None}
    return pending.model_copy(update=kept)


def _selected(
    options: list[ConfirmationOption] | None, option_id: str | None
) -> ConfirmationOption | None:
    return next((option for option in options or [] if option.id == option_id), None)


def _approve(call: ToolCallState, action: ChatToolCallApprovedAction) -> ToolCallState:
    if not isinstance(call, ToolCallPendingConfirmationState):
        return call
    tool_input = call.tool_input
    if action.edited_tool_input is not None and isinstance(tool_input, str):
        tool_input = action.edited_tool_input
    return ToolCallRunningState(
        **_base(call, action.meta),
        invocation_message=call.invocation_message,
        tool_input=tool_input,
        confirmed=action.confirmed,
        selected_option=_selected(call.options, action.selected_option_id),
    )


def _deny(call: ToolCallState, action: ChatToolCallDeniedAction) -> ToolCallState:
    if not isinstance(call, ToolCallPendingConfirmationState):
        return call
    return ToolCallCancelledState(
        **_base(call, action.meta),
        invocation_message=call.invocation_message,
        tool_input=call.tool_input,
        reason=action.reason,
        reason_message=action.reason_message,
        user_suggestion=action.user_suggestion,
        selected_option=_selected(call.options, action.selected_option_id),
    )


def _complete(call: ToolCallState, action: ChatToolCallCompleteAction) -> ToolCallState:
    result = dict(action.result)
    match call:
        case ToolCallPendingConfirmationState():
            confirmation: dict[str, Any] = {"confirmed": "not-needed"}
        case ToolCallRunningState():
            confirmation = {"confirmed": call.confirmed, "selected_option": call.selected_option}
        case ToolCallAuthRequiredState():
            # Without the sign-in it can only fail: a result would have come from nowhere
            if action.result.success:
                return call
            confirmation = {"confirmed": call.confirmed, "selected_option": call.selected_option}
            if result["content"] is None:  # What it had before it needed the sign-in
                result["content"] = call.content
        case _:
            return call
    fields: dict[str, Any] = {
        **_base(call, action.meta),
        "invocation_message": call.invocation_message,
        "tool_input": call.tool_input,
        **confirmation,
        **result,
    }
    if (error := action.result.error) is not None:
        fields["error"] = error.model_dump()  # Each state has its own class for it
    if action.requires_result_confirmation and not isinstance(call, ToolCallAuthRequiredState):
        return ToolCallPendingResultConfirmationState(**fields)
    return ToolCallCompletedState(**fields)


def _confirm_result(
    call: ToolCallState, action: ChatToolCallResultConfirmedAction
) -> ToolCallState:
    if not isinstance(call, ToolCallPendingResultConfirmationState):
        return call
    if not action.approved:
        return ToolCallCancelledState(
            **_base(call, action.meta),
            invocation_message=call.invocation_message,
            tool_input=call.tool_input,
            reason="result-denied",
            selected_option=call.selected_option,
        )
    fields: dict[str, Any] = {
        name: value for name, value in call if name not in {"status", "error"}
    }
    fields["meta"] = call.meta if action.meta is None else action.meta
    error = call.error.model_dump() if call.error is not None else None
    return ToolCallCompletedState(**fields, error=error)


def _require_auth(call: ToolCallState, action: ChatToolCallAuthRequiredAction) -> ToolCallState:
    match call:
        case ToolCallRunningState(contributor=ToolCallMcpContributor()):
            return ToolCallAuthRequiredState(
                **_base(call, action.meta), **_confirmed(call), auth=action.auth
            )
        case _:  # Only the tools of MCP servers can need one
            return call


def _resolve_auth(call: ToolCallState, action: ChatToolCallAuthResolvedAction) -> ToolCallState:
    if not isinstance(call, ToolCallAuthRequiredState):
        return call
    return ToolCallRunningState(**_base(call, action.meta), **_confirmed(call))


def _confirmed(call: _Confirmed) -> dict[str, Any]:
    return {
        "invocation_message": call.invocation_message,
        "tool_input": call.tool_input,
        "confirmed": call.confirmed,
        "selected_option": call.selected_option,
        "content": call.content,
    }


# --- questions to the user -----------------------------------------------------------------


def _open_request(turn: ActiveTurn, request_id: str) -> tuple[int, ChatInputRequest] | None:
    for index, part in enumerate(turn.response_parts):
        match part:
            case InputRequestResponsePart(request=request, response=None):
                if request.id == request_id:
                    return index, request
            case _:
                pass
    return None


def _reduce_input(
    state: ChatState,
    action: ChatInputRequestedAction | ChatInputAnswerChangedAction | ChatInputCompletedAction,
) -> ChatState:
    if (turn := state.active_turn) is None:
        return state
    parts = list(turn.response_parts)
    if isinstance(action, ChatInputRequestedAction):
        request = action.request
        if (found := _open_request(turn, request.id)) is None:
            parts.append(InputRequestResponsePart(request=request))
        else:
            index, asked = found
            if request.answers is None:
                request = request.model_copy(update={"answers": asked.answers})
            parts[index] = InputRequestResponsePart(request=request)
        return _unread(_with_status(_with_parts(state, turn, parts)))
    if (found := _open_request(turn, action.request_id)) is None:
        return state
    index, request = found
    answers = dict(request.answers or {})
    match action:
        case ChatInputAnswerChangedAction(question_id=question_id, answer=None):
            answers.pop(question_id, None)
            response = None
        case ChatInputAnswerChangedAction(question_id=question_id, answer=answer):
            answers[question_id] = answer
            response = None
        case ChatInputCompletedAction(answers=final, response=response):
            answers |= final or {}
        case _ as unreachable:
            assert_never(unreachable)
    request = request.model_copy(update={"answers": answers or None})
    parts[index] = InputRequestResponsePart(request=request, response=response)
    state = _with_parts(state, turn, parts)
    return _with_status(state) if isinstance(action, ChatInputCompletedAction) else state


# --- pending messages ----------------------------------------------------------------------


def _reduce_pending(
    state: ChatState,
    action: (
        ChatPendingMessageSetAction
        | ChatPendingMessageRemovedAction
        | ChatQueuedMessagesReorderedAction
    ),
) -> ChatState:
    """Change the list of steering and queued messages.

    ``steering_message`` repeats the latest steering one, for clients of AHP 1.0.
    """
    messages = list(state.queued_messages or [])
    latest = state.steering_message
    match action:
        case ChatPendingMessageSetAction(id=message_id, kind=kind, message=message):
            entry = PendingMessage(id=message_id, kind=kind, message=message)
            ids = [m.id for m in messages]
            if message_id in ids:
                messages[ids.index(message_id)] = entry
            else:
                messages.append(entry)
            if kind == "steering":
                latest = entry
            elif latest is not None and latest.id == message_id:
                latest = None
        case ChatPendingMessageRemovedAction(id=message_id, kind=kind):
            if kind == "steering" and latest is not None and latest.id == message_id:
                latest = None
            messages = [m for m in messages if m.id != message_id or (m.kind or "queued") != kind]
        case ChatQueuedMessagesReorderedAction(order=order):
            if state.queued_messages is None:
                return state
            rank = {message_id: i for i, message_id in reversed(list(enumerate(order)))}
            messages.sort(key=lambda m: rank.get(m.id, len(order)))  # The others stay behind
            return state.model_copy(update={"queued_messages": messages})
        case _ as unreachable:
            assert_never(unreachable)
    update = {"queued_messages": messages or None, "steering_message": latest}
    return state.model_copy(update=update)


# --- metadata ------------------------------------------------------------------------------


def _reduce_metadata(state: ChatState, action: BaseModel) -> ChatState:  # noqa: PLR0911
    match action:
        case ChatActivityChangedAction(activity=activity):
            return state.model_copy(update={"activity": activity})
        case ChatMovableChangedAction(movable=movable):
            return state.model_copy(update={"movable": movable})
        case ChatChangesetsChangedAction(changesets=changesets):
            return state.model_copy(update={"changesets": changesets})
        case ChatCanvasesChangedAction(canvases=canvases):
            return state.model_copy(update={"canvases": canvases})
        case ChatBackgroundWorkSetAction(work=work):
            items = list(state.background_work or [])
            ids = [item.id for item in items]
            if work.id in ids:
                items[ids.index(work.id)] = work
            else:
                items.append(work)
            return state.model_copy(update={"background_work": items})
        case ChatBackgroundWorkRemovedAction(id=work_id):
            items = [item for item in state.background_work or [] if item.id != work_id]
            if len(items) == len(state.background_work or []):
                return state
            return state.model_copy(update={"background_work": items})
        case ChatWorkingDirectorySetAction(directory=directory):
            directories = state.working_directories or []
            if directory in directories:
                return state
            return state.model_copy(update={"working_directories": [*directories, directory]})
        case ChatWorkingDirectoryRemovedAction(directory=directory):
            directories = state.working_directories or []
            if directory not in directories:
                return state
            kept = [d for d in directories if d != directory]
            return state.model_copy(update={"working_directories": kept})
        case ChatDraftChangedAction(draft=draft):
            return state.model_copy(update={"draft": draft})
        case ChatIsReadChangedAction(is_read=on):
            status = with_flag(state.status, Status.IS_READ, on=on)
            return state.model_copy(update={"status": status})
        case ChatIsArchivedChangedAction(is_archived=on):
            status = with_flag(state.status, Status.IS_ARCHIVED, on=on)
            return state.model_copy(update={"status": status})
        case ChatConfigChangedAction(config=config, replace=replace):
            current = state.config or ChatConfigState(values={})
            values = config if replace else {**current.values, **config}
            changed = current.model_copy(update={"values": values})
            return state.model_copy(update={"config": changed})
        case ChatMovedAction(provider=provider, schema_=schema):
            chat_config = state.config
            if chat_config is not None or schema is not None:
                chat_config = ChatConfigState(
                    schema_=schema, values=chat_config.values if chat_config is not None else {}
                )
            return state.model_copy(update={"provider": provider, "config": chat_config})
        case _:
            return state
