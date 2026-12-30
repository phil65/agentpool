"""Reducer of session channels: the session's metadata, its chats and customizations."""

from typing import TYPE_CHECKING, assert_never

from agentpool_server.ahp_server.models import (
    DirectoryCustomization,
    McpServerCustomization,
    McpServerStartingState,
    McpServerStoppedState,
    PluginCustomization,
    SessionActiveClientRemovedAction,
    SessionActiveClientSetAction,
    SessionActivityChangedAction,
    SessionChangesetsChangedAction,
    SessionChatAddedAction,
    SessionChatRemovedAction,
    SessionChatsReorderedAction,
    SessionChatUpdatedAction,
    SessionConfigChangedAction,
    SessionCreationFailedAction,
    SessionCustomizationRemovedAction,
    SessionCustomizationsChangedAction,
    SessionCustomizationToggledAction,
    SessionCustomizationUpdatedAction,
    SessionDefaultChatChangedAction,
    SessionInputNeededRemovedAction,
    SessionInputNeededSetAction,
    SessionIsArchivedChangedAction,
    SessionIsReadChangedAction,
    SessionMcpServerBackgroundRequestedAction,
    SessionMcpServerStartRequestedAction,
    SessionMcpServerStateChangedAction,
    SessionMcpServerStopRequestedAction,
    SessionMetaChangedAction,
    SessionReadyAction,
    SessionServerToolsChangedAction,
    SessionTitleChangedAction,
    SessionToolClientExecutionRequest,
    SessionWorkingDirectoryRemovedAction,
    SessionWorkingDirectoryReplacedAction,
    SessionWorkingDirectorySetAction,
)
from agentpool_server.ahp_server.reducers.status import Status, with_activity, with_flag


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pydantic import BaseModel

    from agentpool_server.ahp_server.models import (
        ChildCustomization,
        Customization,
        CustomizationEnablement,
        SessionInputRequest,
        SessionState,
    )


CHAT_IDENTITY = frozenset({"resource", "provider"})
"""Fields of a chat's summary that ``session/chatUpdated`` can't change."""


def reduce_session(state: SessionState, action: BaseModel) -> SessionState:  # noqa: PLR0911
    """The session's state after ``action``."""
    match action:
        case SessionReadyAction():
            # Not the status: a turn can have started before the session was ready
            return state.model_copy(update={"lifecycle": "ready"})
        case SessionCreationFailedAction(error=error):
            return state.model_copy(update={"lifecycle": "failed", "creation_error": error})
        case (
            SessionChatAddedAction()
            | SessionChatRemovedAction()
            | SessionChatUpdatedAction()
            | SessionChatsReorderedAction()
            | SessionDefaultChatChangedAction()
        ):
            return _reduce_chats(state, action)
        case (
            SessionWorkingDirectorySetAction()
            | SessionWorkingDirectoryRemovedAction()
            | SessionWorkingDirectoryReplacedAction()
        ):
            return _reduce_directories(state, action)
        case SessionInputNeededSetAction() | SessionInputNeededRemovedAction():
            return _reduce_input_needed(state, action)
        case (
            SessionCustomizationsChangedAction()
            | SessionCustomizationToggledAction()
            | SessionCustomizationUpdatedAction()
            | SessionCustomizationRemovedAction()
            | SessionMcpServerStateChangedAction()
            | SessionMcpServerStartRequestedAction()
            | SessionMcpServerBackgroundRequestedAction()
            | SessionMcpServerStopRequestedAction()
        ):
            return _reduce_customizations(state, action)
        case _:
            return _reduce_metadata(state, action)


def _reduce_metadata(state: SessionState, action: BaseModel) -> SessionState:  # noqa: PLR0911
    match action:
        case SessionTitleChangedAction(title=title):
            return state.model_copy(update={"title": title})
        case SessionIsReadChangedAction(is_read=on):
            status = with_flag(state.status, Status.IS_READ, on=on)
            return state.model_copy(update={"status": status})
        case SessionIsArchivedChangedAction(is_archived=on):
            status = with_flag(state.status, Status.IS_ARCHIVED, on=on)
            return state.model_copy(update={"status": status})
        case SessionActivityChangedAction(activity=activity):
            return state.model_copy(update={"activity": activity})
        case SessionChangesetsChangedAction(changesets=changesets):
            return state.model_copy(update={"changesets": changesets})
        case SessionConfigChangedAction(config=config, replace=replace):
            if state.config is None:
                return state
            values = config if replace else {**state.config.values, **config}
            changed = state.config.model_copy(update={"values": values})
            return state.model_copy(update={"config": changed})
        case SessionMetaChangedAction(meta=meta):
            return state.model_copy(update={"meta": meta})
        case SessionServerToolsChangedAction(tools=tools):
            return state.model_copy(update={"server_tools": tools})
        case SessionActiveClientSetAction(active_client=client):
            clients = [c for c in state.active_clients if c.client_id != client.client_id]
            index = next(
                (i for i, c in enumerate(state.active_clients) if c.client_id == client.client_id),
                len(clients),
            )
            clients.insert(index, client)
            return state.model_copy(update={"active_clients": clients})
        case SessionActiveClientRemovedAction(client_id=client_id):
            clients = [c for c in state.active_clients if c.client_id != client_id]
            return state.model_copy(update={"active_clients": clients})
        case _:
            return state


# --- chats ---------------------------------------------------------------------------------


def _reduce_chats(
    state: SessionState,
    action: (
        SessionChatAddedAction
        | SessionChatRemovedAction
        | SessionChatUpdatedAction
        | SessionChatsReorderedAction
        | SessionDefaultChatChangedAction
    ),
) -> SessionState:
    index = {chat.resource: i for i, chat in enumerate(state.chats)}
    chats = list(state.chats)
    match action:
        case SessionChatAddedAction(summary=summary):
            if (i := index.get(summary.resource)) is None:
                chats.append(summary)
            else:
                chats[i] = summary
        case SessionChatRemovedAction(chat=chat):
            if (i := index.get(chat)) is None:
                return state
            del chats[i]
            if state.default_chat == chat:
                return state.model_copy(update={"chats": chats, "default_chat": None})
        case SessionChatUpdatedAction(chat=chat, changes=changes):
            if (i := index.get(chat)) is None:
                return state
            given = changes.model_fields_set - CHAT_IDENTITY
            update = {name: value for name, value in changes if name in given}
            chats[i] = chats[i].model_copy(update=update)
        case SessionChatsReorderedAction(chats=order):
            if len(order) != len(chats) or set(order) != index.keys():
                return state
            chats = [chats[index[resource]] for resource in order]
        case SessionDefaultChatChangedAction(default_chat=default_chat):
            return state.model_copy(update={"default_chat": default_chat})
        case _ as unreachable:
            assert_never(unreachable)
    return state.model_copy(update={"chats": chats})


# --- working directories -------------------------------------------------------------------


def _reduce_directories(
    state: SessionState,
    action: (
        SessionWorkingDirectorySetAction
        | SessionWorkingDirectoryRemovedAction
        | SessionWorkingDirectoryReplacedAction
    ),
) -> SessionState:
    directories = list(state.working_directories or [])
    known = action.directory in directories
    match action:
        case SessionWorkingDirectorySetAction(directory=directory):
            if known:
                return state
            directories.append(directory)
        case SessionWorkingDirectoryRemovedAction(directory=directory):
            if not known:
                return state
            directories.remove(directory)
        case SessionWorkingDirectoryReplacedAction(directory=directory, replacement=replacement):
            if not known:
                return state
            directories[directories.index(directory)] = replacement
            directories = list(dict.fromkeys(directories))  # It may have been there already
        case _ as unreachable:
            assert_never(unreachable)
    return state.model_copy(update={"working_directories": directories})


# --- requests for the user -----------------------------------------------------------------


def _status_with(status: int, requests: Sequence[SessionInputRequest]) -> int:
    """The session's status while it has ``requests``.

    A tool a client runs isn't one the *user* has to do something about.
    """
    if any(not isinstance(r, SessionToolClientExecutionRequest) for r in requests):
        return with_activity(status, Status.INPUT_NEEDED)
    return status & ~(Status.INPUT_NEEDED & ~Status.IN_PROGRESS)


def _reduce_input_needed(
    state: SessionState, action: SessionInputNeededSetAction | SessionInputNeededRemovedAction
) -> SessionState:
    requests = list(state.input_needed or [])
    index = {request.id: i for i, request in enumerate(requests)}
    match action:
        case SessionInputNeededSetAction(request=request):
            if (i := index.get(request.id)) is None:
                requests.append(request)
            else:
                requests[i] = request
        case SessionInputNeededRemovedAction(id=request_id):
            if (i := index.get(request_id)) is None:
                return state
            del requests[i]
        case _ as unreachable:
            assert_never(unreachable)
    status = _status_with(state.status, requests)
    return state.model_copy(update={"input_needed": requests or None, "status": status})


# --- customizations ------------------------------------------------------------------------


type _Container = PluginCustomization | DirectoryCustomization


def _reduce_customizations(  # noqa: PLR0911
    state: SessionState,
    action: (
        SessionCustomizationsChangedAction
        | SessionCustomizationToggledAction
        | SessionCustomizationUpdatedAction
        | SessionCustomizationRemovedAction
        | SessionMcpServerStateChangedAction
        | SessionMcpServerStartRequestedAction
        | SessionMcpServerBackgroundRequestedAction
        | SessionMcpServerStopRequestedAction
    ),
) -> SessionState:
    match action:
        case SessionCustomizationsChangedAction(customizations=customizations):
            return state.model_copy(update={"customizations": customizations})
        case SessionCustomizationUpdatedAction(customization=customization):
            entries = list(state.customizations or [])
            index = {entry.id: i for i, entry in enumerate(entries)}
            if (i := index.get(customization.id)) is None:
                entries.append(customization)
            else:
                entries[i] = customization
            return state.model_copy(update={"customizations": entries})
        case SessionCustomizationToggledAction(id=entry_id, enablement=enablement):
            return _toggle(state, entry_id, enablement)
        case SessionCustomizationRemovedAction(id=entry_id):
            return _remove(state, entry_id)
        case SessionMcpServerStateChangedAction(id=entry_id, state=server_state, channel=channel):
            update = {"state": server_state, "channel": channel}
            return _update_server(state, entry_id, lambda s: s.model_copy(update=update))
        case SessionMcpServerStartRequestedAction(id=entry_id):
            update = {"state": McpServerStartingState(), "channel": None}
            return _update_server(state, entry_id, lambda s: s.model_copy(update=update))
        case SessionMcpServerStopRequestedAction(id=entry_id):
            update = {"state": McpServerStoppedState(), "channel": None}
            return _update_server(state, entry_id, lambda s: s.model_copy(update=update))
        case SessionMcpServerBackgroundRequestedAction(id=entry_id):
            return _update_server(state, entry_id, _in_background)
        case _ as unreachable:
            assert_never(unreachable)


def _in_background(server: McpServerCustomization) -> McpServerCustomization:
    match server.state:
        case McpServerStartingState(blocking=True) as starting:
            changed = starting.model_copy(update={"blocking": False})
            return server.model_copy(update={"state": changed})
        case _:
            return server


def _update_server(
    state: SessionState,
    server_id: str,
    update: Callable[[McpServerCustomization], McpServerCustomization],
) -> SessionState:
    """Change an MCP server, on its own or in a plugin or directory."""
    entries: list[Customization] = list(state.customizations or [])
    for entry in entries:
        if entry.id == server_id and not isinstance(entry, McpServerCustomization):
            return state
    changed = False
    for i, entry in enumerate(entries):
        match entry:
            case McpServerCustomization(id=entry_id):
                if entry_id == server_id:
                    entries[i] = update(entry)
                    return state.model_copy(update={"customizations": entries})
            case PluginCustomization() | DirectoryCustomization():
                children = list(entry.children or [])
                for j, child in enumerate(children):
                    if child.id == server_id and isinstance(child, McpServerCustomization):
                        children[j] = update(child)
                        entries[i] = entry.model_copy(update={"children": children})
                        changed = True
                        break
            case _ as unreachable:
                assert_never(unreachable)
    return state.model_copy(update={"customizations": entries}) if changed else state


def _remove(state: SessionState, entry_id: str) -> SessionState:
    """Drop a customization, on its own or in a plugin or directory."""
    entries = list(state.customizations or [])
    if any(entry.id == entry_id for entry in entries):
        kept = [entry for entry in entries if entry.id != entry_id]
        return state.model_copy(update={"customizations": kept})
    changed = False
    for i, entry in enumerate(entries):
        if isinstance(entry, McpServerCustomization):
            continue
        children = entry.children or []
        if any(child.id == entry_id for child in children):
            kept_children = [child for child in children if child.id != entry_id]
            entries[i] = entry.model_copy(update={"children": kept_children})
            changed = True
    return state.model_copy(update={"customizations": entries}) if changed else state


def _enabled(enablement: Sequence[CustomizationEnablement]) -> bool:
    return enablement[0].enabled if enablement else True


def _with_enablement[C: BaseModel](
    customization: C, enablement: Sequence[CustomizationEnablement]
) -> C:
    """Plugins and MCP servers keep the decisions, others only whether they are enabled."""
    if isinstance(customization, PluginCustomization | McpServerCustomization):
        return customization.model_copy(update={"enablement": list(enablement) or None})
    return customization.model_copy(update={"enabled": _enabled(enablement)})


def _toggle_skill(
    server: McpServerCustomization, skill_id: str, enablement: Sequence[CustomizationEnablement]
) -> McpServerCustomization | None:
    """The server with one of its skills toggled (None if it has no such skill)."""
    skills = list(server.children or [])
    for i, skill in enumerate(skills):
        if skill.id == skill_id:
            skills[i] = skill.model_copy(update={"enabled": _enabled(enablement)})
            return server.model_copy(update={"children": skills})
    return None


def _toggle_child(
    container: _Container, child_id: str, enablement: Sequence[CustomizationEnablement]
) -> _Container | None:
    """The container with a child, or a skill of an MCP server in it, toggled."""
    children: list[ChildCustomization] = list(container.children or [])
    for i, child in enumerate(children):
        if child.id == child_id:
            children[i] = _with_enablement(child, enablement)
            return container.model_copy(update={"children": children})
    for i, child in enumerate(children):
        if not isinstance(child, McpServerCustomization):
            continue
        if (toggled := _toggle_skill(child, child_id, enablement)) is not None:
            children[i] = toggled
            return container.model_copy(update={"children": children})
    return None


def _toggle(
    state: SessionState, entry_id: str, enablement: Sequence[CustomizationEnablement]
) -> SessionState:
    entries: list[Customization] = list(state.customizations or [])
    for i, entry in enumerate(entries):
        if entry.id == entry_id:
            entries[i] = _with_enablement(entry, enablement)
            return state.model_copy(update={"customizations": entries})
    for i, entry in enumerate(entries):
        toggled = (
            _toggle_skill(entry, entry_id, enablement)
            if isinstance(entry, McpServerCustomization)
            else _toggle_child(entry, entry_id, enablement)
        )
        if toggled is not None:
            entries[i] = toggled
            return state.model_copy(update={"customizations": entries})
    return state
