"""A session: its two channels (the session's and its chat's), and the turns it runs.

What clients want comes as actions (``dispatch``): start or stop a turn, decide on a tool
call, answer a question, queue a message. An action that is accepted changes the chat first,
then has its effect here. A turn belongs to the session: it goes on while no client is
connected, and those that come see the chat as it is.
"""

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from agentpool.agents.events import SteerInsertedEvent, StreamCompleteEvent
from agentpool.log import get_logger
from agentpool.sessions.environment import SessionEnvironment, use_session_environment
from agentpool.sessions.models import SessionData
from agentpool.turns import TurnCancelled, TurnFailed, TurnLimitReached, TurnRefused
from agentpool.utils.streams import closing
from agentpool.utils.time_utils import get_now
from agentpool_server.ahp_server.interactions import (
    InputAnswer,
    SessionInputProvider,
    problem_with,
    submitted,
)
from agentpool_server.ahp_server.models import (
    ChatConfigChangedAction,
    ChatDeltaAction,
    ChatDraftChangedAction,
    ChatInputAnswerChangedAction,
    ChatInputCompletedAction,
    ChatIsArchivedChangedAction,
    ChatIsReadChangedAction,
    ChatPendingMessageRemovedAction,
    ChatPendingMessageSetAction,
    ChatQueuedMessagesReorderedAction,
    ChatReasoningAction,
    ChatState,
    ChatSummary,
    ChatToolCallApprovedAction,
    ChatToolCallDeltaAction,
    ChatToolCallDeniedAction,
    ChatTurnCancelledAction,
    ChatTurnStartedAction,
    InputRequestResponsePart,
    ModelSelection,
    SessionActiveClientRemovedAction,
    SessionActiveClientSetAction,
    SessionChatInputRequest,
    SessionChatSummary,
    SessionChatUpdatedAction,
    SessionChatUpdatedActionChanges,
    SessionConfigChangedAction,
    SessionInputNeededRemovedAction,
    SessionInputNeededSetAction,
    SessionIsArchivedChangedAction,
    SessionIsReadChangedAction,
    SessionState,
    SessionSummary,
    SessionSummaryChangedParamsChanges,
    SessionTitleChangedAction,
    SessionToolConfirmationRequest,
    ToolCallPendingConfirmationState,
    ToolCallResponsePart,
)
from agentpool_server.ahp_server.prompt import to_prompts, unsupported_attachment
from agentpool_server.ahp_server.reducers.status import ACTIVITY_MASK, Status, with_activity
from agentpool_server.ahp_server.turn import TurnConverter
from agentpool_server.ahp_server.wire import ROOT, default_chat_uri, dump, file_uri, timestamp
from agentpool_server.session_environments import SessionEnvironments


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence
    from datetime import datetime

    from pydantic import BaseModel

    from agentpool.agents.base_agent import BaseAgent
    from agentpool.agents.prompt_injection import SteerHandle
    from agentpool.sessions import Session as PoolSession
    from agentpool.turns import TurnOutcome
    from agentpool_server.ahp_server.channels import Origin
    from agentpool_server.ahp_server.host import AHPHost
    from agentpool_server.ahp_server.models import (
        ActiveTurn,
        ChatInputRequest,
        Message,
        SessionConfigState,
        SessionInputRequest,
        Turn,
    )


logger = get_logger(__name__)

META_KEY = "ahp"
"""Key in ``SessionData.metadata`` for what only this server knows of a session."""

TITLE_LENGTH = 60
"""Characters of the first prompt that are the title until there is another."""

STREAMED = (ChatDeltaAction, ChatReasoningAction, ChatToolCallDeltaAction)
"""Actions that come often and change nothing the session shows of its chat."""


def provisional_title(turns: Sequence[Turn | ActiveTurn]) -> str:
    """The start of the first prompt."""
    text = next((turn.message.text.strip() for turn in turns), "")
    line = text.splitlines()[0] if text else "New session"
    return line if len(line) <= TITLE_LENGTH else f"{line[: TITLE_LENGTH - 1]}…"


class AHPSession:
    """A session of an agent, with one chat."""

    def __init__(
        self,
        host: AHPHost,
        *,
        uri: str,
        session_id: str,
        agent: BaseAgent[Any, Any],
        provider: str,
        directory: str,
        title: str | None = None,
        turns: list[Turn] | None = None,
        model: ModelSelection | None = None,
        config: SessionConfigState | None = None,
        marks: int = 0,
        created_at: datetime | None = None,
        modified_at: datetime | None = None,
    ) -> None:
        """Open the channels of a new or restored session.

        Args:
            host: The host it belongs to
            uri: URI of its channel
            session_id: Its ID in the pool and its storage
            agent: The agent that runs its turns
            provider: The agent's provider ID
            directory: Where the agent works
            title: Its title, if it has one already
            turns: Its conversation so far
            model: The model it uses
            config: Its settings
            marks: Whether it is read or archived (bits of its status)
            created_at: When it was created (default: now)
            modified_at: When its last turn ended (default: ``created_at``)
        """
        self.host = host
        self.uri = uri
        self.chat_uri = default_chat_uri(uri)
        self.id = session_id
        self.agent = agent
        self.provider = provider
        self.directory = directory
        self.title = title
        """The title given by the user or generated (None: the chat shows a provisional one)."""
        self.model = model
        self.created_at = created_at or get_now()
        self.input = SessionInputProvider(emit=self._emit, turn=lambda: self._converter)
        self._environments = SessionEnvironments()
        self._converter: TurnConverter | None = None
        """The run in progress, as shown in the chat."""
        self._run_task: asyncio.Task[None] | None = None
        self._stop_tasks: set[asyncio.Task[None]] = set()
        self._steers: dict[str, tuple[str, SteerHandle]] = {}
        """Messages handed to the running turn, by the agent's ID for them: ours, its handle."""
        self.settings_changed = False
        """Whether the agent has yet to learn of the session's settings."""
        self._closed = False
        self._saving = asyncio.Lock()
        """Held while the session is stored."""
        shown = title or provisional_title(turns or [])
        modified = timestamp(modified_at or self.created_at)
        status = Status.IDLE | marks
        directories = [file_uri(directory)]
        chat = ChatState(
            resource=self.chat_uri,
            title=shown,
            status=status,
            modified_at=modified,
            turns=turns or [],
        )
        summary = ChatSummary(
            resource=self.chat_uri, title=shown, status=status, modified_at=modified
        )
        state = SessionState(
            provider=provider,
            title=shown,
            status=status,
            lifecycle="ready",
            working_directories=directories,
            active_clients=[],
            chats=[summary],
            default_chat=self.chat_uri,
            config=config,
        )
        host.channels.open(self.uri, state)
        host.channels.open(self.chat_uri, chat)

    # --- state ---------------------------------------------------------------------------

    @property
    def state(self) -> SessionState:
        """The state of the session's channel."""
        return self.host.channels.session(self.uri)

    @property
    def chat(self) -> ChatState:
        """The state of the chat's channel."""
        return self.host.channels.chat(self.chat_uri)

    @property
    def running(self) -> bool:
        """Whether a turn runs."""
        return self.chat.active_turn is not None

    def summary(self) -> SessionSummary:
        """The session in the list of sessions."""
        state = self.state
        chat = self.chat
        return SessionSummary(
            resource=self.uri,
            provider=self.provider,
            title=state.title,
            status=with_activity(state.status, chat.status & ACTIVITY_MASK),
            working_directories=state.working_directories,
            created_at=timestamp(self.created_at),
            modified_at=chat.modified_at,
            chats=[self._chat_summary()],
            default_chat=self.chat_uri,
        )

    def _chat_summary(self) -> SessionChatSummary:
        chat = self.chat
        return SessionChatSummary(resource=self.chat_uri, title=chat.title, status=chat.status)

    def _emit(self, action: BaseModel, origin: Origin | None = None) -> None:
        """Change the chat, and what the session and the list of sessions show of it."""
        if self._closed:
            return
        before = self.chat
        self.host.channels.apply(self.chat_uri, action, origin)
        if not isinstance(action, STREAMED):
            self._mirror(before)

    def _mirror(self, before: ChatState) -> None:
        chat = self.chat
        if before.title == chat.title and before.active_turn is None and chat.active_turn:
            self._show_provisional_title()
            chat = self.chat
        changes = SessionChatUpdatedActionChanges()
        for name, old, new in (
            ("title", before.title, chat.title),
            ("status", before.status, chat.status),
            ("modified_at", before.modified_at, chat.modified_at),
        ):
            if old != new:
                changes = changes.model_copy(update={name: new})
        if changes.model_fields_set:
            action = SessionChatUpdatedAction(chat=self.chat_uri, changes=changes)
            self.host.channels.apply(self.uri, action)
        self._mirror_requests()
        if changes.model_fields_set:
            self.announce()

    def announce(self) -> None:
        """Tell the clients with a list of sessions what changed in this one."""
        summary = self.summary()
        changes = SessionSummaryChangedParamsChanges(
            title=summary.title,
            status=summary.status,
            modified_at=summary.modified_at,
            chats=summary.chats,
        )
        params = {"session": self.uri, "changes": dump(changes)}
        self.host.channels.notify(ROOT, "root/sessionSummaryChanged", params)

    def _mirror_requests(self) -> None:
        """Keep the session's list of what waits for the user like the chat has it."""
        wanted = {request.id: request for request in self._requests()}
        known = {request.id: request for request in self.state.input_needed or []}
        for request_id in known.keys() - wanted.keys():
            self.host.channels.apply(self.uri, SessionInputNeededRemovedAction(id=request_id))
        for request_id, request in wanted.items():
            if known.get(request_id) != request:
                self.host.channels.apply(self.uri, SessionInputNeededSetAction(request=request))

    def _requests(self) -> list[SessionInputRequest]:
        if (turn := self.chat.active_turn) is None:
            return []
        requests: list[SessionInputRequest] = []
        for part in turn.response_parts:
            match part:
                case ToolCallResponsePart(tool_call=ToolCallPendingConfirmationState() as call):
                    requests.append(
                        SessionToolConfirmationRequest(
                            id=f"{turn.id}/{call.tool_call_id}",
                            chat=self.chat_uri,
                            turn_id=turn.id,
                            tool_call=call,
                        )
                    )
                case InputRequestResponsePart(request=request, response=None):
                    requests.append(
                        SessionChatInputRequest(id=request.id, chat=self.chat_uri, request=request)
                    )
                case _:
                    pass
        return requests

    # --- title ---------------------------------------------------------------------------

    def _show_title(self, title: str) -> None:
        """Change the title everywhere. A chat has no action for its own: its summary has."""
        channels = self.host.channels
        channels.replace(self.chat_uri, self.chat.model_copy(update={"title": title}))
        changes = SessionChatUpdatedActionChanges(title=title)
        channels.apply(self.uri, SessionChatUpdatedAction(chat=self.chat_uri, changes=changes))

    def _show_provisional_title(self) -> None:
        chat = self.chat
        if self.title is None and not chat.turns and chat.active_turn is not None:
            title = provisional_title([chat.active_turn])
            self.host.channels.apply(self.uri, SessionTitleChangedAction(title=title))
            self._show_title(title)

    def titled(self, title: str, origin: Origin | None = None) -> None:
        """The session has a title: the user's, or a generated one."""
        self.title = title
        self.host.channels.apply(self.uri, SessionTitleChangedAction(title=title), origin)
        self._show_title(title)
        self.announce()

    # --- storage -------------------------------------------------------------------------

    async def save(self) -> None:
        """Store the session, if it has a conversation (clients make sessions ahead of use)."""
        async with self._saving:
            if not self._closed:
                await self._save()

    async def _save(self) -> None:
        storage = self.host.pool.storage
        stored = await storage.load_session(self.id)
        if stored is None and not self.chat.turns:
            return
        marks = self.state.status & (Status.IS_READ | Status.IS_ARCHIVED)
        metadata = {**(stored.metadata if stored is not None else {})}
        metadata[META_KEY] = {"uri": self.uri, "marks": int(marks), "title": self.state.title}
        if self.title is not None:
            metadata["title"] = self.title
        data = stored or SessionData(
            session_id=self.id, agent_name=self.agent.name, created_at=self.created_at
        )
        update = {
            "agent_name": self.agent.name,
            "agent_type": self.agent.AGENT_TYPE,
            "cwd": self.directory,
            "metadata": metadata,
            "last_active": get_now(),
        }
        await storage.save_session(data.model_copy(update=update))

    # --- actions of clients --------------------------------------------------------------

    async def dispatch(self, channel: str, action: BaseModel, origin: Origin) -> str | None:
        """Take a client's action for one of the two channels.

        Returns:
            Why it is refused, or None if it was accepted (and applied)
        """
        match action:
            case SessionTitleChangedAction(title=title):  # VS Code sends it to the chat, too
                if channel == self.uri:
                    self.titled(title, origin)
                else:
                    self.host.channels.apply(channel, action, origin)
                    self.titled(title)
                await self.save()
                return None
            case _ if channel == self.uri:
                return await self._dispatch_session(action, origin)
            case _:
                return await self._dispatch_chat(action, origin)

    async def _dispatch_session(self, action: BaseModel, origin: Origin) -> str | None:
        match action:
            case SessionIsReadChangedAction() | SessionIsArchivedChangedAction():
                self.host.channels.apply(self.uri, action, origin)
                self.announce()
                await self.save()
            case SessionConfigChangedAction(config=config):
                if (problem := self.config_problem(config)) is not None:
                    return problem
                self.host.channels.apply(self.uri, action, origin)
                await self._change_settings()
            case SessionActiveClientSetAction(active_client=client):
                if client.client_id != origin.client_id:
                    return "A client can only make itself active"
                self.host.channels.apply(self.uri, action, origin)
            case SessionActiveClientRemovedAction(client_id=client_id):
                if client_id != origin.client_id:
                    return "A client can only remove itself"
                self.host.channels.apply(self.uri, action, origin)
            case _:
                return "Not supported by this host"
        return None

    def config_problem(self, config: dict[str, Any]) -> str | None:
        """Why settings can't be changed so (others than the agent's are none of our business)."""
        current = self.state.config
        for key, value in config.items():
            if current is None or (schema := current.schema_.properties.get(key)) is None:
                continue
            if value not in (schema.enum or []):
                return f"{schema.title} can't be {value!r}"
        return None

    async def _dispatch_chat(self, action: BaseModel, origin: Origin) -> str | None:  # noqa: PLR0911
        match action:
            case ChatTurnStartedAction():
                return self._start(action, origin)
            case ChatTurnCancelledAction(turn_id=turn_id):
                return self._cancel(turn_id, action, origin)
            case ChatToolCallApprovedAction() | ChatToolCallDeniedAction():
                return self._confirm(action, origin)
            case ChatInputAnswerChangedAction(request_id=request_id):
                if self._open_request(request_id) is None:
                    return f"No open input request {request_id!r}"
                self._emit(action, origin)
            case ChatInputCompletedAction():
                return self._complete_input(action, origin)
            case ChatPendingMessageSetAction():
                return await self._set_pending(action, origin)
            case ChatPendingMessageRemovedAction():
                return await self._remove_pending(action, origin)
            case ChatIsReadChangedAction() | ChatIsArchivedChangedAction():
                self._emit(action, origin)
            case (
                ChatQueuedMessagesReorderedAction()
                | ChatDraftChangedAction()
                | ChatConfigChangedAction()  # Only of others: no setting is per chat
            ):
                self._emit(action, origin)
            case _:
                return "Not supported by this host"
        return None

    def _confirm(
        self, action: ChatToolCallApprovedAction | ChatToolCallDeniedAction, origin: Origin
    ) -> str | None:
        """A client decides on a tool call: the first to do so."""
        turn = self.chat.active_turn
        calls = [
            part.tool_call
            for part in (turn.response_parts if turn is not None else [])
            if isinstance(part, ToolCallResponsePart)
        ]
        call = next((c for c in calls if c.tool_call_id == action.tool_call_id), None)
        if (
            turn is None
            or turn.id != action.turn_id
            or not isinstance(call, ToolCallPendingConfirmationState)
        ):
            return f"Tool call {action.tool_call_id!r} doesn't wait for a confirmation"
        approved = isinstance(action, ChatToolCallApprovedAction)
        if action.selected_option_id is not None:
            kinds = {option.id: option.kind for option in call.options or []}
            if kinds.get(action.selected_option_id) != ("approve" if approved else "deny"):
                return f"Not an option for this: {action.selected_option_id!r}"
        if isinstance(action, ChatToolCallApprovedAction) and action.edited_tool_input is not None:
            return "The input of the tool call can't be edited"
        self._emit(action, origin)
        self.input.confirmed(action)
        return None

    def _open_request(self, request_id: str) -> ChatInputRequest | None:
        turn = self.chat.active_turn
        for part in turn.response_parts if turn is not None else []:
            match part:
                case InputRequestResponsePart(request=request, response=None):
                    if request.id == request_id:
                        return request
                case _:
                    pass
        return None

    def _complete_input(self, action: ChatInputCompletedAction, origin: Origin) -> str | None:
        if (request := self._open_request(action.request_id)) is None:
            return f"No open input request {action.request_id!r}"
        if action.response == "accept" and (problem := problem_with(request, action.answers)):
            return problem
        answers = {**(request.answers or {}), **(action.answers or {})}  # As in the chat then
        self._emit(action, origin)
        answer = InputAnswer(response=action.response, values=submitted(answers))
        self.input.completed(action.request_id, answer)
        return None

    # --- pending messages ----------------------------------------------------------------

    async def _set_pending(self, action: ChatPendingMessageSetAction, origin: Origin) -> str | None:
        """Queue a message: for the running turn (``steering``) or as a turn after it."""
        if (problem := unsupported_attachment(action.message)) is not None:
            return problem
        known = next((m for m in self.chat.queued_messages or [] if m.id == action.id), None)
        unchanged = (
            known is not None and known.kind == action.kind and known.message == action.message
        )
        if not unchanged and not await self._take_back(action.id):
            return "The agent has the message already"
        self._emit(action, origin)
        if not self.running:
            self._start_next()
        elif action.kind == "steering" and not unchanged:
            await self._steer(action.id, action.message)
        return None

    async def _remove_pending(
        self, action: ChatPendingMessageRemovedAction, origin: Origin
    ) -> str | None:
        messages = self.chat.queued_messages or []
        if not any(m.id == action.id and (m.kind or "queued") == action.kind for m in messages):
            return f"No {action.kind} message {action.id!r}"
        if not await self._take_back(action.id):
            return "The agent has the message already"
        self._emit(action, origin)
        return None

    async def _take_back(self, message_id: str) -> bool:
        """Get a message back that the running turn may not have taken in yet."""
        for steer_id, (own_id, handle) in list(self._steers.items()):
            if own_id == message_id:
                if not await handle.withdraw():
                    return False
                self._steers.pop(steer_id, None)
        return True

    async def _steer(self, message_id: str, message: Message) -> None:
        """Hand a message to the running turn, which takes it in between two steps.

        A message the turn doesn't take (its agent can't, or it ends before) stays pending and
        gets a turn of its own.
        """
        converter = self._converter
        if converter is None or message.attachments:  # Agents are steered with text only
            return
        handle = await self.agent.steer(message.text, session_id=self.id, fallback_to_queue=False)
        if handle.outcome == "inserted":
            converter.steered(message_id, message)
        elif handle.outcome is None:
            if self._converter is converter:
                self._steers[handle.steer_id] = (message_id, handle)
            else:  # The turn ended meanwhile
                await handle.withdraw()

    def _on_steer_inserted(self, steer_id: str) -> None:
        if self._converter is None or (steer := self._steers.pop(steer_id, None)) is None:
            return
        message_id, _ = steer
        for pending in self.chat.queued_messages or []:
            if pending.id == message_id:
                self._converter.steered(message_id, pending.message)
                return

    def _settle_steers(self) -> None:
        """The turn is over: what it took in without saying so isn't pending any more."""
        steers, self._steers = self._steers, {}
        taken = {message_id for message_id, handle in steers.values() if handle.inserted}
        for pending in self.chat.queued_messages or []:
            if pending.id in taken:
                kind = pending.kind or "queued"
                self._emit(ChatPendingMessageRemovedAction(id=pending.id, kind=kind))

    # --- turns ---------------------------------------------------------------------------

    def _start(self, action: ChatTurnStartedAction, origin: Origin) -> str | None:
        """A client's message starts a turn."""
        chat = self.chat
        if chat.active_turn is not None:
            return "A turn is running"
        if any(turn.id == action.turn_id for turn in chat.turns):
            return f"There was a turn {action.turn_id!r} already"
        if (problem := unsupported_attachment(action.message)) is not None:
            return problem
        self._begin(action, origin)
        return None

    def _start_next(self) -> None:
        """Start the turn of the next pending message, if there is one."""
        pending = self.chat.queued_messages or []
        if self._closed or self.running or not pending:
            return
        steering = [message for message in pending if message.kind == "steering"]
        message = (steering or pending)[0]
        kind = message.kind or "queued"
        self._emit(ChatPendingMessageRemovedAction(id=message.id, kind=kind))
        self._begin(
            ChatTurnStartedAction(
                turn_id=str(uuid4()),
                started_at=timestamp(),
                message=message.message,
                queued_message_id=message.id,
            )
        )

    def _begin(self, action: ChatTurnStartedAction, origin: Origin | None = None) -> None:
        message = action.message
        if message.model is None:  # Clients take a chat's model from its turns
            message = message.model_copy(update={"model": self.model})
            action = action.model_copy(update={"message": message})
        self._emit(action, origin)
        self._run_task = asyncio.create_task(
            self._run(action.turn_id, message, self._run_task), name=f"ahp-turn-{self.id}"
        )

    def _cancel(self, turn_id: str, action: BaseModel, origin: Origin) -> str | None:
        """A client stops the turn. The chat shows it at once, the agent ends when it can."""
        turn = self.chat.active_turn
        if turn is None or turn.id != turn_id:
            return "No such turn is running"
        converter = self._converter
        if converter is not None:
            converter.detach()
        self._emit(action, origin)
        self.input.withdraw()
        # Without a converter it waits for the turn before it, and then won't start
        if converter is not None and self._run_task is not None:
            stopping = asyncio.create_task(self._interrupt(self._run_task))
            self._stop_tasks.add(stopping)
            stopping.add_done_callback(self._stop_tasks.discard)
        return None

    async def _interrupt(self, run: asyncio.Task[None]) -> None:
        try:
            await self.agent.interrupt(session_id=self.id)
        except Exception:
            logger.exception("Interrupting the agent failed", session_id=self.id)
        run.cancel()

    async def _run(
        self, turn_id: str, message: Message, previous: asyncio.Task[None] | None
    ) -> None:
        """Run the turn of a message, once the turn before it has ended for the agent, too."""
        if previous is not None:
            await asyncio.wait([previous])
        active = self.chat.active_turn
        if active is None or active.id != turn_id or self._closed:  # Stopped meanwhile
            return
        converter = self._converter = TurnConverter(
            turn_id, self._emit, self.host.contents, directory=self.directory
        )
        try:
            self._show_outcome(converter, await self._run_agent(converter, turn_id, message))
        except asyncio.CancelledError:
            converter.cancel()
            raise
        except Exception as e:
            logger.exception("A turn failed", session_id=self.id)
            converter.fail(str(e) or type(e).__name__, type(e).__name__)
        finally:
            self._converter = None
            self._settle_steers()
            turns = self.chat.turns
            stopped = bool(turns) and turns[-1].state == "cancelled"
            if not stopped:  # Who stops a turn doesn't want the next one to start
                self._start_next()
            self.host.tasks.create_task(self._save_after_turn(), name=f"ahp-save-{self.id}")

    async def _save_after_turn(self) -> None:
        try:
            await self.save()
        except Exception:  # The turn itself is done
            logger.exception("Saving the session failed", session_id=self.id)

    @staticmethod
    def _show_outcome(converter: TurnConverter, outcome: TurnOutcome | None) -> None:
        match outcome:
            case TurnCancelled():
                converter.cancel()
            case TurnLimitReached(message=message):
                converter.fail(message, "limit_reached")
            case TurnRefused(reason=reason):
                converter.fail(reason, "refused")
            case TurnFailed(error=error) if not converter.errors:
                converter.fail(str(error) or type(error).__name__, type(error).__name__)
            case _:
                converter.complete()

    async def _run_agent(
        self, converter: TurnConverter, turn_id: str, message: Message
    ) -> TurnOutcome | None:
        agent = self.agent
        prompts = await to_prompts(message, self.host.resources)
        outcome: TurnOutcome | None = None
        async with self._bound() as pool_session:
            if message.model is not None:
                await self.host.catalog.select_model(agent, pool_session, message.model)
                self.model = message.model
            config = self.state.config
            if config is not None and (self.settings_changed or pool_session is None):
                self.settings_changed = False
                await self.host.catalog.apply_settings(agent, pool_session, config.values)
            env = await self._environments.get(agent, self.directory, {})
            is_command = message.text.startswith("/")
            run = agent.run_stream_with_commands if is_command else agent.run_stream
            with use_session_environment(SessionEnvironment(env=env)):
                stream = run(
                    *prompts,
                    session=pool_session,
                    session_id=self.id,
                    user_message_id=turn_id,
                    input_provider=self.input,
                )
                # Closed here if the turn is stopped, not by the garbage collector later
                async with closing(stream) as events:
                    async for event in events:
                        match event:
                            case SteerInsertedEvent(steer_id=steer_id):
                                self._on_steer_inserted(steer_id)
                            case StreamCompleteEvent(turn=turn) if turn is not None:
                                outcome = turn.outcome
                            case _:
                                pass
                        converter.handle(event)
        return outcome

    @asynccontextmanager
    async def _bound(self) -> AsyncGenerator[PoolSession | None]:
        """The agent ready for a turn of this session.

        Agents that run several sessions at once get the pool session. Others have one native
        session per instance: their turns are serialized, and the instance goes to this one's
        (None then).
        """
        agent = self.agent
        if agent.capabilities.concurrent_sessions:
            yield await self.pool_session()
            return
        async with agent.session_turn():
            if agent.session_id != self.id:
                if self.chat.turns and await agent.load_session(self.id) is not None:
                    agent.session_id = self.id
                else:
                    await agent.start_new_session()
            yield None

    async def pool_session(self) -> PoolSession:
        """The pool's session: the conversation and settings the agent works with."""
        return await self.host.pool.sessions.open(
            self.id, self.agent.name, cwd=self.directory, agent_type=self.agent.AGENT_TYPE
        )

    async def _change_settings(self) -> None:
        """Have the agent use the session's settings, from now on if it can."""
        config = self.state.config
        if config is None:
            return
        self.settings_changed = True
        if self.agent.capabilities.concurrent_sessions and self.chat.turns:
            self.settings_changed = False
            session = await self.pool_session()
            await self.host.catalog.apply_settings(self.agent, session, config.values)

    # --- end -----------------------------------------------------------------------------

    async def close(self, *, save: bool = True) -> None:
        """Stop what runs and close the channels.

        Args:
            save: Store the session a last time (not if it is about to be deleted)
        """
        if self._closed:
            return
        if self._converter is not None:
            self._converter.cancel()
        self._closed = True
        self.input.withdraw()
        run = self._run_task
        if run is not None and not run.done():
            await self._interrupt(run)
            await asyncio.wait([run])
        async with self._saving:  # Nothing is stored any more after this
            if save:
                await self._save()
        await self._environments.close()
        self.host.channels.close(self.uri)
        self.host.channels.close(self.chat_uri)
