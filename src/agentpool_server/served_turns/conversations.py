"""Conversations of the served agent: which session a request's turn runs in.

A response id names a point in a session: the session and the id of the response's
final message (AG-UI's threads keep theirs to themselves). It picks the session to run in:

- none: a new session;
- the latest response of a session, while no turn of it runs: that session;
- an older response, or the latest while a turn of it runs: a fork of the session at
  that message (so two clients never interleave one history).

Ids are encoded, not stored, so they work after a restart: the history comes from
storage. With ``store: false`` the turn is not added to the history, and the response
gets an id that can't be continued.
"""

import base64
import binascii
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Self
from uuid import uuid4

import anyio
from pydantic_ai import ModelResponse, TextPart

from agentpool.agents.agui_agent import AGUIAgent
from agentpool.agents.events import StreamCompleteEvent
from agentpool.agents.exceptions import UnsupportedOperationError
from agentpool.agents.native_agent import Agent
from agentpool.log import get_logger
from agentpool.messaging import ChatMessage
from agentpool.messaging.spoken import spoken
from agentpool.sessions.environment import SessionEnvironment, use_session_environment
from agentpool.utils.identifiers import generate_session_id


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Sequence

    from pydantic_ai import UserContent

    from agentpool import AgentPool
    from agentpool.agents.base_agent import BaseAgent
    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.resource_providers import ResourceProvider
    from agentpool.sessions import Session
    from agentpool.ui.base import InputProvider


logger = get_logger(__name__)

RESPONSE_ID_PREFIX = "resp_"
_SEPARATOR = "\x1f"


class ResponseNotFoundError(LookupError):
    """``previous_response_id`` names no response this server can continue."""

    def __init__(self, response_id: str) -> None:
        self.response_id = response_id
        super().__init__(f"Response {response_id!r} not found")


class ConversationConflictError(RuntimeError):
    """The turn can't run where the request asks: the agent can't branch the session."""


@dataclass(frozen=True)
class ResponseRef:
    """The point in a session a response id names."""

    session_id: str
    message_id: str
    """The final message of the response's turn."""
    part: int | None = None
    """Which response of its turn (a turn waiting for client tool results spans several)."""

    def encode(self) -> str:
        """The response id (URL-safe)."""
        fields = [self.session_id, self.message_id]
        if self.part is not None:
            fields.append(str(self.part))
        raw = _SEPARATOR.join(fields).encode()
        return RESPONSE_ID_PREFIX + base64.urlsafe_b64encode(raw).decode().rstrip("=")

    @classmethod
    def decode(cls, response_id: str) -> Self | None:
        """The reference in ``response_id``, or None if it holds none (e.g. ``store: false``)."""
        if not response_id.startswith(RESPONSE_ID_PREFIX):
            return None
        body = response_id.removeprefix(RESPONSE_ID_PREFIX)
        try:
            raw = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)).decode()
        except binascii.Error, UnicodeDecodeError:
            return None
        match raw.split(_SEPARATOR):
            case [str(session_id), str(message_id)] if session_id and message_id:
                return cls(session_id, message_id)
            case [str(session_id), str(message_id), str(part)] if (
                session_id and message_id and part.isdigit()
            ):
                return cls(session_id, message_id, int(part))
            case _:
                return None


def unstored_response_id() -> str:
    """An id for a response that was not stored (``store: false``): never continuable."""
    return f"{RESPONSE_ID_PREFIX}{uuid4().hex}"


@dataclass(frozen=True)
class ContextMessage:
    """A message of the conversation a request brings along (before its prompt)."""

    role: Literal["user", "assistant"]
    text: str


@dataclass(frozen=True)
class RequestInput:
    """A request's input, split into what the turn needs."""

    prompt: list[UserContent]
    """The final user message: the turn's prompt."""
    context: list[ContextMessage] = field(default_factory=list)
    """The messages before it (a client bringing its conversation along)."""
    instructions: str | None = None
    """``instructions`` and the system and developer messages of the input."""
    tool_outputs: dict[str, str] = field(default_factory=dict)
    """Results of client tool calls (``function_call_output``), by call id."""


def as_context(messages: Sequence[ChatMessage[Any]]) -> list[ContextMessage]:
    """Stored messages as context messages (their text, the prompts included)."""
    return [
        ContextMessage(role="user" if said.role == "user" else "assistant", text=said.text)
        for said in spoken(messages)
    ]


def transcript(context: Sequence[ContextMessage]) -> str:
    """``context`` as text, for agents whose backend keeps its own history."""
    lines = [f"{m.role}: {m.text}" for m in context]
    return "<conversation>\n" + "\n\n".join(lines) + "\n</conversation>"


def context_messages(
    context: Sequence[ContextMessage], session_id: str | None = None
) -> list[ChatMessage[Any]]:
    """``context`` as history messages of ``session_id``, each pointing at the one before."""
    messages: list[ChatMessage[Any]] = []
    parent: str | None = None
    for item in context:
        match item.role:
            case "user":
                message = ChatMessage.user_prompt(
                    item.text, session_id=session_id, parent_id=parent
                )
            case "assistant":
                response = ModelResponse(parts=[TextPart(item.text)])
                message = ChatMessage.from_pydantic_ai(
                    item.text, response, session_id=session_id, parent_id=parent
                )
        messages.append(message)
        parent = message.message_id
    return messages


@dataclass
class Turn:
    """One turn of the served agent, in the session the request picked."""

    agent: BaseAgent[Any, Any]
    session_id: str
    store: bool
    session: Session | None = None
    """The pool session (agents with concurrent sessions); None: the agent's own session."""
    prompt_prefix: list[UserContent] = field(default_factory=list)
    """Sent before the request's prompts (instructions, for agents that don't take them)."""
    environment: SessionEnvironment | None = None
    """The turn's session environment (instructions, client tools), if it has one."""
    input_provider: InputProvider | None = None
    """Who the turn asks (approvals, input); None: the agent's own provider."""
    reply_id: str = field(default_factory=lambda: str(uuid4()))
    """The id of the turn's final message, set before it runs (the response id holds it)."""
    part: int | None = None
    """Which response of the turn is streaming (None: the turn has one response)."""
    _unstored_id: str = field(default_factory=unstored_response_id)

    @property
    def response_id(self) -> str:
        """The id of the turn's current response (known before it runs, for streaming)."""
        if not self.store:
            return self._unstored_id if self.part is None else f"{self._unstored_id}_{self.part}"
        return ResponseRef(self.session_id, self.reply_id, self.part).encode()

    async def run_stream(
        self, prompts: Sequence[UserContent]
    ) -> AsyncIterator[RichAgentStreamEvent[Any]]:
        """The turn's events; its final message gets ``reply_id``.

        The turn's environment is current while it runs, in the task that runs it (a
        live turn's own task, not the request's).
        """
        with use_session_environment(self.environment):
            async for event in self.agent.run_stream(
                *self.prompt_prefix,
                *prompts,
                session=self.session,
                session_id=self.session_id,
                store_history=self.store,
                message_id=self.reply_id,
                input_provider=self.input_provider,
            ):
                yield event

    async def final_message(self, prompts: Sequence[UserContent]) -> ChatMessage[Any]:
        """Run the turn to its end: its final message."""
        message: ChatMessage[Any] | None = None
        async for event in self.run_stream(prompts):
            if isinstance(event, StreamCompleteEvent):
                message = event.message
        if message is None:
            msg = "The turn ended without a final message"
            raise RuntimeError(msg)
        return message


class Conversations:
    """Picks, opens and forks the sessions requests' turns run in."""

    def __init__(
        self, pool: AgentPool[Any], agent: BaseAgent[Any, Any], configured_model: str | None
    ) -> None:
        """Serve conversations with ``agent``.

        Args:
            pool: The pool (its session registry and storage)
            agent: The served agent
            configured_model: What an omitted ``model`` means (the agent's at startup)
        """
        self.pool = pool
        self.agent = agent
        self.configured_model = configured_model
        self._busy: set[str] = set()
        """Sessions with a turn of this server running (continuing one forks it)."""

    @asynccontextmanager
    async def turn(
        self,
        previous_response_id: str | None,
        *,
        model: str | None,
        instructions: str | None,
        store: bool = True,
        context: Sequence[ContextMessage] = (),
        history: Sequence[ChatMessage[Any]] | None = None,
        providers: Sequence[ResourceProvider] = (),
    ) -> AsyncGenerator[Turn]:
        """The turn of a request, ready to run while the block runs.

        Args:
            previous_response_id: The response to continue from (None: a new conversation)
            model: The model to run with (None: the agent's configured model)
            instructions: The request's instructions, for this turn only
            store: Whether the turn is added to the session's history
            context: Messages the request brings before its prompt. A new conversation of
                an agent whose history is ours starts with them as history; otherwise
                (agents whose backend keeps it, a continued conversation) they go before
                the prompt.
            history: The same messages in full (tool calls, media), if the request has them
            providers: Tools of this turn only (the request's client tools)

        Raises:
            ResponseNotFoundError: ``previous_response_id`` names no stored response
            ConversationConflictError: The agent can't branch the session there
        """
        ref = None
        if previous_response_id is not None:
            ref = ResponseRef.decode(previous_response_id)
            if ref is None:
                raise ResponseNotFoundError(previous_response_id)
        prefix: list[UserContent] = []
        session_instructions = ""
        if instructions:
            if self.agent.capabilities.session_instructions:
                session_instructions = instructions
            else:  # Agents that don't take session instructions get them with the prompt
                prefix.append(f"<instructions>\n{instructions}\n</instructions>")
        environment = None
        if session_instructions or providers:
            environment = SessionEnvironment(
                env=self.agent.env, instructions=session_instructions, providers=tuple(providers)
            )
        seed: list[ChatMessage[Any]] = []
        if ref is None and self.keeps_history:
            seed = list(history) if history is not None else context_messages(context)
        elif context:
            prefix.append(transcript(context))
        if self.agent.capabilities.concurrent_sessions:
            session_turn = self._session_turn(ref, model, store, previous_response_id, seed)
            async with session_turn as turn:
                turn.prompt_prefix = prefix
                turn.environment = environment
                yield turn
        else:
            async with self.agent.session_turn():  # One native session: turns take turns
                turn = await self._bind(ref, model, store, previous_response_id)
                turn.prompt_prefix = prefix
                turn.environment = environment
                yield turn

    @asynccontextmanager
    async def _session_turn(
        self,
        ref: ResponseRef | None,
        model: str | None,
        store: bool,
        response_id: str | None,
        seed: Sequence[ChatMessage[Any]],
    ) -> AsyncGenerator[Turn]:
        """A turn in a pool session (agents running sessions concurrently)."""
        created = False  # A session made for this turn (removed again if nothing is stored)
        if ref is None:
            session = await self._new_session(seed, store)
            created = True
        else:
            assert response_id is not None
            source = await self._open(ref, response_id)
            last = source.history.get_history()[-1].message_id
            if last == ref.message_id and not self._is_running(source.session_id):
                session = source
            else:
                session = await self._fork(source, ref.message_id)
                created = True
        self._busy.add(session.session_id)
        try:
            if session.overrides.model != model:
                session.overrides = session.overrides.model_copy(update={"model": model})
            yield Turn(self.agent, session.session_id, store, session=session)
        finally:
            self._busy.discard(session.session_id)
            if created and not store:
                await self._drop(session)

    async def messages_until(self, response_id: str) -> list[ChatMessage[Any]]:
        """The conversation of a response, up to and including it.

        Raises:
            ResponseNotFoundError: ``response_id`` names no stored response
        """
        ref = ResponseRef.decode(response_id)
        if ref is None:
            raise ResponseNotFoundError(response_id)
        if (session := self.pool.sessions.get(ref.session_id)) is not None:
            if session.agent_name != self.agent.name:  # Another agent's conversation
                raise ResponseNotFoundError(response_id)
            messages = session.history.get_history()
        else:
            stored = await self.pool.storage.load_session(ref.session_id)
            if stored is None or stored.agent_name != self.agent.name:
                raise ResponseNotFoundError(response_id)
            messages = await self.pool.storage.get_session_messages(ref.session_id)
        ids = [m.message_id for m in messages]
        if ref.message_id not in ids:
            raise ResponseNotFoundError(response_id)
        return list(messages[: ids.index(ref.message_id) + 1])

    @property
    def keeps_history(self) -> bool:
        """Whether the agent's history is ours, so it can be seeded."""
        return isinstance(self.agent, Agent | AGUIAgent)

    async def _new_session(self, seed: Sequence[ChatMessage[Any]], store: bool) -> Session:
        """A new pool session, starting with ``seed`` as its history (stored with ``store``)."""
        session_id = generate_session_id()
        messages = [replace(message, session_id=session_id) for message in seed]
        session = self.pool.sessions.create(
            self.agent.name,
            session_id=session_id,
            agent_type=self.agent.AGENT_TYPE,
            messages=messages,
        )
        if messages and store:  # So a restored session has them too
            await self.pool.storage.log_session(
                session_id=session_id,
                node_name=self.agent.name,
                model=self.agent.model_name,
                agent_type=self.agent.AGENT_TYPE,
            )
            await self.pool.storage.replace_conversation_messages(session_id, messages)
        return session

    async def _open(self, ref: ResponseRef, response_id: str) -> Session:
        """The session ``ref`` points into (registered, else restored from storage)."""
        sessions = self.pool.sessions
        if (registered := sessions.get(ref.session_id)) is not None:
            if registered.agent_name != self.agent.name:  # Another agent's: never rebind it
                raise ResponseNotFoundError(response_id)
        else:
            stored = await self.pool.storage.load_session(ref.session_id)
            if stored is None or stored.agent_name != self.agent.name:
                raise ResponseNotFoundError(response_id)
        session = await sessions.open(
            ref.session_id, self.agent.name, agent_type=self.agent.AGENT_TYPE
        )
        if not any(m.message_id == ref.message_id for m in session.history.get_history()):
            raise ResponseNotFoundError(response_id)
        return session

    async def _fork(self, source: Session, message_id: str) -> Session:
        try:
            return await self.agent.fork_session(at_message_id=message_id, session=source)
        except UnsupportedOperationError as e:
            msg = (
                f"Cannot continue from this response: {e}. Continue from the latest "
                "response of the conversation once its turn has finished."
            )
            raise ConversationConflictError(msg) from e

    def _is_running(self, session_id: str) -> bool:
        return session_id in self._busy or self.agent.turn_running(session_id)

    async def _bind(
        self, ref: ResponseRef | None, model: str | None, store: bool, response_id: str | None
    ) -> Turn:
        """Bind the agent's own session to the turn's (agents with one native session).

        They continue a conversation only from its latest response (their backend session
        can't be branched here); turns are serialized by the caller.
        """
        agent = self.agent
        if ref is None:
            await agent.start_new_session()
            session_id = generate_session_id()
        else:
            assert response_id is not None
            if agent.session_id != ref.session_id:
                if await agent.load_session(ref.session_id) is None:
                    raise ResponseNotFoundError(response_id)
                agent.session_id = ref.session_id
            history = agent.conversation.get_history()
            if not any(m.message_id == ref.message_id for m in history):
                raise ResponseNotFoundError(response_id)
            if history[-1].message_id != ref.message_id:
                msg = (
                    f"Cannot continue from this response: {agent.name} continues a "
                    "conversation only from its latest response"
                )
                raise ConversationConflictError(msg)
            session_id = ref.session_id
        await self._set_model(model)
        return Turn(agent, session_id, store)

    async def _set_model(self, model: str | None) -> None:
        """Set the agent's own model for the turn (None: its configured model)."""
        target = model or self.configured_model
        if target and self.agent.model_name != target:
            await self.agent.set_model(target)

    async def _drop(self, session: Session) -> None:
        """Forget a session made for a turn that stored nothing (also if the client left)."""
        self.pool.sessions.remove(session.session_id)
        with anyio.CancelScope(shield=True):
            await self.pool.storage.delete_session(session.session_id)
            await self.pool.delete_backend_session(session.data)
