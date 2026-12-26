"""The chat server: agents answering people on chat platforms."""

import asyncio
from collections import deque
from dataclasses import dataclass, field
import re
from typing import TYPE_CHECKING, Any

from upathtools import to_upath

from agentpool.messaging.chat_routes import (
    ChatAddress,
    ChatScope,
    register_chat_channel,
    unregister_chat_channel,
)
from agentpool.sessions.environment import SessionEnvironment, use_session_environment
from agentpool_config.chat_channels import CHANNEL_NAME_PATTERN
from agentpool_server.base import BaseServer
from agentpool_server.chat_server.asking import ChatInputProvider
from agentpool_server.chat_server.media import MediaStore
from agentpool_server.chat_server.sessions import ChatSessionIds


if TYPE_CHECKING:
    from collections.abc import Sequence

    from agentpool import AgentPool
    from agentpool.agents.base_agent import BaseAgent
    from agentpool.sessions import Session
    from agentpool_config.chat_channels import ChatServerConfig
    from agentpool_server.chat_server.channel import ChatChannel, IncomingMessage


HELP_TEXT = """\
Talk to me like in any chat: each message continues our conversation.

Commands:
/new: start a new conversation (the old one stays stored)
/help: show this help

When I want to run a tool that needs your approval, I ask here: answer yes, always, \
no (with what to do instead) or stop."""

COMMAND_PREFIXES = ("/", "!")
"""Commands start with ``/`` (``!`` where ``/`` is taken, as in Slack)."""


def parse_command(text: str) -> str | None:
    """The chat command in a message's first line (``new``, ``help``, ...), None for other text.

    Below it, an email has greetings and a name.
    """
    stripped = text.strip().partition("\n")[0].rstrip()
    if not stripped or stripped[0] not in COMMAND_PREFIXES or " " in stripped:
        return None
    command = stripped[1:].split("@", 1)[0].lower()  # Telegram: /new@my_bot
    return command if command.isalpha() else None


@dataclass
class _Question:
    """A question of a running turn, posted to its chat."""

    sender_id: str
    """Who sent the message whose turn asks: only their answer counts."""
    answer: asyncio.Future[str]


@dataclass
class _Chat:
    """A chat's turns (one at a time, in order) and the question it waits on."""

    address: ChatAddress
    channel: ChatChannel
    queue: deque[IncomingMessage] = field(default_factory=deque)
    worker: asyncio.Task[None] | None = None
    question: _Question | None = None
    """The posted question of a running turn that its sender's next message answers."""
    asking: asyncio.Lock = field(default_factory=asyncio.Lock)
    """One question at a time (a turn may ask for several tool calls at once)."""


class ChatServer(BaseServer):
    """Serves the pool's agents on chat platforms (Telegram, Slack, Discord, email).

    Each chat (channel + chat ID) continues a standing session (``chat/<channel>/<chat
    id>``, in the pool's session registry and storage, so it resumes after a restart);
    ``/new`` starts the chat's next one. A chat's messages run one turn after another;
    different chats run concurrently. While a turn runs, the chat shows it (typing,
    reaction); tool approvals and questions are asked in the chat
    (:class:`ChatInputProvider`); the turn has a ``send_message`` tool for this chat
    (:class:`ChatScope`). The channels are registered as chat routes, so cron jobs created
    in a chat deliver their results there.
    """

    def __init__(
        self,
        pool: AgentPool[Any],
        config: ChatServerConfig | None = None,
        *,
        agent: str | None = None,
        channels: Sequence[ChatChannel] | None = None,
        name: str | None = None,
        raise_exceptions: bool = False,
    ) -> None:
        """Serve ``pool``'s agents on the configured channels.

        Args:
            pool: The pool whose agents answer
            config: The server's config (default: the manifest's ``chat_server``)
            agent: The agent of channels that name none (overrides ``config.agent``)
            channels: Channels to serve instead of the configured ones
            name: Server name
            raise_exceptions: Raise errors of the server instead of logging them
        """
        super().__init__(pool, name=name, raise_exceptions=raise_exceptions)
        self.config = config if config is not None else pool.manifest.chat_server
        self.default_agent = agent or self.config.agent
        self.media = MediaStore(
            max_file_bytes=self.config.max_media_bytes,
            max_total_bytes=self.config.max_media_total_bytes,
        )
        state = to_upath(self.config.state_path).expanduser() if self.config.state_path else None
        self.session_ids = ChatSessionIds(state)
        if channels is None:
            channels = [channel.get_channel(self) for channel in self.config.channels]
        self.channels = list(channels)
        self._chats: dict[ChatAddress, _Chat] = {}

    # --- Lifecycle --------------------------------------------------------------------

    def agent_for(self, channel: ChatChannel) -> BaseAgent[Any, Any]:
        """The agent answering on ``channel``.

        Raises:
            ValueError: The configured agent is not in the pool
        """
        name = channel.config.agent or self.default_agent
        if name is None:
            return self.pool.main_agent
        if (agent := self.pool.all_agents.get(name)) is None:
            msg = f"Chat channel {channel.name!r}: no agent {name!r} in the pool"
            raise ValueError(msg)
        return agent

    async def _start_async(self) -> None:
        """Run the channels until they all ended (or the server is cancelled)."""
        if not self.channels:
            msg = "No chat channels configured (chat_server.channels)"
            raise ValueError(msg)
        names = [channel.name for channel in self.channels]
        if len(set(names)) != len(names):
            msg = f"Chat channel names must be unique: {names}"
            raise ValueError(msg)
        if invalid := [name for name in names if not re.fullmatch(CHANNEL_NAME_PATTERN, name)]:
            msg = f"Chat channel names may hold letters, digits, '.', '_', '-': {invalid}"
            raise ValueError(msg)
        for channel in self.channels:
            self.agent_for(channel)  # Fail early on a missing agent
        self.media.open()
        registered: list[ChatChannel] = []
        tasks: list[asyncio.Task[None]] = []
        try:
            for channel in self.channels:
                register_chat_channel(channel.name, channel)
                registered.append(channel)
            tasks = [
                asyncio.create_task(self._run_channel(channel), name=f"chat-{channel.name}")
                for channel in self.channels
            ]
            await asyncio.wait(tasks)  # Unlike gather, cancelling it leaves them running
        finally:
            # The chats' turns first, while their channels can still send
            await self.task_manager.cancel_tasks()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for channel in registered:
                unregister_chat_channel(channel.name, channel)
            self._chats.clear()
            self.media.close()

    async def _run_channel(self, channel: ChatChannel) -> None:
        self.log.info("Chat channel starting", channel=channel.name, agent=channel.config.agent)
        try:
            await channel.run()
        except asyncio.CancelledError:
            raise
        except Exception:
            self.log.exception("Chat channel stopped", channel=channel.name)
        else:
            self.log.info("Chat channel ended", channel=channel.name)
        finally:  # Nothing is delivered to it anymore (cron results wait for the next run)
            unregister_chat_channel(channel.name, channel)

    # --- Messages ---------------------------------------------------------------------

    def _chat(self, channel: ChatChannel, chat_id: str) -> _Chat:
        address = ChatAddress(channel.name, chat_id)
        if (chat := self._chats.get(address)) is None:
            chat = self._chats[address] = _Chat(address, channel)
        return chat

    def awaits_answer(self, channel: ChatChannel, chat_id: str, sender_id: str) -> bool:
        """Whether a turn of the chat waits for an answer from ``sender_id``.

        Channels admit that sender's next group message without a mention.
        """
        chat = self._chats.get(ChatAddress(channel.name, chat_id))
        question = chat.question if chat is not None else None
        return question is not None and question.sender_id == sender_id

    async def receive(self, channel: ChatChannel, message: IncomingMessage) -> None:
        """Handle a message of an admitted sender.

        ``/help`` is answered right away. A message from the sender whose turn waits for
        an answer (to a question already posted) answers it; anything else queues up for
        the chat's turns (``/new`` too, so it applies after what was sent before it).
        """
        chat = self._chat(channel, message.chat_id)
        if parse_command(message.text) in {"help", "start"}:
            await channel.send_text(message.chat_id, HELP_TEXT, reply_to=message.reply_to)
            return
        question = chat.question
        if (
            question is not None
            and question.sender_id == message.sender_id
            and not question.answer.done()
        ):
            question.answer.set_result(message.text)
            return
        chat.queue.append(message)
        if chat.worker is None or chat.worker.done():
            name = f"chat-{chat.address}"
            chat.worker = self.task_manager.create_task(self._work(chat), name=name)

    async def _work(self, chat: _Chat) -> None:
        """Run the chat's queued messages, one after another."""
        while chat.queue:
            message = chat.queue.popleft()
            try:
                await self._handle(chat, message)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.log.exception("Chat turn failed", chat=str(chat.address))
                text = f"Sorry, that failed ({type(e).__name__}). Please try again."
                try:
                    await chat.channel.send_text(chat.address.chat_id, text)
                except Exception:
                    self.log.exception("Could not report the failure", chat=str(chat.address))

    async def _handle(self, chat: _Chat, message: IncomingMessage) -> None:
        chat_id = chat.address.chat_id
        if parse_command(message.text) == "new":
            session_id = self.session_ids.start_new(chat.address)
            self.log.info("Chat started over", chat=str(chat.address), session_id=session_id)
            text = "Started a new conversation."
            if "\n" in message.text.strip():  # Maybe more than a greeting and a name
                text += " What you wrote below the command was not read."
            await chat.channel.send_text(chat_id, text)
            return
        agent = self.agent_for(chat.channel)
        session = await self.open_session(agent, chat.address)
        scope = ChatScope(
            chat.address,
            chat.channel,
            max_file_bytes=self.media.max_file_bytes,
            host_roots=[self.media.directory.path],
        )
        environment = SessionEnvironment(env=agent.env, providers=(scope,))
        provider = ChatInputProvider(lambda question: self._ask(chat, message, question))
        async with chat.channel.working(chat_id, message.reply_to):
            with use_session_environment(environment):
                async with agent.session_turn():
                    result = await agent.run(
                        self.prompt_of(message), session=session, input_provider=provider
                    )
        text = str(result.content).strip() or "(no answer)"
        await chat.channel.send_text(chat_id, text, reply_to=message.reply_to)

    async def open_session(self, agent: BaseAgent[Any, Any], address: ChatAddress) -> Session:
        """The session the chat continues (registered, else restored from storage, else new)."""
        return await self.pool.sessions.open(
            self.session_ids.current(address), agent.name, agent_type=agent.AGENT_TYPE
        )

    @staticmethod
    def prompt_of(message: IncomingMessage) -> str:
        """The agent's prompt for a message: who wrote it, its text, its files.

        The sender is named in groups, the channel's ``context`` (an email's sender and
        subject) goes first.
        """
        parts = [message.text.strip()] if message.text.strip() else []
        if message.is_group:
            sender = message.sender_name or message.sender_id
            parts.insert(0, f"[{sender}]:")
        if message.context:
            parts.insert(0, message.context)
        parts += [attachment.describe() for attachment in message.attachments]
        return "\n".join(parts) or "(empty message)"

    async def _ask(self, chat: _Chat, message: IncomingMessage, question: str) -> str | None:
        """Ask the sender of ``message`` in the chat and wait for their answer.

        The question goes where the answer to ``message`` goes (its thread). Only once it
        is posted do messages count as answers, and only those of the same sender.
        None: no answer in time.
        """
        chat_id = chat.address.chat_id
        async with chat.asking:
            await chat.channel.send_text(chat_id, question, reply_to=message.reply_to)
            pending = _Question(message.sender_id, asyncio.get_running_loop().create_future())
            chat.question = pending
            try:
                return await asyncio.wait_for(pending.answer, self.config.approval_timeout)
            except TimeoutError:
                text = "No answer in time: treated as no."
                await chat.channel.send_text(chat_id, text, reply_to=message.reply_to)
                return None
            finally:
                chat.question = None
