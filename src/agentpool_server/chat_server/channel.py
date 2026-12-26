"""What a chat platform does for the chat server: receive, admit, send."""

from abc import ABC, abstractmethod
import asyncio
from contextlib import asynccontextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Protocol

from agentpool.log import get_logger
from agentpool_config.chat_channels import ALLOW_EVERYONE


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
    from contextlib import AbstractAsyncContextManager

    from agentpool_config.chat_channels import BaseChatChannelConfig, GroupPolicy
    from agentpool_server.chat_server.media import Attachment, MediaStore


logger = get_logger(__name__)


CONNECT_BACKOFF = 1.0
"""The pause before the second try to connect; it doubles with each one."""

MAX_CONNECT_BACKOFF = 60.0
"""The longest pause between two tries to connect (unless the platform asks for more)."""


@dataclass(frozen=True, slots=True)
class ReplyRef:
    """The message an answer refers to (platform-specific IDs)."""

    message_id: str
    """The message answered (Telegram / Discord message ID, Slack ``ts``, ``Message-ID``)."""
    thread: str | None = None
    """The thread to answer in (Slack ``thread_ts``)."""
    subject: str | None = None
    """Subject of the mail answered."""


@dataclass(frozen=True, slots=True)
class IncomingMessage:
    """A message from an admitted sender, as the chat server handles it."""

    chat_id: str
    """The chat it came from (its replies go there)."""
    sender_id: str
    text: str
    sender_name: str | None = None
    is_group: bool = False
    """From a chat with several people (group, channel, guild)."""
    reply_to: ReplyRef | None = None
    """What the answer refers to (threads, quoted messages, mail subjects)."""
    attachments: tuple[Attachment, ...] = field(default_factory=tuple)
    context: str | None = None
    """What the agent should know about the message besides its text (an email's sender
    and subject). Only in the prompt: commands and answers are read from ``text``."""


class ChannelHost(Protocol):
    """The server a channel hands its messages to."""

    media: MediaStore

    async def receive(self, channel: ChatChannel, message: IncomingMessage) -> None:
        """Handle a message of an admitted sender (returns quickly: turns run elsewhere)."""
        ...

    def awaits_answer(self, channel: ChatChannel, chat_id: str, sender_id: str) -> bool:
        """Whether a turn of the chat waits for an answer from ``sender_id``."""
        ...


def normalize_id(value: str) -> str:
    """A sender ID or name as allowlists compare it (``@Alice`` = ``alice``)."""
    return value.strip().removeprefix("@").lower()


class ChatChannel(ABC):
    """One chat platform connection of the chat server.

    ``run`` connects and receives until it is cancelled (reconnecting on its own); each
    message from an admitted sender (:meth:`admits`, checked before anything is
    downloaded) goes to the host. Sending splits text to the platform's limit.
    """

    max_message_length: ClassVar[int | None] = None
    """Longest message the platform takes (None: no limit)."""

    def __init__(self, config: BaseChatChannelConfig, host: ChannelHost) -> None:
        self.config = config
        self.name = config.channel_name
        self.host = host
        self.log = logger.bind(channel=self.name)
        self._allowed = {normalize_id(entry) for entry in config.allow_from}
        self._denied_logged: set[str] = set()

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r})"

    @property
    def group_policy(self) -> GroupPolicy:
        """When the bot answers in group chats (``disabled`` for platforms without)."""
        return "disabled"

    # --- Access -----------------------------------------------------------------------

    def admits(
        self, sender_ids: Sequence[str], *, chat_id: str, is_group: bool, mentioned: bool
    ) -> bool:
        """Whether a message from a sender in a chat is handled.

        ``sender_ids``: the sender's platform ID first, then other IDs and names.
        Group messages first need the group policy's consent (mentions), unless they come
        from the sender a turn of the chat asked a question; then the sender must be on the
        allowlist (empty: nobody). A denied sender is logged once.
        """
        if is_group and sender_ids:
            mentioned = mentioned or self.host.awaits_answer(self, chat_id, sender_ids[0])
        if is_group:
            match self.group_policy:
                case "disabled":
                    return False
                case "mention" if not mentioned:
                    return False
                case _:
                    pass
        if ALLOW_EVERYONE in self._allowed:
            return True
        normalized = [normalize_id(sender) for sender in sender_ids if sender]
        if any(sender in self._allowed for sender in normalized):
            return True
        key = "|".join(normalized)
        if key not in self._denied_logged:
            self._denied_logged.add(key)
            self.log.warning(
                "Sender not allowed: add one of its IDs to the channel's allow_from",
                sender_ids=list(sender_ids),
            )
        return False

    # --- Connection -------------------------------------------------------------------

    @abstractmethod
    async def run(self) -> None:
        """Connect and receive messages until cancelled.

        Reconnects after transient failures; raises on fatal ones (a rejected token).
        """

    async def connecting[T](
        self, connect: Callable[[], Awaitable[T]], wait_after: Callable[[Exception], float | None]
    ) -> T:
        """Connect for the first time, trying again while the platform can't be reached.

        The server may start before the network is up, say.

        Args:
            connect: One try
            wait_after: The least seconds to wait after an error, None for a fatal one
        """
        backoff = CONNECT_BACKOFF
        while True:
            try:
                return await connect()
            except Exception as e:
                if (least := wait_after(e)) is None:
                    raise
                pause = max(least, backoff)
                self.log.warning("Connecting failed, trying again", error=str(e), seconds=pause)
            await asyncio.sleep(pause)
            backoff = min(backoff * 2, MAX_CONNECT_BACKOFF)

    # --- Sending ----------------------------------------------------------------------

    @abstractmethod
    async def send_text(self, chat_id: str, text: str, *, reply_to: ReplyRef | None = None) -> None:
        """Send ``text`` (Markdown) to the chat, split to the platform's limit."""

    @abstractmethod
    async def send_file(
        self, chat_id: str, filename: str, data: bytes, caption: str | None = None
    ) -> None:
        """Send a file (already read and size-checked) to the chat."""

    def working(self, chat_id: str, reply_to: ReplyRef | None) -> AbstractAsyncContextManager[None]:
        """Show that the agent works on the chat's message while the block runs.

        Default: nothing. Platforms show a typing indicator or a reaction.
        """
        return nullcontext()

    @staticmethod
    @asynccontextmanager
    async def repeating(
        action: Callable[[], Awaitable[Any]], interval: float
    ) -> AsyncGenerator[None]:
        """Run ``action`` every ``interval`` seconds while the block runs (typing indicators).

        Failures of the action are logged and don't end the block.
        """

        async def repeat() -> None:
            while True:
                try:
                    await action()
                except Exception:
                    logger.debug("Chat activity indicator failed", exc_info=True)
                await asyncio.sleep(interval)

        task = asyncio.create_task(repeat())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
