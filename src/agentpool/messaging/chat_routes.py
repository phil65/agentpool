"""Chats of chat platforms that work outside a reply can be delivered to.

The chat server (``agentpool serve-chat``) talks to people on chat platforms (Telegram,
Slack, Discord, email). While it runs, each of its channels is registered here by name, so
work that ends outside a chat's turn (a scheduled job created in that chat) can still
deliver its result there, in the same process.

A turn running for a chat has a :class:`ChatScope` among its session's providers: its
``send_message`` tool writes to that chat (and no other), and :func:`current_chat` tells
tools (``cron_add``) which chat the turn belongs to.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from upathtools import to_upath

from agentpool.log import get_logger
from agentpool.resource_providers import ResourceProvider
from agentpool.sessions.environment import current_session_providers


if TYPE_CHECKING:
    from collections.abc import Sequence

    from upath import UPath

    from agentpool.tools.base import Tool


logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ChatAddress:
    """One chat of one channel of the chat server."""

    channel: str
    """Name of the chat server's channel (its config's ``name``)."""

    chat_id: str
    """The chat on that platform (Telegram chat ID, Slack channel, address, ...)."""

    def __str__(self) -> str:
        return f"{self.channel}:{self.chat_id}"


class ChatDelivery(Protocol):
    """What delivers messages to the chats of one channel."""

    async def send_text(self, chat_id: str, text: str) -> None:
        """Send ``text`` (Markdown) to the chat, split to the platform's limit."""
        ...

    async def send_file(self, chat_id: str, path: UPath, caption: str | None = None) -> None:
        """Send the file at ``path`` to the chat."""
        ...


class ChatRouteError(LookupError):
    """No channel of that name runs in this process."""


_ROUTES: dict[str, ChatDelivery] = {}


def register_chat_channel(name: str, delivery: ChatDelivery) -> None:
    """Make the chats of channel ``name`` reachable through ``delivery``.

    Raises:
        ValueError: Another channel of that name is registered (names are unique)
    """
    if (existing := _ROUTES.get(name)) is not None and existing is not delivery:
        msg = f"A chat channel named {name!r} is already running in this process"
        raise ValueError(msg)
    _ROUTES[name] = delivery


def unregister_chat_channel(name: str, delivery: ChatDelivery) -> None:
    """Remove the route of channel ``name`` (if it is still ``delivery``'s)."""
    if _ROUTES.get(name) is delivery:
        del _ROUTES[name]


def chat_delivery(address: ChatAddress) -> ChatDelivery:
    """What delivers to ``address``.

    Raises:
        ChatRouteError: The address's channel doesn't run in this process
    """
    if (delivery := _ROUTES.get(address.channel)) is None:
        msg = f"No chat channel {address.channel!r} runs in this process"
        raise ChatRouteError(msg)
    return delivery


async def deliver_to_chat(address: ChatAddress, text: str) -> None:
    """Send ``text`` to the chat at ``address``.

    Raises:
        ChatRouteError: The address's channel doesn't run in this process
    """
    await chat_delivery(address).send_text(address.chat_id, text)


def current_chat() -> ChatAddress | None:
    """The chat whose turn runs in this context (None outside the chat server's turns)."""
    for provider in current_session_providers():
        if isinstance(provider, ChatScope):
            return provider.address
    return None


class ChatScope(ResourceProvider):
    """Tools of a turn running for one chat: messages go to that chat only.

    The chat server gives each turn its own instance (as a session provider), so
    concurrent chats never share a target.
    """

    kind = "tools"

    def __init__(
        self,
        address: ChatAddress,
        delivery: ChatDelivery,
        *,
        max_file_bytes: int,
        name: str = "chat",
    ) -> None:
        super().__init__(name=name)
        self.address = address
        self._delivery = delivery
        self._max_file_bytes = max_file_bytes

    async def get_tools(self) -> Sequence[Tool]:
        return [self.create_tool(self.send_message, category="other", open_world=True)]

    async def send_message(self, text: str, file_paths: list[str] | None = None) -> str:
        """Send a message to the chat this conversation takes place in, right now.

        Your final answer is sent to the chat anyway: use this for messages before it
        (progress on a long task) or to send files.

        Args:
            text: The message (Markdown)
            file_paths: Files to send along (local paths or URLs)

        Returns:
            What was sent
        """
        sent: list[str] = []
        if text.strip():
            await self._delivery.send_text(self.address.chat_id, text)
            sent.append("message")
        for raw in file_paths or []:
            path = to_upath(raw)
            if not path.is_file():
                return f"Error: no file at {raw!r} (sent so far: {', '.join(sent) or 'nothing'})"
            if (size := path.stat().st_size) > self._max_file_bytes:
                return f"Error: {raw!r} has {size} bytes, more than {self._max_file_bytes} allowed"
            await self._delivery.send_file(self.address.chat_id, path)
            sent.append(path.name)
        return f"Sent to {self.address}: {', '.join(sent) or 'nothing'}"
