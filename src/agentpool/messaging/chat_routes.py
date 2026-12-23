"""Chats of chat platforms that work outside a reply can be delivered to.

The chat server (``agentpool serve-chat``) talks to people on chat platforms (Telegram,
Slack, Discord, email). While it runs, each of its channels is registered here by name, so
work that ends outside a chat's turn (a scheduled job created in that chat) can still
deliver its result there, in the same process.

A turn running for a chat has a :class:`ChatScope` among its session's providers: its
``send_message`` tool writes to that chat (and no other), and :func:`current_chat` tells
tools (``cron_add``) which chat the turn belongs to.
"""

import asyncio
from dataclasses import dataclass
from pathlib import Path
import posixpath
from typing import TYPE_CHECKING, Protocol

from agentpool.log import get_logger
from agentpool.resource_providers import ResourceProvider
from agentpool.sessions.environment import current_session_providers


if TYPE_CHECKING:
    from collections.abc import Sequence

    from agentpool.agents.context import AgentContext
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

    async def send_file(
        self, chat_id: str, filename: str, data: bytes, caption: str | None = None
    ) -> None:
        """Send a file to the chat."""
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


class ChatFileError(ValueError):
    """A file the agent may not send to the chat (outside the allowed roots, a URL, ...)."""


def _inside(path: str, root: str) -> bool:
    """Whether ``path`` is ``root`` or below it (both normalized, with forward slashes)."""
    return path == root or path.startswith(root.rstrip("/") + "/")


class ChatScope(ResourceProvider):
    """Tools of a turn running for one chat: messages go to that chat only.

    The chat server gives each turn its own instance (as a session provider), so
    concurrent chats never share a target.

    Files sent with ``send_message`` must be ones the agent can legitimately produce:
    paths in the agent's execution environment under its working directory (read through
    the environment's file system, like the ``read`` tool), or under one of ``host_roots``
    on this machine (the server's directory of files people sent). URLs and other
    protocols are refused, symlinks are resolved before the check (local file systems),
    the size is checked before anything is read.
    """

    kind = "tools"

    def __init__(
        self,
        address: ChatAddress,
        delivery: ChatDelivery,
        *,
        max_file_bytes: int,
        host_roots: Sequence[str] = (),
        name: str = "chat",
    ) -> None:
        super().__init__(name=name)
        self.address = address
        self._delivery = delivery
        self._max_file_bytes = max_file_bytes
        self._host_roots = [Path(root).resolve().as_posix() for root in host_roots]

    async def get_tools(self) -> Sequence[Tool]:
        return [self.create_tool(self.send_message, category="other", open_world=True)]

    async def send_message(
        self, ctx: AgentContext, text: str, file_paths: list[str] | None = None
    ) -> str:
        """Send a message to the chat this conversation takes place in, right now.

        Your final answer is sent to the chat anyway: use this for messages before it
        (progress on a long task) or to send files.

        Args:
            ctx: The tool call's context (the agent's environment files are read from)
            text: The message (Markdown)
            file_paths: Files to send along: paths in your working directory (relative or
                absolute), or files people sent in this chat

        Returns:
            What was sent
        """
        files: list[tuple[str, bytes]] = []
        for raw in file_paths or []:
            try:
                files.append(await self.read_file(ctx, raw))
            except ChatFileError as e:
                return f"Error: {e}. Nothing was sent."
        sent: list[str] = []
        if text.strip():
            await self._delivery.send_text(self.address.chat_id, text)
            sent.append("message")
        for filename, data in files:
            await self._delivery.send_file(self.address.chat_id, filename, data)
            sent.append(filename)
        return f"Sent to {self.address}: {', '.join(sent) or 'nothing'}"

    async def read_file(self, ctx: AgentContext, raw: str) -> tuple[str, bytes]:
        """The name and content of a file the agent may send.

        Raises:
            ChatFileError: Not an allowed file, missing, or too large
        """
        from exxec import LocalExecutionEnvironment

        if "://" in raw or raw.startswith(("~", "\\")):
            msg = f"{raw!r}: only files in your working directory can be sent (no URLs)"
            raise ChatFileError(msg)
        if (host := self._host_file(raw)) is not None:
            return await asyncio.to_thread(self._read_host_file, host)
        env = ctx.agent.env
        local = isinstance(env, LocalExecutionEnvironment)
        cwd = env.cwd or (str(Path.cwd()) if local else None)
        if cwd is None:
            msg = f"{raw!r}: the agent has no working directory to send files from"
            raise ChatFileError(msg)
        if local:  # Forward slashes on Windows too, like fsspec's local file system
            root = Path(cwd).resolve().as_posix()
            path = (Path(cwd) / raw).resolve().as_posix()  # An absolute ``raw`` replaces cwd
        else:
            root = posixpath.normpath(cwd)
            path = posixpath.normpath(posixpath.join(cwd, raw))
        if not _inside(path, root):
            msg = f"{raw!r} is outside the working directory {cwd}"
            raise ChatFileError(msg)
        fs = env.get_fs()
        try:
            info = await fs._info(path)
        except FileNotFoundError as e:
            raise ChatFileError(f"{raw!r}: no such file") from e
        if info.get("type") != "file":
            raise ChatFileError(f"{raw!r} is not a file")
        self._check_size(raw, info.get("size"))
        data = await fs._cat_file(path)
        self._check_size(raw, len(data))
        return posixpath.basename(path), bytes(data)

    def _host_file(self, raw: str) -> Path | None:
        """``raw`` resolved (symlinks too), if it lies under a host root (else None)."""
        if not Path(raw).is_absolute():
            return None
        path = Path(raw).resolve()
        return path if any(_inside(path.as_posix(), root) for root in self._host_roots) else None

    def _read_host_file(self, path: Path) -> tuple[str, bytes]:
        if not path.is_file():
            raise ChatFileError(f"{str(path)!r}: no such file")
        self._check_size(path.name, path.stat().st_size)
        with path.open("rb") as file:
            data = file.read(self._max_file_bytes + 1)
        self._check_size(path.name, len(data))
        return path.name, data

    def _check_size(self, name: str, size: object) -> None:
        if not isinstance(size, int):
            raise ChatFileError(f"{name!r}: size unknown")
        if size > self._max_file_bytes:
            msg = f"{name!r} has {size} bytes, more than {self._max_file_bytes} allowed"
            raise ChatFileError(msg)
