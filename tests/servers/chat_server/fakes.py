"""Fakes for the chat server tests: a channel recording what it is sent."""

import asyncio
from typing import TYPE_CHECKING, Any

from agentpool_config.chat_channels import TelegramChannelConfig
from agentpool_server.chat_server.channel import ChatChannel, IncomingMessage


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from contextlib import AbstractAsyncContextManager

    from agentpool_config.chat_channels import GroupPolicy
    from agentpool_server.chat_server.channel import ChannelHost, ReplyRef


class FakeChannel(ChatChannel):
    """A chat platform in memory: messages come from the test, sent ones are recorded."""

    def __init__(
        self,
        host: ChannelHost,
        *,
        name: str = "fake",
        allow_from: list[str] | None = None,
        agent: str | None = None,
        group_policy: GroupPolicy = "mention",
    ) -> None:
        config = TelegramChannelConfig(
            token="x",
            name=name,
            allow_from=["*"] if allow_from is None else allow_from,
            agent=agent,
            group_policy=group_policy,
        )
        super().__init__(config, host)
        self._group_policy = group_policy
        self.sent: list[tuple[str, str]] = []
        self.replies_to: list[ReplyRef | None] = []
        self.on_send: Callable[[str, str], Awaitable[None]] | None = None
        """Called while a text is being sent (before ``send_text`` returns)."""
        self.files: list[tuple[str, str]] = []
        self.working_chats: list[str] = []
        self.changed = asyncio.Event()

    @property
    def group_policy(self) -> GroupPolicy:
        return self._group_policy

    async def run(self) -> None:
        await asyncio.Event().wait()

    async def send_text(self, chat_id: str, text: str, *, reply_to: ReplyRef | None = None) -> None:
        self.sent.append((chat_id, text))
        self.replies_to.append(reply_to)
        self.changed.set()
        if self.on_send is not None:
            await self.on_send(chat_id, text)

    async def send_file(
        self, chat_id: str, filename: str, data: bytes, caption: str | None = None
    ) -> None:
        self.files.append((chat_id, filename))

    def working(self, chat_id: str, reply_to: ReplyRef | None) -> AbstractAsyncContextManager[None]:
        async def mark() -> None:
            self.working_chats.append(chat_id)

        return self.repeating(mark, 60.0)

    async def say(self, chat_id: str, text: str, sender_id: str = "user", **kwargs: Any) -> None:
        """A message arriving from ``chat_id`` (dropped unless the channel admits it)."""
        is_group = bool(kwargs.get("is_group"))
        mentioned = bool(kwargs.pop("mentioned", not is_group))
        if not self.admits([sender_id], chat_id=chat_id, is_group=is_group, mentioned=mentioned):
            return
        message = IncomingMessage(chat_id=chat_id, sender_id=sender_id, text=text, **kwargs)
        await self.host.receive(self, message)

    def texts(self, chat_id: str) -> list[str]:
        return [text for chat, text in self.sent if chat == chat_id]


async def wait_for(predicate: Callable[[], bool], timeout: float = 5.0) -> None:
    """Wait until ``predicate`` holds."""
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.01)
