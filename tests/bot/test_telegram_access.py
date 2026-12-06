"""Unauthorized Telegram senders cost nothing (#78.1)."""

from typing import Any
from unittest.mock import AsyncMock, Mock

from agentpool_bot.bus import MessageBus
from agentpool_bot.channels.telegram import TelegramChannel
from agentpool_bot.config import TelegramConfig


def _photo_update(user_id: int, username: str) -> Any:
    user = Mock(id=user_id, username=username, first_name="x")
    message = Mock(
        chat_id=99999,
        text=None,
        caption="look",
        photo=[Mock(file_id="file-abcdefghijklmnop", mime_type="image/jpeg")],
        voice=None,
        audio=None,
        document=None,
        message_id=1,
        chat=Mock(type="private"),
    )
    return Mock(message=message, effective_user=user)


async def test_an_unauthorized_photo_is_neither_downloaded_nor_answered() -> None:
    bus = MessageBus()
    channel = TelegramChannel(TelegramConfig(token="dummy", allow_from=["allowed_user"]), bus)
    channel._app = Mock(bot=Mock(get_file=AsyncMock(), send_chat_action=AsyncMock()))

    await channel._on_message(_photo_update(12345, "attacker"), Mock())

    channel._app.bot.get_file.assert_not_awaited()
    assert channel._typing_tasks == {}
    assert channel._chat_ids == {}
    assert bus.inbound.qsize() == 0
