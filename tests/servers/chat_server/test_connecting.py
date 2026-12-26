"""Channels keep trying when their platform can't be reached at the start."""

import asyncio
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock

import pytest

from agentpool_config.chat_channels import SlackChannelConfig, TelegramChannelConfig
from agentpool_server.chat_server.channels.slack import SlackChannel, _wait_after
from agentpool_server.chat_server.channels.telegram import TelegramChannel


if TYPE_CHECKING:
    from collections.abc import Callable

aiohttp = pytest.importorskip("aiohttp")
pytest.importorskip("slack_sdk")
telegram = pytest.importorskip("telegram")


@pytest.fixture(autouse=True)
def no_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agentpool_server.chat_server.channel.CONNECT_BACKOFF", 0.0)


def _slack_error(status: int, data: Any, **headers: str) -> Exception:
    from slack_sdk.errors import SlackApiError
    from slack_sdk.web.async_slack_response import AsyncSlackResponse

    response = AsyncSlackResponse(
        client=Mock(),
        http_verb="POST",
        api_url="auth.test",
        req_args={},
        data=data,
        headers=headers,
        status_code=status,
    )
    return SlackApiError("failed", response)


@pytest.mark.parametrize(
    ("make_error", "wait"),
    [
        (aiohttp.ClientConnectionError, 0),
        (TimeoutError, 0),
        (lambda: _slack_error(503, {}), 0),
        (lambda: _slack_error(429, {"error": "ratelimited"}, **{"Retry-After": "7"}), 7),
        (lambda: _slack_error(200, {"ok": False, "error": "invalid_auth"}), None),
        (ValueError, None),
    ],
)
def test_only_a_refusal_of_slack_is_final(make_error: Callable[[], Exception], wait: float | None):
    assert _wait_after(make_error()) == wait


async def test_slack_connects_once_it_can_be_reached(monkeypatch: pytest.MonkeyPatch):
    down = aiohttp.ClientConnectionError("no network")
    web = Mock(auth_test=AsyncMock(side_effect=[down, down, {"user_id": "U1"}]))
    connected = asyncio.Event()

    async def connect() -> None:
        if client.connect.await_count == 1:
            raise down
        connected.set()

    client = Mock(connect=AsyncMock(side_effect=connect), close=AsyncMock())
    monkeypatch.setattr("slack_sdk.web.async_client.AsyncWebClient", lambda **_: web)
    monkeypatch.setattr(
        "slack_sdk.socket_mode.websockets.SocketModeClient", lambda *_, **__: client
    )
    config = SlackChannelConfig(bot_token="xoxb-1", app_token="xapp-1")
    channel = SlackChannel(config, Mock())
    running = asyncio.create_task(channel.run())
    async with asyncio.timeout(10):
        await connected.wait()
    assert channel.bot_user_id == "U1"
    running.cancel()
    await asyncio.gather(running, return_exceptions=True)
    client.close.assert_awaited_once()


async def test_telegram_connects_once_it_can_be_reached(monkeypatch: pytest.MonkeyPatch):
    from telegram.error import InvalidToken, NetworkError

    user = telegram.User(1, "Bot", is_bot=True, username="my_bot")
    answers = iter([NetworkError("down"), NetworkError("down"), user, InvalidToken()])
    polling = asyncio.Event()

    async def get_me(self: Any, **kwargs: Any) -> Any:
        if isinstance(answer := next(answers), Exception):
            raise answer
        self._bot_user = answer
        return answer

    async def get_updates(self: Any, **kwargs: Any) -> Any:
        polling.set()
        await asyncio.sleep(60)

    monkeypatch.setattr(telegram.Bot, "get_me", get_me)
    monkeypatch.setattr(telegram.Bot, "get_updates", get_updates)
    monkeypatch.setattr(telegram.Bot, "set_my_commands", AsyncMock())
    channel = TelegramChannel(TelegramChannelConfig(token="1:x"), Mock())
    running = asyncio.create_task(channel.run())
    async with asyncio.timeout(10):
        await polling.wait()
    assert channel.username == "my_bot"
    running.cancel()
    await asyncio.gather(running, return_exceptions=True)
    with pytest.raises(InvalidToken):  # A bad token ends the channel
        await channel.run()
