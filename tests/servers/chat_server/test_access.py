"""Who a channel answers: deny by default, allowlists, group mention policies."""

from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from agentpool_config.chat_channels import (
    ChatServerConfig,
    DiscordChannelConfig,
    SlackChannelConfig,
    TelegramChannelConfig,
)
from agentpool_server.chat_server.channels.discord import DiscordChannel
from agentpool_server.chat_server.channels.slack import SlackChannel
from agentpool_server.chat_server.channels.telegram import TelegramChannel
from tests.servers.chat_server.fakes import FakeChannel


def _host() -> Any:
    return Mock(receive=AsyncMock(), media=Mock(), awaits_answer=Mock(return_value=False))


def test_an_empty_allowlist_admits_nobody(caplog: pytest.LogCaptureFixture):
    channel = FakeChannel(_host(), allow_from=[])
    assert not channel.admits(["123", "alice"], chat_id="c", is_group=False, mentioned=False)
    assert not channel.admits(["123", "alice"], chat_id="c", is_group=False, mentioned=False)
    assert len(channel._denied_logged) == 1  # Logged once, not per message


def test_allowlists_match_ids_and_names():
    channel = FakeChannel(_host(), allow_from=["@Alice", "42"])
    assert channel.admits(["99", "alice"], chat_id="c", is_group=False, mentioned=False)
    assert channel.admits(["42"], chat_id="c", is_group=False, mentioned=False)
    assert not channel.admits(["43", "bob"], chat_id="c", is_group=False, mentioned=False)
    assert FakeChannel(_host(), allow_from=["*"]).admits(
        ["x"], chat_id="c", is_group=False, mentioned=False
    )


@pytest.mark.parametrize(
    ("policy", "mentioned", "admitted"),
    [
        ("mention", True, True),
        ("mention", False, False),
        ("open", False, True),
        ("disabled", True, False),
    ],
)
def test_group_policies(policy: Any, mentioned: bool, admitted: bool):
    channel = FakeChannel(_host(), allow_from=["alice"], group_policy=policy)
    assert channel.admits(["alice"], chat_id="c", is_group=True, mentioned=mentioned) is admitted
    assert not channel.admits(
        ["bob"], chat_id="c", is_group=True, mentioned=True
    )  # Allowlist still applies


def test_channel_names_must_be_unique():
    tg = {"type": "telegram", "token": "x"}
    with pytest.raises(ValueError, match="unique"):
        ChatServerConfig.model_validate({"channels": [tg, tg]})
    config = ChatServerConfig.model_validate({"channels": [tg, {**tg, "name": "other"}]})
    assert [c.channel_name for c in config.channels] == ["telegram", "other"]


def _telegram_photo(user_id: int, username: str, chat_type: str = "private") -> Any:
    user = Mock(id=user_id, username=username, first_name="x", is_bot=False)
    return Mock(
        chat=Mock(id=99999, type=chat_type),
        from_user=user,
        text=None,
        caption="look",
        photo=[Mock(file_id="file-abc", file_size=10)],
        voice=None,
        audio=None,
        document=None,
        video=None,
        message_id=1,
        reply_to_message=None,
    )


async def test_an_unauthorized_telegram_photo_is_neither_downloaded_nor_answered():
    host = _host()
    config = TelegramChannelConfig(token="x", allow_from=["allowed_user"])
    channel = TelegramChannel(config, host)
    channel.bot = Mock(get_file=AsyncMock(), send_chat_action=AsyncMock())
    await channel.on_message(_telegram_photo(12345, "attacker"))
    channel.bot.get_file.assert_not_awaited()
    host.receive.assert_not_awaited()


async def test_telegram_groups_need_a_mention():
    host = _host()
    config = TelegramChannelConfig(token="x", allow_from=["*"])
    channel = TelegramChannel(config, host)
    channel.username, channel.bot_id = "my_bot", 1
    message = _telegram_photo(5, "alice", chat_type="group")
    message.photo = None
    message.caption = None
    message.text = "hello everyone"
    await channel.on_message(message)
    host.receive.assert_not_awaited()
    message.text = "@my_bot hello"
    await channel.on_message(message)
    [call] = host.receive.await_args_list
    incoming = call.args[1]
    assert incoming.text == "hello"
    assert incoming.is_group
    assert incoming.reply_to.message_id == "1"


async def test_discord_guild_messages_need_a_mention_dms_do_not():
    host = _host()
    config = DiscordChannelConfig(token="x", allow_from=["alice"])
    channel = DiscordChannel(config, host)
    channel.user_id = "777"
    author = {"id": "1", "username": "alice"}
    guild = {"id": "m1", "channel_id": "c1", "guild_id": "g", "author": author, "content": "hi"}
    await channel.on_message(guild)
    host.receive.assert_not_awaited()
    mention = {**guild, "content": "<@777> hi", "mentions": [{"id": "777"}]}
    await channel.on_message(mention)
    assert host.receive.await_args.args[1].text == "hi"
    await channel.on_message({"id": "m2", "channel_id": "dm", "author": author, "content": "yo"})
    assert host.receive.await_args.args[1].chat_id == "dm"
    stranger = {"id": "m3", "channel_id": "dm2", "author": {"id": "2"}, "content": "x"}
    await channel.on_message(stranger)
    assert host.receive.await_count == 2


async def test_slack_mentions_are_handled_once():
    host = _host()
    config = SlackChannelConfig(bot_token="x", app_token="y", allow_from=["U1"])
    channel = SlackChannel(config, host)
    channel.bot_user_id = "UBOT"
    event = {"user": "U1", "channel": "C1", "channel_type": "channel", "ts": "1.0"}
    await channel.on_event({**event, "type": "message", "text": "<@UBOT> hi"})
    host.receive.assert_not_awaited()  # The app_mention of the same message handles it
    await channel.on_event({**event, "type": "app_mention", "text": "<@UBOT> hi"})
    incoming = host.receive.await_args.args[1]
    assert incoming.text == "hi"
    assert incoming.reply_to.thread == "1.0"  # Answered in a thread
    await channel.on_event({**event, "type": "message", "text": "no mention"})
    assert host.receive.await_count == 1
    dm = {"user": "U1", "channel": "D1", "channel_type": "im", "ts": "2.0", "type": "message"}
    await channel.on_event({**dm, "text": "hello"})
    assert host.receive.await_args.args[1].reply_to.thread is None
    await channel.on_event({**dm, "user": "U2", "text": "hello"})
    assert host.receive.await_count == 2
