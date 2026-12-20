"""Discord gateway sessions: resumed after a drop, identified anew when they can't be."""

import json
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock

import httpx2

from agentpool_config.chat_channels import DiscordChannelConfig
from agentpool_server.chat_server.channels.discord import (
    OP_IDENTIFY,
    OP_RESUME,
    DiscordChannel,
    _RateLimits,
    after_close,
)


if TYPE_CHECKING:
    import pytest


def _channel() -> DiscordChannel:
    config = DiscordChannelConfig(token="tok", allow_from=["*"])
    return DiscordChannel(
        config, Mock(receive=AsyncMock(), media=Mock(), awaits_answer=Mock(return_value=False))
    )


def _sent(ws: Any) -> list[dict[str, Any]]:
    return [json.loads(call.args[0]) for call in ws.send.await_args_list]


async def test_ready_makes_the_session_resumable():
    channel = _channel()
    ws = Mock(send=AsyncMock())
    assert channel.connect_payload()["op"] == OP_IDENTIFY
    ready = {"user": {"id": 5}, "session_id": "s1", "resume_gateway_url": "wss://resume"}
    await channel.handle_frame(ws, {"op": 0, "t": "READY", "s": 1, "d": ready})
    await channel.handle_frame(ws, {"op": 0, "t": "TYPING_START", "s": 7, "d": {}})
    assert channel.user_id == "5"
    payload = channel.connect_payload()
    assert payload == {"op": OP_RESUME, "d": {"token": "tok", "session_id": "s1", "seq": 7}}
    assert channel.session.resume_url == "wss://resume"


async def test_reconnect_requests_keep_the_session(monkeypatch: pytest.MonkeyPatch):
    channel = _channel()
    channel.session.session_id, channel.session.sequence = "s1", 3
    ws = Mock(send=AsyncMock())
    assert await channel.handle_frame(ws, {"op": 7, "d": None}) == "reconnect"
    assert channel.session.resumable
    monkeypatch.setattr("agentpool_server.chat_server.channels.discord.asyncio.sleep", AsyncMock())
    assert await channel.handle_frame(ws, {"op": 9, "d": True}) == "reconnect"
    assert channel.session.resumable
    assert await channel.handle_frame(ws, {"op": 9, "d": False}) == "reconnect"
    assert not channel.session.resumable
    assert channel.connect_payload()["op"] == OP_IDENTIFY


async def test_heartbeat_requests_and_acks():
    channel = _channel()
    channel.session.sequence = 4
    ws = Mock(send=AsyncMock())
    channel._acked = False
    await channel.handle_frame(ws, {"op": 11})
    assert channel._acked
    await channel.handle_frame(ws, {"op": 1})
    assert _sent(ws) == [{"op": 1, "d": 4}]


def test_close_codes():
    assert after_close(None) == "resume"
    assert after_close(1006) == "resume"
    assert after_close(4000) == "resume"
    assert after_close(4009) == "identify"
    assert after_close(4004) == "fatal"
    assert after_close(4014) == "fatal"


def test_rate_limits_from_headers_and_429():
    limits = _RateLimits()
    request = httpx2.Request("POST", "https://discord.com/api/v10/channels/1/messages")
    exhausted = httpx2.Response(
        200,
        headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset-after": "2.5"},
        request=request,
    )
    assert limits.update("POST /channels/1/messages", exhausted) is None
    assert "POST /channels/1/messages" in limits._blocked_until
    limited = httpx2.Response(429, json={"retry_after": 0.25, "global": True}, request=request)
    assert limits.update("POST /channels/2/messages", limited) == 0.25
    assert limits._global_until > 0


async def test_long_replies_are_split_and_mention_nobody():
    channel = _channel()
    channel.request = AsyncMock()  # type: ignore[method-assign]
    await channel.send_text("c1", "word " * 1000, reply_to=None)
    payloads = [call.kwargs["json"] for call in channel.request.await_args_list]
    assert len(payloads) > 1
    assert all(len(p["content"]) <= 2000 for p in payloads)
    assert all(p["allowed_mentions"] == {"parse": []} for p in payloads)
