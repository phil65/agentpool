"""Regressions: file sending limits, email answers, group questions, shutdown, Discord."""

import asyncio
import json
import threading
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock

import pytest

from agentpool import Agent, AgentContext, AgentPool
from agentpool.llm import function_to_model
from agentpool.messaging.chat_routes import ChatAddress, ChatFileError, ChatScope
from agentpool_config.chat_channels import (
    ChatServerConfig,
    DiscordChannelConfig,
    EmailChannelConfig,
)
from agentpool_server.chat_server import ChatServer
from agentpool_server.chat_server.channels import discord as discord_module
from agentpool_server.chat_server.channels.discord import RESUME_CLOSE_CODE, DiscordChannel
from agentpool_server.chat_server.channels.email import EmailChannel, ReceivedMail, strip_quoted
from tests.servers.chat_server.fakes import FakeChannel, wait_for
from tests.servers.chat_server.test_server import _deleting_agent, _serve


if TYPE_CHECKING:
    from pathlib import Path


# --- send_message files (#1) ------------------------------------------------------------


class _Recorder:
    def __init__(self) -> None:
        self.texts: list[str] = []
        self.files: list[tuple[str, bytes]] = []

    async def send_text(self, chat_id: str, text: str) -> None:
        self.texts.append(text)

    async def send_file(
        self, chat_id: str, filename: str, data: bytes, caption: str | None = None
    ) -> None:
        self.files.append((filename, data))


def _scope(tmp_path: Path, media: Path | None = None) -> tuple[ChatScope, _Recorder, AgentContext]:
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    recorder = _Recorder()
    roots = [str(media)] if media is not None else []
    scope = ChatScope(ChatAddress("c", "1"), recorder, max_file_bytes=100, host_roots=roots)
    agent = Agent("a", model="test", env=str(work))
    return scope, recorder, AgentContext(node=agent)


async def test_files_in_the_working_directory_are_sent(tmp_path: Path):
    scope, recorder, ctx = _scope(tmp_path)
    (tmp_path / "work" / "chart.png").write_bytes(b"png")
    result = await scope.send_message(ctx, "here", file_paths=["chart.png"])
    assert recorder.files == [("chart.png", b"png")]
    assert "chart.png" in result


@pytest.mark.parametrize(
    "path",
    [
        "/etc/passwd",
        "../secret.txt",
        "http://169.254.169.254/latest/meta-data/",
        "file:///etc/passwd",
        "~/.ssh/id_rsa",
        "link.txt",  # A symlink out of the working directory
        "big.bin",  # Larger than the limit
        "missing.txt",
    ],
)
async def test_other_files_are_refused_and_nothing_is_sent(tmp_path: Path, path: str):
    scope, recorder, ctx = _scope(tmp_path)
    (tmp_path / "secret.txt").write_text("secret")
    (tmp_path / "work" / "link.txt").symlink_to(tmp_path / "secret.txt")
    (tmp_path / "work" / "big.bin").write_bytes(b"0" * 101)
    result = await scope.send_message(ctx, "text", file_paths=[path])
    assert result.startswith("Error:")
    assert recorder.files == []
    assert recorder.texts == []  # Not even the text: the call failed as a whole
    with pytest.raises(ChatFileError):
        await scope.read_file(ctx, path)


async def test_files_people_sent_can_be_sent_back(tmp_path: Path):
    media = tmp_path / "media"
    media.mkdir()
    (media / "photo.jpg").write_bytes(b"jpg")
    scope, recorder, ctx = _scope(tmp_path, media)
    await scope.send_message(ctx, "", file_paths=[str(media / "photo.jpg")])
    assert recorder.files == [("photo.jpg", b"jpg")]


# --- Email (#3) -------------------------------------------------------------------------


def _email(host: Any) -> EmailChannel:
    config = EmailChannelConfig(
        imap_host="imap",
        imap_username="bot@example.org",
        imap_password="x",
        smtp_host="smtp",
        smtp_username="bot@example.org",
        smtp_password="x",
        allow_from=["alice@example.org"],
    )
    return EmailChannel(config, host)


def test_quoted_mail_is_stripped():
    reply = "yes\n\nOn Mon, 1 Jan 2026, Bot <bot@x> wrote:\n> Allow `bash`?\n> Reply yes"
    assert strip_quoted(reply) == "yes"
    assert strip_quoted("ok\n-----Original Message-----\nFrom: x") == "ok"
    assert strip_quoted("> only a quote") == "> only a quote"


async def test_an_email_answer_reads_like_any_other():
    host = Mock(receive=AsyncMock(), awaits_answer=Mock(return_value=False))
    channel = _email(host)
    mail = ReceivedMail(
        uid="1", sender="alice@example.org", subject="Re: x", message_id="<m>", body="yes"
    )
    await channel.on_mail(mail)
    incoming = host.receive.await_args.args[1]
    assert incoming.text == "yes"  # What commands and approvals read
    assert incoming.context == "Email from alice@example.org, subject: Re: x"
    prompt = ChatServer.prompt_of(incoming)
    assert prompt.startswith("Email from alice@example.org")
    assert prompt.endswith("yes")


async def test_stopping_the_email_channel_aborts_a_running_fetch():
    host = Mock(receive=AsyncMock(), awaits_answer=Mock(return_value=False))
    channel = _email(host)
    aborted = threading.Event()
    client = Mock(shutdown=Mock(side_effect=aborted.set))

    def fetch() -> list[ReceivedMail]:
        channel._imap = client
        aborted.wait(10)  # The IMAP server not answering
        return []

    channel.fetch_new = fetch  # type: ignore[method-assign]
    task = asyncio.create_task(channel.run())
    await wait_for(lambda: channel._imap is not None)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await asyncio.to_thread(aborted.wait, 1)  # The thread was released


# --- Group questions (#4) -----------------------------------------------------------------


async def test_a_group_question_is_answered_only_by_its_sender(tmp_path: Path):
    calls: list[str] = []
    async with AgentPool() as pool:
        await pool.add_agent(_deleting_agent(calls))
        make = lambda s: [FakeChannel(s, allow_from=["alice", "bob"])]  # noqa: E731
        async with _serve(pool, tmp_path, make) as server:
            [channel] = server.channels
            assert isinstance(channel, FakeChannel)
            group: dict[str, Any] = {"is_group": True}
            await channel.say("g", "clean up", sender_id="alice", mentioned=True, **group)
            await wait_for(lambda: len(channel.texts("g")) == 1)
            assert "`delete_files`" in channel.texts("g")[0]
            # bob can't answer it, and without a mention his message isn't admitted
            assert not channel.admits(["bob"], chat_id="g", is_group=True, mentioned=False)
            await channel.say("g", "always", sender_id="bob", mentioned=True, **group)
            assert calls == []
            # alice answers without mentioning the bot
            assert channel.admits(["alice"], chat_id="g", is_group=True, mentioned=False)
            await channel.say("g", "yes", sender_id="alice", **group)
            await wait_for(lambda: calls == ["a"])
            # bob's message was no answer: it ran as a turn of its own, after alice's
            await wait_for(lambda: len(channel.texts("g")) == 3)
            assert channel.texts("g")[1:] == ["done", "done"]
            session = pool.sessions.get("chat/fake/g")
            assert session is not None
            prompts = [str(m.content) for m in session.history.chat_messages if m.role == "user"]
            assert ["alice" in prompts[0], "bob" in prompts[1]] == [True, True]
            assert "always" in prompts[1]


async def test_a_question_is_posted_in_the_thread_and_counts_answers_only_after(
    tmp_path: Path,
):
    calls: list[str] = []
    async with AgentPool() as pool:
        await pool.add_agent(_deleting_agent(calls))
        async with _serve(pool, tmp_path, lambda s: [FakeChannel(s)]) as server:
            [channel] = server.channels
            assert isinstance(channel, FakeChannel)

            async def early_answer(chat_id: str, text: str) -> None:
                if "`delete_files`" in text and channel.on_send is not None:
                    channel.on_send = None
                    await channel.say("1", "yes")  # While the question is being sent

            channel.on_send = early_answer
            thread = discord_module.ReplyRef("m1", thread="t1")
            await channel.say("1", "clean up", reply_to=thread)
            await wait_for(lambda: len(channel.texts("1")) == 1)
            await asyncio.sleep(0.05)
            assert calls == []  # The early "yes" was no answer
            assert channel.replies_to[0] == thread  # The question went into the thread
            await channel.say("1", "yes")
            await wait_for(lambda: calls == ["a"])


# --- Shutdown (#9) ----------------------------------------------------------------------


async def test_turns_are_cancelled_before_the_channels_stop(tmp_path: Path):
    events: list[str] = []
    started = asyncio.Event()

    async def slow(prompt: str) -> str:
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            events.append("turn cancelled")
            raise
        return "late"

    class Recording(FakeChannel):
        async def run(self) -> None:
            try:
                await super().run()
            finally:
                events.append("channel stopped")

    async with AgentPool() as pool:
        await pool.add_agent(Agent("bot", model=function_to_model(slow)))
        async with _serve(pool, tmp_path, lambda s: [Recording(s)]) as server:
            [channel] = server.channels
            assert isinstance(channel, FakeChannel)
            await channel.say("1", "go")
            await asyncio.wait_for(started.wait(), 5)
    assert events[0] == "turn cancelled"
    assert "channel stopped" in events


# --- Discord (#2, #5) ----------------------------------------------------------------------


def _discord() -> DiscordChannel:
    host = Mock(receive=AsyncMock(), media=Mock(), awaits_answer=Mock(return_value=False))
    return DiscordChannel(DiscordChannelConfig(token="tok", allow_from=["*"]), host)


async def test_attachments_are_downloaded_without_the_bot_token():
    channel = _discord()
    channel._http, channel._downloads = Mock(name="api"), Mock(name="cdn")
    channel.host.media.download = AsyncMock(return_value=Mock())
    attachment = {"url": "https://cdn.discordapp.com/a/b.png", "filename": "b.png"}
    message = {"id": "m", "channel_id": "dm", "author": {"id": "1"}, "content": "x"}
    await channel.on_message({**message, "attachments": [attachment]})
    client = channel.host.media.download.await_args.args[0]
    assert client is channel._downloads


class _FakeSocket:
    def __init__(self, frames: list[dict[str, Any]]) -> None:
        self._frames = [json.dumps(f) for f in frames]
        self.send = AsyncMock()
        self.close = AsyncMock()

    async def recv(self) -> str:
        return self._frames.pop(0)

    def __aiter__(self) -> Any:
        return self._iterate()

    async def _iterate(self) -> Any:
        while self._frames:
            yield self._frames.pop(0)


HELLO = {"op": 10, "d": {"heartbeat_interval": 10_000_000}}
READY = {"op": 0, "t": "READY", "s": 1, "d": {"session_id": "s", "resume_gateway_url": "wss://r"}}


async def test_a_reconnect_request_closes_without_ending_the_session():
    channel = _discord()
    ws = _FakeSocket([HELLO, READY, {"op": 7, "d": None}])
    await channel.serve(ws)  # type: ignore[arg-type]
    ws.close.assert_awaited_once_with(code=RESUME_CLOSE_CODE)
    assert channel._established
    assert channel.session.resumable


async def test_an_invalid_session_closes_normally(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(discord_module.asyncio, "sleep", AsyncMock())
    channel = _discord()
    ws = _FakeSocket([HELLO, READY, {"op": 9, "d": False}])
    await channel.serve(ws)  # type: ignore[arg-type]
    ws.close.assert_awaited_once_with(code=1000)
    assert not channel.session.resumable


async def test_a_dead_resume_url_falls_back_to_the_default_gateway(
    monkeypatch: pytest.MonkeyPatch,
):
    import websockets.asyncio.client

    urls: list[str] = []

    def failing_connect(url: str, **kwargs: Any) -> Any:
        urls.append(url)
        raise OSError("unreachable")

    class Stop(Exception):  # noqa: N818
        pass

    sleeps = AsyncMock(side_effect=[None, Stop()])
    monkeypatch.setattr(websockets.asyncio.client, "connect", failing_connect)
    monkeypatch.setattr(discord_module.asyncio, "sleep", sleeps)
    channel = _discord()
    channel.session.session_id, channel.session.sequence = "s", 5
    channel.session.resume_url = "wss://gone.example"
    with pytest.raises(Stop):
        await channel.run()
    assert urls[0].startswith("wss://gone.example")
    assert urls[1].startswith(discord_module.GATEWAY_URL)
    assert channel.session.resumable  # Still resumed, through the default gateway


def test_server_config_rejects_slashes_in_channel_names():
    with pytest.raises(ValueError, match="pattern"):
        ChatServerConfig.model_validate({
            "channels": [{"type": "telegram", "token": "x", "name": "a/b"}]
        })
