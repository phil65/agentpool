"""Email threading and loop protection; the size-limited media store."""

from email.message import EmailMessage
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest

from agentpool_config.chat_channels import EmailChannelConfig
from agentpool_server.chat_server.channel import ReplyRef
from agentpool_server.chat_server.channels.email import EmailChannel, is_automatic, text_body
from agentpool_server.chat_server.media import MediaStore, TooLargeError


if TYPE_CHECKING:
    from pathlib import Path


def _channel() -> EmailChannel:
    config = EmailChannelConfig(
        imap_host="imap",
        imap_username="bot@example.org",
        imap_password="x",
        smtp_host="smtp",
        smtp_username="bot@example.org",
        smtp_password="x",
        allow_from=["alice@example.org"],
    )
    return EmailChannel(
        config, Mock(receive=AsyncMock(), media=Mock(), awaits_answer=Mock(return_value=False))
    )


def test_answers_keep_the_thread():
    mail = _channel().compose("alice@example.org", "hi", ReplyRef("<m1@x>", subject="Plans"))
    assert mail["Subject"] == "Re: Plans"
    assert mail["In-Reply-To"] == "<m1@x>"
    assert mail["Auto-Submitted"] == "auto-replied"
    fresh = _channel().compose("alice@example.org", "hi", None)
    assert fresh["Subject"] == "Message from your agent"
    assert fresh["In-Reply-To"] is None


def test_automatic_mail_is_recognized():
    mail = EmailMessage()
    assert not is_automatic(mail)
    mail["Auto-Submitted"] = "auto-replied"
    assert is_automatic(mail)
    listed = EmailMessage()
    listed["List-Id"] = "<news.example.org>"
    assert is_automatic(listed)


def test_own_and_automatic_mail_is_not_handed_on():
    channel = _channel()
    raw = b"From: bot@example.org\r\nSubject: loop\r\n\r\nbody"
    assert channel._parse("1", [(b"1 (RFC822)", raw)]) is None
    raw = b"From: Alice <Alice@Example.org>\r\nSubject: hi\r\nMessage-ID: <a@b>\r\n\r\nbody"
    mail = channel._parse("2", [(b"2 (RFC822)", raw)])
    assert mail is not None
    assert mail.sender == "alice@example.org"
    assert mail.body == "body"


def test_html_body_is_read_as_text():
    mail = EmailMessage()
    mail.set_content("<p>Hello<br>there</p><script>x()</script>", subtype="html")
    assert text_body(mail) == "Hello\nthere"


async def test_admitted_senders_only():
    channel = _channel()
    raw = b"From: mallory@example.org\r\nSubject: hi\r\n\r\nbody"
    mail = channel._parse("3", [(b"3 (RFC822)", raw)])
    assert mail is not None
    await channel.on_mail(mail)
    channel.host.receive.assert_not_awaited()  # type: ignore[attr-defined]


def test_media_store_limits_and_cleanup():
    store = MediaStore(max_file_bytes=10, max_total_bytes=25)
    store.open()
    directory = store.directory
    first = store.add("a.txt", b"x" * 10)
    store.add("../b.txt", b"y" * 10)
    third = store.add("c.txt", b"z" * 10)
    assert first.path is not None
    assert not first.path.exists()  # Evicted: over the total
    assert third.path is not None
    assert third.path.parent == directory
    assert third.describe().startswith("[attachment 'c.txt' (text/plain, 10 bytes)")
    with pytest.raises(TooLargeError, match="more than 10"):
        store.add("big", b"0" * 11)
    store.close()
    assert not directory.exists()


async def test_downloads_stop_at_the_limit(tmp_path: Path):
    import httpx2

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=b"0" * 100)

    store = MediaStore(max_file_bytes=50, max_total_bytes=1000)
    store.open()
    try:
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
            big = await store.download(client, "https://x/f", "f.bin")
            declared = await store.download(client, "https://x/f", "g.bin", size=60)
        assert big.path is None
        assert big.note is not None
        assert big.note.startswith("too large")
        assert declared.path is None
    finally:
        store.close()
