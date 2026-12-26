"""Email threading and loop protection; the size-limited media store."""

from email import message_from_bytes
from email.message import EmailMessage
import imaplib
import time
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest

from agentpool_config.chat_channels import EmailChannelConfig
from agentpool_server.chat_server.channel import ReplyRef
from agentpool_server.chat_server.channels import email as email_module
from agentpool_server.chat_server.channels.email import (
    EmailChannel,
    is_automatic,
    strip_quoted,
    text_body,
)
from agentpool_server.chat_server.media import MediaStore, TooLargeError


if TYPE_CHECKING:
    from collections.abc import Mapping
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


def _html_text(text: str) -> str:
    mail = EmailMessage()
    mail.set_content(text, subtype="html")
    return text_body(mail)


def test_html_without_closing_tags():
    assert _html_text("<b>1 < 2</b> and 3 < 4") == "1  and 3 < 4"
    assert _html_text("Hello<style>p { color: red }") == "Hello"  # Browsers show nothing of it


@pytest.mark.parametrize("unit", ["<", "<script ", "<style></script>"])
def test_unclosed_html_is_read_in_linear_time(unit: str):
    text = "Hello " + unit * (100_000 // len(unit))
    start = time.perf_counter()
    assert _html_text(text).startswith("Hello")
    assert time.perf_counter() - start < 1  # It took more than 3 s


@pytest.mark.parametrize("unit", ["schrieb ", "schrieb: x "])
def test_a_long_line_is_no_slow_quote_header(unit: str):
    text = "Am " + unit * (200_000 // len(unit)) + "x"
    start = time.perf_counter()
    assert strip_quoted(text) == text
    assert time.perf_counter() - start < 1  # It took more than 2 s


QUOTE = "> The agent wants to run `bash`.\n> Reply **yes** to allow it\n"
GMAIL = "On Sat, Dec 26, 2026 at 10:00 AM Agent Pool Bot <agentpool-bot@example.com>\nwrote:\n\n"
OUTLOOK = "From: Bot <bot@example.com>\nSent: Saturday\nTo: me\nSubject: Re: x\n\nThe agent wants"


@pytest.mark.parametrize(
    "body",
    [
        "yes\n\n-- \nJohn Doe\nACME\n",
        f"yes\n\n{GMAIL}{QUOTE}",
        f"yes\n\nAm Sa., 26. Dez. 2026 um 10:00 Uhr schrieb Agent Pool Bot <\nbot@x.com>:\n{QUOTE}",
        f"yes\n\n{OUTLOOK}",
        f"On 12/26/26 10:00, bot@example.com wrote:\n{QUOTE}\nyes\n\n-- \nJohn",
    ],
)
def test_an_answer_is_read_without_signature_and_quote(body: str):
    """Quotes of Gmail, Outlook and Thunderbird, above and below the answer."""
    assert strip_quoted(body) == "yes"


@pytest.mark.parametrize(
    "body",
    [
        f"{GMAIL}{QUOTE}",
        f"{GMAIL}{QUOTE}yes to allow it, a wrapped line of the quote",
        f"{GMAIL}> Reply\nyes\n> to allow it\n\nWhy?",
        OUTLOOK,
        "On Monday I was in Rome\nand Bob wrote:\nhello",
        "From: Berlin\nTo: Hamburg\nWhich train?",
    ],
)
def test_a_mail_without_a_clear_answer_stays_whole(body: str):
    assert strip_quoted(body) == body.strip()


async def test_admitted_senders_only():
    channel = _channel()
    raw = b"From: mallory@example.org\r\nSubject: hi\r\n\r\nbody"
    mail = channel._parse("3", [(b"3 (RFC822)", raw)])
    assert mail is not None
    await channel.on_mail(mail)
    channel.host.receive.assert_not_awaited()  # type: ignore[attr-defined]


@pytest.mark.parametrize("charset", [b"x-unknown", b"unknown-8bit", b"hex", b"idna", b'"a\0b"'])
def test_an_unknown_charset_is_read_with_replacement_characters(charset: bytes):
    raw = b"Content-Type: text/plain; charset=" + charset + b"\r\n\r\nh\xe4llo"
    assert text_body(message_from_bytes(raw)) == "h\N{REPLACEMENT CHARACTER}llo"


def test_parts_in_an_unknown_charset_dont_hide_the_text():
    raw = (
        b"Content-Type: multipart/mixed; boundary=b\r\n\r\n"
        b"--b\r\nContent-Type: image/png; charset=x-unknown\r\n\r\npng\r\n"
        b"--b\r\nContent-Type: text/plain\r\n\r\nhello\r\n--b--\r\n"
    )
    assert text_body(message_from_bytes(raw)) == "hello"


class _Mailbox:
    """An IMAP client whose mail stays unread; an exception is raised by its FETCH."""

    def __init__(self, mails: Mapping[bytes, bytes | Exception]) -> None:
        self.mails = mails
        self.fetched: list[bytes] = []
        self.store_error: Exception | None = None

    def login(self, user: str, password: str) -> None: ...

    def logout(self) -> None: ...

    def select(self, mailbox: str) -> tuple[str, list[bytes]]:
        return "OK", [b""]

    def uid(self, command: str, *args: object) -> tuple[str, list[object]]:
        match command, args:
            case "SEARCH", _:
                return "OK", [b" ".join(self.mails)]
            case "FETCH", (bytes() as uid, *_):
                self.fetched.append(uid)
                mail = self.mails[uid]
                if isinstance(mail, Exception):
                    raise mail
                return "OK", [(uid, mail)]
            case "STORE", _ if self.store_error is not None:
                raise self.store_error
            case _:
                return "OK", [None]


def _mailbox(monkeypatch: pytest.MonkeyPatch, mails: Mapping[bytes, bytes | Exception]) -> _Mailbox:
    mailbox = _Mailbox(mails)
    monkeypatch.setattr(imaplib, "IMAP4_SSL", lambda *_, **__: mailbox)
    return mailbox


def test_a_mail_that_cant_be_read_doesnt_stop_the_others(monkeypatch: pytest.MonkeyPatch):
    def is_automatic(mail: EmailMessage) -> bool:
        if mail["Subject"] == "broken":
            raise IndexError
        return False

    monkeypatch.setattr(email_module, "is_automatic", is_automatic)
    good = b"From: alice@example.org\r\nSubject: hi\r\n\r\nbody"
    broken = b"From: alice@example.org\r\nSubject: broken\r\n\r\nbody"
    refused = imaplib.IMAP4.error("BAD")
    mailbox = _mailbox(monkeypatch, {b"1": good, b"2": broken, b"3": refused, b"4": good})
    channel = _channel()
    assert [mail.uid for mail in channel.fetch_new()] == ["1", "4"]
    assert channel.fetch_new() == []
    assert mailbox.fetched == [b"1", b"2", b"3", b"4"]  # Each only once


def test_a_mail_is_fetched_again_after_a_lost_connection(monkeypatch: pytest.MonkeyPatch):
    mailbox = _mailbox(monkeypatch, {b"1": imaplib.IMAP4.abort("connection lost")})
    channel = _channel()
    for _ in range(2):
        with pytest.raises(imaplib.IMAP4.abort):
            channel.fetch_new()
    assert mailbox.fetched == [b"1", b"1"]


def test_mails_read_before_a_lost_connection_are_kept(monkeypatch: pytest.MonkeyPatch):
    """They are marked as read: the next poll wouldn't find them."""
    good = b"From: alice@example.org\r\nSubject: hi\r\n\r\nbody"
    lost = imaplib.IMAP4.abort("connection lost")
    mailbox = _mailbox(monkeypatch, {b"1": good, b"2": lost, b"3": good})
    channel = _channel()
    assert [mail.uid for mail in channel.fetch_new()] == ["1"]
    mailbox.mails = {b"2": good, b"3": good}
    assert [mail.uid for mail in channel.fetch_new()] == ["2", "3"]


def test_a_mail_is_kept_if_marking_it_as_read_fails(monkeypatch: pytest.MonkeyPatch):
    good = b"From: alice@example.org\r\nSubject: hi\r\n\r\nbody"
    mailbox = _mailbox(monkeypatch, {b"1": good, b"2": good})
    mailbox.store_error = imaplib.IMAP4.abort("connection lost")
    channel = _channel()
    assert [mail.uid for mail in channel.fetch_new()] == ["1"]
    mailbox.store_error = None
    assert [mail.uid for mail in channel.fetch_new()] == ["2"]  # The first one only once


def test_fetched_mails_are_not_lost_when_connection_drops_mid_poll(
    monkeypatch: pytest.MonkeyPatch,
):
    raw = b"From: alice@example.org\r\nSubject: hi\r\n\r\nbody"
    seen: set[bytes] = set()
    polls = 0

    class DroppingBox:
        def __init__(self, *_a: object, **_k: object) -> None:
            nonlocal polls
            polls += 1

        def login(self, _u: str, _p: str) -> None: ...
        def logout(self) -> None: ...
        def select(self, _m: str) -> tuple[str, list[bytes]]:
            return "OK", [b""]

        def uid(self, cmd: str, *args: object) -> tuple[str, list[object]]:
            match cmd, args:
                case "SEARCH", _:
                    unseen = [u for u in (b"1", b"2") if u not in seen]
                    return "OK", [b" ".join(unseen)]
                case "FETCH", (bytes() as uid, str() as spec):
                    if uid == b"2" and polls == 1:
                        raise imaplib.IMAP4.abort("connection lost")
                    if "PEEK" not in spec.upper():
                        seen.add(uid)
                    return "OK", [(uid, raw)]
                case "STORE", (bytes() as uid, *_):
                    seen.add(uid)
                    return "OK", [None]
                case _:
                    return "OK", [None]

    monkeypatch.setattr(imaplib, "IMAP4_SSL", DroppingBox)
    channel = _channel()
    assert [m.uid for m in channel.fetch_new()] == ["1"]
    assert [m.uid for m in channel.fetch_new()] == ["2"]
    assert channel.fetch_new() == []


def test_fetch_uses_body_peek_and_delivers_when_store_drops_connection(
    monkeypatch: pytest.MonkeyPatch,
):
    raw = b"From: alice@example.org\r\nSubject: hi\r\n\r\nbody"
    fetch_specs: list[str] = []
    seen: set[bytes] = set()

    class StoreAbortBox:
        def __init__(self, *_a: object, **_k: object) -> None: ...
        def login(self, _u: str, _p: str) -> None: ...
        def logout(self) -> None: ...
        def select(self, _m: str) -> tuple[str, list[bytes]]:
            return "OK", [b""]

        def uid(self, cmd: str, *args: object) -> tuple[str, list[object]]:
            match cmd, args:
                case "SEARCH", _:
                    unseen = [u for u in (b"1",) if u not in seen]
                    return "OK", [b" ".join(unseen)]
                case "FETCH", (bytes() as uid, str() as spec):
                    fetch_specs.append(spec)
                    return "OK", [(uid, raw)]
                case "STORE", _:
                    raise imaplib.IMAP4.abort("connection lost during store")
                case _:
                    return "OK", [None]

    monkeypatch.setattr(imaplib, "IMAP4_SSL", StoreAbortBox)
    channel = _channel()
    assert [m.uid for m in channel.fetch_new()] == ["1"]
    assert fetch_specs == ["(BODY.PEEK[])"]
    assert channel.fetch_new() == []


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
