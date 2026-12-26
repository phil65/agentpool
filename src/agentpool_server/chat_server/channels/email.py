"""Email: new mail polled over IMAP, answers sent over SMTP (standard library)."""

import asyncio
from contextlib import suppress
from dataclasses import dataclass
from email import policy
from email.message import EmailMessage, Message
from email.parser import BytesParser
from email.utils import make_msgid, parseaddr
import html
import imaplib
import mimetypes
import re
import smtplib
import ssl
from typing import TYPE_CHECKING

from agentpool_server.chat_server.channel import ChatChannel, IncomingMessage, ReplyRef


if TYPE_CHECKING:
    from agentpool_config.chat_channels import EmailChannelConfig
    from agentpool_server.chat_server.channel import ChannelHost


MAX_REMEMBERED_UIDS = 10_000
IMAP_TIMEOUT = 30
# These patterns see mail of any size from anyone: none may take quadratic time
_QUOTE_HEADER = re.compile(
    r"^(On\b.*\bwrote:|Am\b(?=.*:$).*\bschrieb.*|-{2,}\s*Original Message\s*-{2,}|_{20,})\s*$",
    re.IGNORECASE,
)
MAX_HEADER_LINE = 500
"""Longer lines are no header of a quoted mail."""
_WRAPPED_START = re.compile(r"^(On|Am)\s", re.IGNORECASE)
_DATED = re.compile(r"\b(19|20)\d\d\b|@")
_FROM = re.compile(r"^\*?(From|Von):", re.IGNORECASE)
_SENT = re.compile(r"^\*?(Sent|Date|Gesendet|Datum):", re.IGNORECASE)
_SUBJECT = re.compile(r"^\*?(Subject|Betreff):", re.IGNORECASE)
_SCRIPT = re.compile(r"<(script|style)\b.*?(?:</\1>|\Z)", re.IGNORECASE | re.DOTALL)
_LINE_END = re.compile(r"<\s*br\s*/?>|<\s*/\s*p\s*>", re.IGNORECASE)
_TAG = re.compile(r"<[^>]+>")
_UID = re.compile(rb"UID\s+(\d+)")
_AUTOMATIC_PRECEDENCE = frozenset({"bulk", "junk", "list", "auto_reply"})


@dataclass(frozen=True, slots=True)
class ReceivedMail:
    """A new mail, as the channel hands it on."""

    uid: str
    sender: str
    subject: str
    message_id: str
    body: str


def is_automatic(mail: Message) -> bool:
    """Whether a mail was sent by a program (auto replies, lists, bounces): never answered."""
    auto = str(mail.get("Auto-Submitted", "no")).strip().lower()
    precedence = str(mail.get("Precedence", "")).strip().lower()
    return (
        auto != "no"
        or precedence in _AUTOMATIC_PRECEDENCE
        or mail.get("List-Id") is not None
        or mail.get("X-Autoreply") is not None
    )


def strip_quoted(body: str) -> str:
    """The new part of a reply, without the quoted mail and the signature (below ``-- ``).

    Drops ``> ...`` lines and everything from the header of a quoted mail on (``On ...
    wrote:``, ``-----Original Message-----``, ``From: ... Sent: ...``). If nothing stands
    above that header, the part below the quote is the new one. The whole body if nothing
    else is left.
    """
    lines = body.splitlines()
    if (end := next((i for i, line in enumerate(lines) if line == "-- "), 0)) > 0:
        lines = lines[:end]
    header = next((i for i in range(len(lines)) if _starts_quote(lines, i)), len(lines))
    above = "\n".join(line for line in lines[:header] if not _is_quoted(line)).strip()
    return above or _below_quote(lines[header:]) or body.strip()


def _is_quoted(line: str) -> bool:
    return line.lstrip().startswith(">")


def _starts_quote(lines: list[str], index: int) -> bool:
    """Whether the header of a quoted mail starts at a line."""
    line = lines[index].strip()
    if _QUOTE_HEADER.match(line):
        return True
    following = [text.strip()[:MAX_HEADER_LINE] for text in lines[index + 1 : index + 6]]
    if not following or len(line) > MAX_HEADER_LINE:
        return False
    if _WRAPPED_START.match(line):  # "On <date>, <name> <address>" / "wrote:"
        joined = f"{line} {following[0]}"
        return _DATED.search(joined) is not None and _QUOTE_HEADER.match(joined) is not None
    return _FROM.match(line) is not None and all(
        any(field.match(text) for text in following) for field in (_SENT, _SUBJECT)
    )


def _below_quote(lines: list[str]) -> str:
    """The answer below a quote whose lines start with ``>`` ("" if that isn't clear).

    Never a part of the quote itself, whose text can say how to approve a tool call: a
    blank line has to separate the answer from it, and other text within the quote (lines
    a mail program wrapped, or answers to each point) makes it unclear.
    """
    quoted = [i for i, line in enumerate(lines) if _is_quoted(line)]
    if not quoted:
        return ""
    first, last = quoted[0], quoted[-1]
    if any(line.strip() and not _is_quoted(line) for line in lines[first:last]):
        return ""
    below = lines[last + 1 :]
    return "" if below and below[0].strip() else "\n".join(below).strip()


def _decode(payload: bytes, charset: str | None) -> str:
    """The text of a mail part; what can't be decoded becomes replacement characters."""
    try:
        return payload.decode(charset or "utf-8", errors="replace")
    except LookupError, ValueError:  # Not a charset Python can decode text with
        return payload.decode("utf-8", errors="replace")


def text_body(mail: Message) -> str:
    """The readable text of a mail (plain text parts, else HTML without its tags)."""
    plain: list[str] = []
    rich: list[str] = []
    for part in mail.walk():
        if part.is_multipart() or part.get_content_disposition() == "attachment":
            continue
        payload = part.get_payload(decode=True)
        if not isinstance(payload, bytes):
            continue
        text = _decode(payload, part.get_content_charset())
        match part.get_content_type():
            case "text/plain":
                plain.append(text)
            case "text/html":
                rich.append(text)
            case _:
                pass
    if plain:
        return "\n\n".join(plain).strip()
    raw = _LINE_END.sub("\n", _SCRIPT.sub("", "\n\n".join(rich)))
    end = raw.rfind(">") + 1  # No tag ends after it: each "<" there would search to the end
    return html.unescape(_TAG.sub("", raw[:end]) + raw[end:]).strip()


class EmailChannel(ChatChannel):
    """A mailbox: unread mail is polled over IMAP (and marked read), answers go over SMTP.

    Each sender address is a chat. Answers keep the thread (``In-Reply-To``, ``Re:``).
    Mail sent by programs and mail from the channel's own address is ignored.
    """

    def __init__(self, config: EmailChannelConfig, host: ChannelHost) -> None:
        super().__init__(config, host)
        self.config: EmailChannelConfig = config
        self._seen_uids: set[str] = set()
        self._imap: imaplib.IMAP4 | None = None
        """The connection of the fetch running in a thread (to abort it on stop)."""

    @property
    def own_address(self) -> str:
        return (self.config.from_address or self.config.smtp_username).strip().lower()

    async def run(self) -> None:
        while True:
            try:
                mails = await asyncio.to_thread(self.fetch_new)
            except asyncio.CancelledError:
                self._abort_imap()  # Stop now: the thread would wait for the IMAP server
                raise
            except OSError, imaplib.IMAP4.error:
                self.log.warning("Checking the mailbox failed", exc_info=True)
                mails = []
            for mail in mails:
                try:
                    await self.on_mail(mail)
                except Exception:
                    self.log.exception("Mail failed", uid=mail.uid)
            await asyncio.sleep(self.config.poll_interval)

    async def on_mail(self, mail: ReceivedMail) -> None:
        """Hand a new mail on (if its sender is admitted)."""
        if not self.admits([mail.sender], chat_id=mail.sender, is_group=False, mentioned=False):
            return
        incoming = IncomingMessage(
            chat_id=mail.sender,
            sender_id=mail.sender,
            text=mail.body,  # Commands and answers ("yes") are read from it
            reply_to=ReplyRef(mail.message_id, subject=mail.subject),
            context=f"Email from {mail.sender}, subject: {mail.subject}",
        )
        await self.host.receive(self, incoming)

    def fetch_new(self) -> list[ReceivedMail]:
        """Unread mail of the mailbox (blocking: run in a thread); marked read.

        If the connection is lost on the way, the mails read so far.

        Raises:
            OSError: The connection failed before a mail was read
            IMAP4.error: The server refused the login, say
        """
        config = self.config
        client_type = imaplib.IMAP4_SSL if config.imap_use_ssl else imaplib.IMAP4
        client = client_type(config.imap_host, config.imap_port, timeout=IMAP_TIMEOUT)
        self._imap = client
        mails: list[ReceivedMail] = []
        try:
            client.login(config.imap_username, config.imap_password.get_secret_value())
            status, _ = client.select(config.imap_mailbox)
            if status != "OK":
                return mails
            status, data = client.uid("SEARCH", "UNSEEN")
            if status != "OK" or not data or not data[0]:
                return mails
            for raw_uid in data[0].split():
                uid = raw_uid.decode()
                if uid in self._seen_uids:
                    continue
                try:
                    # PEEK: a mail whose transfer breaks off stays unread
                    status, fetched = client.uid("FETCH", raw_uid, "(BODY.PEEK[])")
                    mail = self._parse(uid, fetched) if status == "OK" else None
                except OSError, imaplib.IMAP4.abort:
                    raise
                except Exception:  # Only this mail: the others are still handled
                    self.log.exception("Reading a mail failed", uid=uid)
                    mail = None
                self._remember(uid)
                if mail is not None:
                    mails.append(mail)
                try:
                    client.uid("STORE", raw_uid, "+FLAGS", "(\\Seen)")
                except OSError, imaplib.IMAP4.abort:
                    raise
                except imaplib.IMAP4.error:
                    self.log.warning("Marking a mail as read failed", uid=uid, exc_info=True)
        except OSError, imaplib.IMAP4.abort:  # The connection: the next poll tries again
            if not mails:
                raise
            self.log.warning("Lost the connection to the mailbox", exc_info=True)
        finally:
            self._imap = None
            with suppress(Exception):
                client.logout()
        return mails

    def _abort_imap(self) -> None:
        """Close the connection of a running fetch, so its thread ends right away."""
        if (client := self._imap) is not None:
            with suppress(Exception):
                client.shutdown()

    def _remember(self, uid: str) -> None:
        if len(self._seen_uids) >= MAX_REMEMBERED_UIDS:
            self._seen_uids.clear()
        self._seen_uids.add(uid)

    def _parse(self, uid: str, fetched: list[object]) -> ReceivedMail | None:
        raw = next(
            (bytes(i[1]) for i in fetched if isinstance(i, tuple) and isinstance(i[1], bytes)),
            None,
        )
        if raw is None:
            return None
        mail = BytesParser(policy=policy.default).parsebytes(raw)
        sender = parseaddr(str(mail.get("From", "")))[1].strip().lower()
        if not sender or sender == self.own_address or is_automatic(mail):
            return None
        body = strip_quoted(text_body(mail))[: self.config.max_body_chars] or "(empty mail)"
        return ReceivedMail(
            uid=uid,
            sender=sender,
            subject=str(mail.get("Subject", "")).strip(),
            message_id=str(mail.get("Message-ID", "")).strip(),
            body=body,
        )

    # --- Sending ----------------------------------------------------------------------

    def compose(self, to: str, text: str, reply_to: ReplyRef | None) -> EmailMessage:
        """The mail answering ``reply_to`` (or a new one) with ``text``."""
        mail = EmailMessage()
        mail["From"] = self.config.from_address or self.config.smtp_username
        mail["To"] = to
        subject = reply_to.subject if reply_to is not None and reply_to.subject else None
        if subject is None:
            mail["Subject"] = self.config.default_subject
        else:
            mail["Subject"] = subject if subject.lower().startswith("re:") else f"Re: {subject}"
        if reply_to is not None and reply_to.message_id:
            mail["In-Reply-To"] = reply_to.message_id
            mail["References"] = reply_to.message_id
        mail["Message-ID"] = make_msgid()
        mail["Auto-Submitted"] = "auto-replied" if reply_to is not None else "auto-generated"
        mail.set_content(text)
        return mail

    def _smtp_send(self, mail: EmailMessage) -> None:
        config = self.config
        password = config.smtp_password.get_secret_value()
        if config.smtp_security == "ssl":
            context = ssl.create_default_context()
            with smtplib.SMTP_SSL(
                config.smtp_host, config.smtp_port, timeout=60, context=context
            ) as smtp:
                smtp.login(config.smtp_username, password)
                smtp.send_message(mail)
            return
        with smtplib.SMTP(config.smtp_host, config.smtp_port, timeout=60) as smtp:
            if config.smtp_security == "starttls":
                smtp.starttls(context=ssl.create_default_context())
            smtp.login(config.smtp_username, password)
            smtp.send_message(mail)

    async def send_text(self, chat_id: str, text: str, *, reply_to: ReplyRef | None = None) -> None:
        await asyncio.to_thread(self._smtp_send, self.compose(chat_id, text, reply_to))

    async def send_file(
        self, chat_id: str, filename: str, data: bytes, caption: str | None = None
    ) -> None:
        mail = self.compose(chat_id, caption or f"Attached: {filename}", None)
        mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        maintype, _, subtype = mime.partition("/")
        mail.add_attachment(data, maintype=maintype, subtype=subtype, filename=filename)
        await asyncio.to_thread(self._smtp_send, mail)
