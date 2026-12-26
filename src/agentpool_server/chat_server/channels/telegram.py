"""Telegram: a bot polling the Bot API (python-telegram-bot)."""

import asyncio
import os
from typing import TYPE_CHECKING, Any

import httpx2

from agentpool_server.chat_server.channel import ChatChannel, IncomingMessage, ReplyRef
from agentpool_server.chat_server.formatting import markdown_to_telegram_html, split_markdown
from agentpool_server.chat_server.media import Attachment, TooLargeError


if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager

    from telegram import Bot, Message
    from upath import UPath

    from agentpool_config.chat_channels import GroupPolicy, TelegramChannelConfig
    from agentpool_server.chat_server.channel import ChannelHost


MESSAGE_LIMIT = 4096
SPLIT_AT = 3500
"""Markdown is split to this length: its HTML (tags, escapes) must stay within the limit."""
GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
POLL_TIMEOUT = 30
MAX_BACKOFF = 60.0
_PHOTO_SUFFIXES = (".jpg", ".jpeg", ".png", ".gif", ".webp")


class TelegramChannel(ChatChannel):
    """A Telegram bot: long polling, no public address needed.

    Chats are Telegram chat IDs (private chats and groups). In groups the bot answers
    when mentioned or replied to (``group_policy``). Voice messages are transcribed with
    Groq's Whisper when a key is configured.
    """

    max_message_length = MESSAGE_LIMIT

    def __init__(self, config: TelegramChannelConfig, host: ChannelHost) -> None:
        super().__init__(config, host)
        self.config: TelegramChannelConfig = config
        self.bot: Bot | None = None
        self.username: str | None = None
        self.bot_id: int | None = None

    @property
    def group_policy(self) -> GroupPolicy:
        return self.config.group_policy

    def _groq_key(self) -> str | None:
        if self.config.groq_api_key is not None:
            return self.config.groq_api_key.get_secret_value() or None
        return os.environ.get("GROQ_API_KEY") or None

    async def run(self) -> None:
        from telegram import Bot, BotCommand
        from telegram.error import Conflict, NetworkError, RetryAfter, TimedOut
        from telegram.request import HTTPXRequest

        proxy = self.config.proxy
        polling = HTTPXRequest(connection_pool_size=1, read_timeout=POLL_TIMEOUT + 10, proxy=proxy)
        requests = HTTPXRequest(connection_pool_size=8, read_timeout=30.0, proxy=proxy)
        token = self.config.token.get_secret_value()
        bot = Bot(token, request=requests, get_updates_request=polling)
        try:
            await self.connecting(bot.initialize, _wait_after)  # Fails on a bad token
        except BaseException:
            await bot.shutdown()
            raise
        async with bot:
            me = bot.bot
            self.bot, self.username, self.bot_id = bot, me.username, me.id
            self.log.info("Telegram bot connected", username=me.username)
            try:
                commands = [
                    BotCommand("new", "Start a new conversation"),
                    BotCommand("help", "Help"),
                ]
                await bot.set_my_commands(commands)
            except Exception:
                self.log.warning("Could not register the bot's commands", exc_info=True)
            offset: int | None = None
            backoff = 1.0
            try:
                while True:
                    try:
                        updates = await bot.get_updates(
                            offset=offset, timeout=POLL_TIMEOUT, allowed_updates=["message"]
                        )
                    except RetryAfter as e:
                        await asyncio.sleep(_seconds(e.retry_after))
                        continue
                    except NetworkError, TimedOut, Conflict:
                        self.log.warning("Telegram polling failed, retrying", exc_info=True)
                        await asyncio.sleep(backoff)
                        backoff = min(backoff * 2, MAX_BACKOFF)
                        continue
                    backoff = 1.0
                    for update in updates:
                        offset = update.update_id + 1
                        if update.message is not None:
                            try:
                                await self.on_message(update.message)
                            except Exception:
                                self.log.exception("Telegram message failed")
            finally:
                self.bot = None

    # --- Receiving --------------------------------------------------------------------

    def _mentioned(self, message: Message) -> bool:
        reply = message.reply_to_message
        if reply is not None and reply.from_user is not None and reply.from_user.id == self.bot_id:
            return True
        text = message.text or message.caption or ""
        return bool(self.username) and f"@{self.username}".lower() in text.lower()

    async def on_message(self, message: Message) -> None:
        """Handle a message (before downloading anything, its sender must be admitted)."""
        user = message.from_user
        if user is None or user.is_bot:
            return
        is_group = message.chat.type != "private"
        sender_ids = [str(user.id), *([user.username] if user.username else [])]
        if not self.admits(
            sender_ids,
            chat_id=str(message.chat.id),
            is_group=is_group,
            mentioned=self._mentioned(message),
        ):
            return
        text = message.text or message.caption or ""
        if self.username:
            text = text.replace(f"@{self.username}", "").strip()
        attachments, transcripts = await self._media(message)
        text = "\n".join([text, *transcripts]).strip()
        reply_to = ReplyRef(str(message.message_id)) if is_group else None
        incoming = IncomingMessage(
            chat_id=str(message.chat.id),
            sender_id=str(user.id),
            sender_name=user.username or user.first_name,
            text=text,
            is_group=is_group,
            reply_to=reply_to,
            attachments=tuple(attachments),
        )
        await self.host.receive(self, incoming)

    async def _media(self, message: Message) -> tuple[list[Attachment], list[str]]:
        """Download the message's file (and transcribe voice): attachments, transcripts."""
        candidates: list[tuple[Any, str, str | None]] = []
        if message.photo:
            candidates.append((message.photo[-1], "photo.jpg", "image/jpeg"))
        if message.voice:
            candidates.append((message.voice, "voice.ogg", message.voice.mime_type))
        if message.audio:
            audio = message.audio
            candidates.append((audio, audio.file_name or "audio", audio.mime_type))
        if message.document:
            doc = message.document
            candidates.append((doc, doc.file_name or "document", doc.mime_type))
        if message.video:
            candidates.append((
                message.video,
                message.video.file_name or "video.mp4",
                message.video.mime_type,
            ))
        attachments: list[Attachment] = []
        transcripts: list[str] = []
        for media, filename, mime_type in candidates:
            attachment = await self._download(media, filename, mime_type)
            attachments.append(attachment)
            if (
                media is message.voice
                and attachment.path is not None
                and (transcript := await self._transcribe(attachment.path)) is not None
            ):
                transcripts.append(f"[voice message, transcribed]: {transcript}")
        return attachments, transcripts

    async def _download(self, media: Any, filename: str, mime_type: str | None) -> Attachment:
        bot = self.bot
        if bot is None:
            return Attachment(filename=filename, path=None, note="bot not connected")
        size: int | None = media.file_size
        try:
            self.host.media.check_size(size)
            file = await bot.get_file(media.file_id)
            data = bytes(await file.download_as_bytearray())
            return self.host.media.add(filename, data, mime_type)
        except TooLargeError as e:
            return Attachment(filename=filename, path=None, size=size, note=f"too large ({e})")
        except Exception:
            self.log.warning("Telegram download failed", filename=filename, exc_info=True)
            return Attachment(filename=filename, path=None, note="download failed")

    async def _transcribe(self, path: UPath) -> str | None:
        """The voice message's text (None without a Groq key or on failure)."""
        if (key := self._groq_key()) is None:
            return None
        try:
            async with httpx2.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    GROQ_URL,
                    headers={"Authorization": f"Bearer {key}"},
                    files={"file": (path.name, path.read_bytes())},
                    data={"model": "whisper-large-v3"},
                )
                response.raise_for_status()
                match response.json():
                    case {"text": str(text)}:
                        return text.strip() or None
                    case _:
                        return None
        except Exception:
            self.log.warning("Voice transcription failed", exc_info=True)
            return None

    # --- Sending ----------------------------------------------------------------------

    def _bot(self) -> Bot:
        if self.bot is None:
            msg = f"Telegram channel {self.name!r} is not connected"
            raise RuntimeError(msg)
        return self.bot

    async def send_text(self, chat_id: str, text: str, *, reply_to: ReplyRef | None = None) -> None:
        from telegram import ReplyParameters
        from telegram.error import BadRequest

        bot = self._bot()
        for index, chunk in enumerate(split_markdown(text, SPLIT_AT)):
            reply = None
            if index == 0 and reply_to is not None and reply_to.message_id.isdigit():
                reply = ReplyParameters(int(reply_to.message_id), allow_sending_without_reply=True)
            html = markdown_to_telegram_html(chunk)
            if len(html) <= MESSAGE_LIMIT:
                try:
                    await bot.send_message(chat_id, html, parse_mode="HTML", reply_parameters=reply)
                    continue
                except BadRequest:  # HTML Telegram can't parse: send the text as it is
                    self.log.debug("Telegram rejected the HTML, sending plain text", exc_info=True)
            for part in split_markdown(chunk, MESSAGE_LIMIT):
                await bot.send_message(chat_id, part, reply_parameters=reply)
                reply = None

    async def send_file(
        self, chat_id: str, filename: str, data: bytes, caption: str | None = None
    ) -> None:
        bot = self._bot()
        if filename.lower().endswith(_PHOTO_SUFFIXES):
            await bot.send_photo(chat_id, data, caption=caption, filename=filename)
        else:
            await bot.send_document(chat_id, data, caption=caption, filename=filename)

    def working(self, chat_id: str, reply_to: ReplyRef | None) -> AbstractAsyncContextManager[None]:
        """Typing indicator (renewed every 4 seconds, it lasts 5)."""
        from telegram.constants import ChatAction

        bot = self.bot
        if bot is None:
            return super().working(chat_id, reply_to)

        async def typing() -> None:
            await bot.send_chat_action(chat_id, ChatAction.TYPING)

        return self.repeating(typing, 4.0)


def _wait_after(error: Exception) -> float | None:
    """The least seconds to wait before connecting again, None if that can't help."""
    from telegram.error import BadRequest, NetworkError, RetryAfter

    match error:
        case RetryAfter(retry_after=seconds):
            return _seconds(seconds)
        case BadRequest():
            return None
        case NetworkError():  # Also timeouts and errors of the server
            return 0.0
        case _:
            return None


def _seconds(value: object) -> float:
    """A ``retry_after`` (seconds or a timedelta) in seconds."""
    from datetime import timedelta

    match value:
        case timedelta():
            return value.total_seconds()
        case int() | float():
            return float(value)
        case _:
            return 5.0
