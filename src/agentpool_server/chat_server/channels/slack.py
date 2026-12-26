"""Slack: an app over Socket Mode (slack_sdk)."""

import asyncio
from contextlib import asynccontextmanager
import re
from typing import TYPE_CHECKING, Any

import httpx2

from agentpool_server.chat_server.channel import ChatChannel, IncomingMessage, ReplyRef
from agentpool_server.chat_server.formatting import markdown_to_slack, split_markdown


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from contextlib import AbstractAsyncContextManager

    from slack_sdk.socket_mode.async_client import AsyncBaseSocketModeClient
    from slack_sdk.socket_mode.request import SocketModeRequest
    from slack_sdk.web.async_client import AsyncWebClient

    from agentpool_config.chat_channels import GroupPolicy, SlackChannelConfig
    from agentpool_server.chat_server.channel import ChannelHost


SPLIT_AT = 3500
"""Slack takes longer messages, but splits them badly; mrkdwn may grow a little."""
ACCEPTED_SUBTYPES = frozenset({None, "file_share", "thread_broadcast"})
"""Message subtypes of people writing (others: edits, joins, bots)."""


TRANSIENT_ERRORS = frozenset({
    "ratelimited",
    "internal_error",
    "fatal_error",
    "service_unavailable",
    "request_timeout",
})
"""Errors of Slack that pass (others: a wrong token, a missing permission)."""


def _wait_after(error: Exception) -> float | None:
    """The least seconds to wait before connecting again, None if that can't help."""
    from aiohttp import ClientError
    from slack_sdk.errors import SlackApiError
    from slack_sdk.web.async_slack_response import AsyncSlackResponse
    from websockets.exceptions import WebSocketException

    match error:
        case SlackApiError(response=AsyncSlackResponse() as response):
            data = response.data if isinstance(response.data, dict) else {}
            # Without an error of Slack, a proxy or the like answered
            if (name := data.get("error")) is not None and name not in TRANSIENT_ERRORS:
                return None
            retry_after = str((response.headers or {}).get("Retry-After", ""))
            return float(retry_after) if retry_after.isdecimal() else 0.0
        case SlackApiError() | ClientError() | WebSocketException() | OSError():
            return 0.0  # An answer that isn't readable, or none
        case _:
            return None


class SlackChannel(ChatChannel):
    """A Slack app over Socket Mode: no public address needed.

    Chats are Slack conversation IDs (DMs and channels). In channels the bot answers when
    mentioned (``group_policy``), in a thread (``reply_in_thread``). While it works on a
    message, the message has a reaction (``working_reaction``): Slack apps have no typing
    indicator.
    """

    def __init__(self, config: SlackChannelConfig, host: ChannelHost) -> None:
        super().__init__(config, host)
        self.config: SlackChannelConfig = config
        self.web: AsyncWebClient | None = None
        self.bot_user_id: str | None = None

    @property
    def group_policy(self) -> GroupPolicy:
        return self.config.group_policy

    async def run(self) -> None:
        from slack_sdk.socket_mode.websockets import SocketModeClient
        from slack_sdk.web.async_client import AsyncWebClient

        web = AsyncWebClient(token=self.config.bot_token.get_secret_value())
        auth = await self.connecting(web.auth_test, _wait_after)  # Fails on a bad token
        self.web, self.bot_user_id = web, auth.get("user_id")
        client = SocketModeClient(self.config.app_token.get_secret_value(), web_client=web)
        client.socket_mode_request_listeners.append(self._on_request)

        async def connect() -> None:
            client.wss_uri = None  # Each address is for one connection
            await client.connect()

        try:
            await self.connecting(connect, _wait_after)  # Then it reconnects by itself
            self.log.info("Slack app connected", bot_user_id=self.bot_user_id)
            await asyncio.Event().wait()  # Until the server stops the channel
        finally:
            self.web = None
            await client.close()

    # --- Receiving --------------------------------------------------------------------

    async def _on_request(
        self, client: AsyncBaseSocketModeClient, request: SocketModeRequest
    ) -> None:
        from slack_sdk.socket_mode.response import SocketModeResponse

        if request.type != "events_api":
            return
        await client.send_socket_mode_response(SocketModeResponse(envelope_id=request.envelope_id))
        event = (request.payload or {}).get("event") or {}
        try:
            await self.on_event(event)
        except Exception:
            self.log.exception("Slack event failed")

    async def on_event(self, event: dict[str, Any]) -> None:
        """Handle a ``message`` or ``app_mention`` event."""
        kind = event.get("type")
        sender, chat_id = event.get("user"), event.get("channel")
        if kind not in {"message", "app_mention"} or not sender or not chat_id:
            return
        if event.get("subtype") not in ACCEPTED_SUBTYPES or event.get("bot_id"):
            return
        if sender == self.bot_user_id:
            return
        text: str = event.get("text") or ""
        mention = f"<@{self.bot_user_id}>" if self.bot_user_id else None
        is_group = event.get("channel_type") != "im" and not str(chat_id).startswith("D")
        mentioned = kind == "app_mention" or (mention is not None and mention in text)
        if is_group and kind == "message" and mentioned:
            return  # The app_mention event of the same message handles it
        if not self.admits([sender], chat_id=str(chat_id), is_group=is_group, mentioned=mentioned):
            return
        if mention:
            text = re.sub(rf"{re.escape(mention)}\s*", "", text).strip()
        attachments = []
        if files := event.get("files"):
            token = self.config.bot_token.get_secret_value()
            async with httpx2.AsyncClient(timeout=60.0, follow_redirects=True) as http:
                for item in files:
                    if not (url := item.get("url_private_download") or item.get("url_private")):
                        continue
                    attachment = await self.host.media.download(
                        http,
                        url,
                        item.get("name") or "file",
                        headers={"Authorization": f"Bearer {token}"},
                        size=item.get("size"),
                        mime_type=item.get("mimetype"),
                    )
                    attachments.append(attachment)
        ts = str(event.get("ts") or "")
        thread = event.get("thread_ts") or (ts if self.config.reply_in_thread else None)
        incoming = IncomingMessage(
            chat_id=str(chat_id),
            sender_id=sender,
            text=text,
            is_group=is_group,
            reply_to=ReplyRef(ts, thread=thread if is_group else None) if ts else None,
            attachments=tuple(attachments),
        )
        await self.host.receive(self, incoming)

    # --- Sending ----------------------------------------------------------------------

    def _web(self) -> AsyncWebClient:
        if self.web is None:
            msg = f"Slack channel {self.name!r} is not connected"
            raise RuntimeError(msg)
        return self.web

    async def send_text(self, chat_id: str, text: str, *, reply_to: ReplyRef | None = None) -> None:
        web = self._web()
        thread = reply_to.thread if reply_to is not None else None
        for chunk in split_markdown(text, SPLIT_AT):
            await web.chat_postMessage(
                channel=chat_id, text=markdown_to_slack(chunk), thread_ts=thread
            )

    async def send_file(
        self, chat_id: str, filename: str, data: bytes, caption: str | None = None
    ) -> None:
        await self._web().files_upload_v2(
            channel=chat_id, file=data, filename=filename, initial_comment=caption
        )

    def working(self, chat_id: str, reply_to: ReplyRef | None) -> AbstractAsyncContextManager[None]:
        if self.config.working_reaction is None or reply_to is None or self.web is None:
            return super().working(chat_id, reply_to)
        return self._reaction(self.web, chat_id, reply_to.message_id, self.config.working_reaction)

    @asynccontextmanager
    async def _reaction(
        self, web: AsyncWebClient, chat_id: str, ts: str, name: str
    ) -> AsyncGenerator[None]:
        """The reaction on the message while the block runs (failures don't matter)."""
        try:
            await web.reactions_add(channel=chat_id, timestamp=ts, name=name)
        except Exception:
            self.log.debug("Slack reaction failed", exc_info=True)
        try:
            yield
        finally:
            try:
                await web.reactions_remove(channel=chat_id, timestamp=ts, name=name)
            except Exception:
                self.log.debug("Slack reaction removal failed", exc_info=True)
