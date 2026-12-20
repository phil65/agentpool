"""Discord: a bot on the Gateway (websocket) that answers over the REST API."""

import asyncio
from dataclasses import dataclass
import json
import random
import re
import time
from typing import TYPE_CHECKING, Any, Literal

import httpx2

from agentpool_server.chat_server.channel import ChatChannel, IncomingMessage, ReplyRef
from agentpool_server.chat_server.formatting import markdown_for_discord, split_markdown


if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager

    from websockets.asyncio.client import ClientConnection

    from agentpool_config.chat_channels import DiscordChannelConfig, GroupPolicy
    from agentpool_server.chat_server.channel import ChannelHost


API_BASE = "https://discord.com/api/v10"
GATEWAY_URL = "wss://gateway.discord.gg"
GATEWAY_QUERY = "/?v=10&encoding=json"
MESSAGE_LIMIT = 2000
MAX_BACKOFF = 60.0
RESUME_CLOSE_CODE = 4000
"""Code we close with to resume: closing with 1000 or 1001 invalidates the session."""
MAX_RETRIES = 5
HTTP_TOO_MANY_REQUESTS = 429

OP_DISPATCH = 0
OP_HEARTBEAT = 1
OP_IDENTIFY = 2
OP_RESUME = 6
OP_RECONNECT = 7
OP_INVALID_SESSION = 9
OP_HELLO = 10
OP_HEARTBEAT_ACK = 11

FATAL_CLOSE_CODES = frozenset({4004, 4010, 4011, 4012, 4013, 4014})
"""Authentication failed, invalid shard, sharding required, invalid API version, invalid
or disallowed intents: reconnecting won't help."""
REIDENTIFY_CLOSE_CODES = frozenset({4007, 4009})
"""Invalid sequence, session timed out: the session can't be resumed."""

type AfterClose = Literal["resume", "identify", "fatal"]


class GatewayFatalError(RuntimeError):
    """The gateway refused the bot for good (token, intents)."""


def after_close(code: int | None) -> AfterClose:
    """What to do after the gateway closed with ``code``."""
    if code in FATAL_CLOSE_CODES:
        return "fatal"
    if code in REIDENTIFY_CLOSE_CODES:
        return "identify"
    return "resume"


@dataclass
class GatewaySession:
    """What a dropped gateway connection resumes with."""

    session_id: str | None = None
    resume_url: str | None = None
    sequence: int | None = None

    @property
    def resumable(self) -> bool:
        return self.session_id is not None and self.sequence is not None

    def reset(self) -> None:
        """Forget the session (the next connection identifies anew)."""
        self.session_id = self.resume_url = self.sequence = None


class _RateLimits:
    """Waits out Discord's rate limits: per route (from the headers) and global."""

    def __init__(self) -> None:
        self._blocked_until: dict[str, float] = {}
        self._global_until = 0.0

    async def wait(self, route: str) -> None:
        until = max(self._blocked_until.get(route, 0.0), self._global_until)
        if (delay := until - time.monotonic()) > 0:
            await asyncio.sleep(delay)

    def update(self, route: str, response: httpx2.Response) -> float | None:
        """Note the response's limits; the seconds to wait before a retry (429), else None."""
        headers = response.headers
        if headers.get("x-ratelimit-remaining") == "0":
            reset_after = float(headers.get("x-ratelimit-reset-after", "1"))
            self._blocked_until[route] = time.monotonic() + reset_after
        if response.status_code != HTTP_TOO_MANY_REQUESTS:
            return None
        try:
            body = response.json()
        except ValueError:
            body = {}
        retry_after = float(body.get("retry_after", headers.get("retry-after", 1.0)))
        if body.get("global") or headers.get("x-ratelimit-global"):
            self._global_until = time.monotonic() + retry_after
        else:
            self._blocked_until[route] = time.monotonic() + retry_after
        return retry_after


class DiscordChannel(ChatChannel):
    """A Discord bot.

    Chats are Discord channel IDs (DM channels and guild text channels). In guild channels
    the bot answers when mentioned or replied to (``group_policy``). Dropped gateway
    connections are resumed (session ID, resume URL, sequence); REST calls wait out the
    rate limits.
    """

    max_message_length = MESSAGE_LIMIT

    def __init__(self, config: DiscordChannelConfig, host: ChannelHost) -> None:
        super().__init__(config, host)
        self.config: DiscordChannelConfig = config
        self.session = GatewaySession()
        self.user_id: str | None = None
        self._http: httpx2.AsyncClient | None = None
        self._limits = _RateLimits()
        self._acked = True
        self._established = False
        """The current connection got READY or RESUMED."""
        self._downloads: httpx2.AsyncClient | None = None
        self._handlers: set[asyncio.Task[None]] = set()

    @property
    def group_policy(self) -> GroupPolicy:
        return self.config.group_policy

    @property
    def _auth(self) -> dict[str, str]:
        return {"Authorization": f"Bot {self.config.token.get_secret_value()}"}

    # --- Gateway ----------------------------------------------------------------------

    async def run(self) -> None:
        from websockets.asyncio.client import connect
        from websockets.exceptions import ConnectionClosed, WebSocketException

        self._http = httpx2.AsyncClient(base_url=API_BASE, headers=self._auth, timeout=30.0)
        # Attachments come from the CDN: never with the bot's token
        self._downloads = httpx2.AsyncClient(timeout=60.0, follow_redirects=True)
        backoff = 1.0
        try:
            while True:
                url = (self.session.resume_url or GATEWAY_URL) + GATEWAY_QUERY
                code: int | None = None
                connected = self._established = False
                try:
                    async with connect(url, max_size=16 * 1024 * 1024) as ws:
                        connected = True
                        await self.serve(ws)
                except ConnectionClosed as e:
                    code = e.rcvd.code if e.rcvd is not None else None
                except OSError, TimeoutError, WebSocketException, ValueError, KeyError:
                    self.log.warning("Discord gateway connection failed", exc_info=True)
                if not connected and self.session.resume_url is not None:
                    self.session.resume_url = None  # Resume through the default gateway
                if self._established:  # READY / RESUMED: the next drop starts over
                    backoff = 1.0
                match after_close(code):
                    case "fatal":
                        msg = f"Discord gateway closed the connection for good (code {code})"
                        raise GatewayFatalError(msg)
                    case "identify":
                        self.session.reset()
                    case "resume":
                        pass
                delay = backoff * random.uniform(0.5, 1.0)
                self.log.info("Reconnecting to the Discord gateway", in_seconds=round(delay, 1))
                await asyncio.sleep(delay)
                backoff = min(backoff * 2, MAX_BACKOFF)
        finally:
            for task in list(self._handlers):
                task.cancel()
            await asyncio.gather(*self._handlers, return_exceptions=True)
            await self._http.aclose()
            await self._downloads.aclose()
            self._http = self._downloads = None

    def connect_payload(self) -> dict[str, Any]:
        """RESUME for a resumable session, else IDENTIFY."""
        token = self.config.token.get_secret_value()
        if self.session.resumable:
            data = {
                "token": token,
                "session_id": self.session.session_id,
                "seq": self.session.sequence,
            }
            return {"op": OP_RESUME, "d": data}
        properties = {"os": "linux", "browser": "agentpool", "device": "agentpool"}
        data = {"token": token, "intents": self.config.intents, "properties": properties}
        return {"op": OP_IDENTIFY, "d": data}

    async def serve(self, ws: ClientConnection) -> None:
        """One gateway connection: hello, identify or resume, then events.

        Returns when the gateway asks to reconnect or the session turned invalid (to
        reconnect); raises ``ConnectionClosed`` when the connection drops.
        """
        hello = json.loads(await ws.recv())
        if hello.get("op") != OP_HELLO:
            msg = f"Expected HELLO from the Discord gateway, got op {hello.get('op')}"
            raise ValueError(msg)
        interval = hello["d"]["heartbeat_interval"] / 1000
        heartbeat = asyncio.create_task(self._heartbeat(ws, interval))
        try:
            await ws.send(json.dumps(self.connect_payload()))
            async for raw in ws:
                if await self.handle_frame(ws, json.loads(raw)) == "reconnect":
                    # Not 1000/1001: those end the session on Discord's side
                    code = RESUME_CLOSE_CODE if self.session.resumable else 1000
                    await ws.close(code=code)
                    return
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)

    async def _heartbeat(self, ws: ClientConnection, interval: float) -> None:
        """Heartbeat every ``interval`` (first one jittered); a missing ACK drops the link."""
        self._acked = True
        await asyncio.sleep(interval * random.random())
        while True:
            if not self._acked:  # A zombie connection: close it and resume
                self.log.warning("Discord heartbeat not acknowledged, reconnecting")
                await ws.close(code=RESUME_CLOSE_CODE)
                return
            self._acked = False
            await ws.send(json.dumps({"op": OP_HEARTBEAT, "d": self.session.sequence}))
            await asyncio.sleep(interval)

    async def handle_frame(self, ws: ClientConnection, frame: dict[str, Any]) -> str | None:
        """Handle a gateway frame: ``"reconnect"`` when the connection should end."""
        if (sequence := frame.get("s")) is not None:
            self.session.sequence = sequence
        match frame.get("op"):
            case 0:  # OP_DISPATCH
                self._dispatch(frame.get("t"), frame.get("d") or {})
            case 1:  # OP_HEARTBEAT: the gateway asks for one now
                await ws.send(json.dumps({"op": OP_HEARTBEAT, "d": self.session.sequence}))
            case 11:  # OP_HEARTBEAT_ACK
                self._acked = True
            case 7:  # OP_RECONNECT: resume on a new connection
                self.log.info("Discord gateway asked to reconnect")
                return "reconnect"
            case 9:  # OP_INVALID_SESSION: d tells whether it can be resumed
                if not frame.get("d"):
                    self.session.reset()
                self.log.info("Discord session invalid", resumable=bool(frame.get("d")))
                await asyncio.sleep(random.uniform(1, 5))
                return "reconnect"
        return None

    def _dispatch(self, event: str | None, data: dict[str, Any]) -> None:
        match event:
            case "READY":
                self.session.session_id = data.get("session_id")
                self.session.resume_url = data.get("resume_gateway_url")
                self.user_id = str((data.get("user") or {}).get("id") or "") or None
                self._established = True
                self.log.info("Discord gateway ready", user_id=self.user_id)
            case "RESUMED":
                self._established = True
                self.log.info("Discord session resumed")
            case "MESSAGE_CREATE":
                task = asyncio.create_task(self._on_message_safe(data))
                self._handlers.add(task)
                task.add_done_callback(self._handlers.discard)
            case _:
                pass

    # --- Receiving --------------------------------------------------------------------

    async def _on_message_safe(self, data: dict[str, Any]) -> None:
        try:
            await self.on_message(data)
        except Exception:
            self.log.exception("Discord message failed")

    def _mentioned(self, data: dict[str, Any]) -> bool:
        if self.user_id is None:
            return False
        if any(str(m.get("id")) == self.user_id for m in data.get("mentions") or []):
            return True
        referenced = data.get("referenced_message") or {}
        return str((referenced.get("author") or {}).get("id")) == self.user_id

    async def on_message(self, data: dict[str, Any]) -> None:
        """Handle a MESSAGE_CREATE (the sender is admitted before anything is downloaded)."""
        author = data.get("author") or {}
        sender_id = str(author.get("id") or "")
        channel_id = str(data.get("channel_id") or "")
        if author.get("bot") or not sender_id or not channel_id or sender_id == self.user_id:
            return
        is_group = data.get("guild_id") is not None
        sender_ids = [sender_id, *([author["username"]] if author.get("username") else [])]
        if not self.admits(
            sender_ids, chat_id=channel_id, is_group=is_group, mentioned=self._mentioned(data)
        ):
            return
        text = data.get("content") or ""
        if self.user_id:
            text = re.sub(rf"<@!?{self.user_id}>", "", text).strip()
        attachments = []
        if self._downloads is not None:
            for item in data.get("attachments") or []:
                attachment = await self.host.media.download(
                    self._downloads,
                    item["url"],
                    item.get("filename") or "attachment",
                    size=item.get("size"),
                    mime_type=item.get("content_type"),
                )
                attachments.append(attachment)
        message_id = str(data.get("id") or "")
        incoming = IncomingMessage(
            chat_id=channel_id,
            sender_id=sender_id,
            sender_name=author.get("global_name") or author.get("username"),
            text=text,
            is_group=is_group,
            reply_to=ReplyRef(message_id) if is_group and message_id else None,
            attachments=tuple(attachments),
        )
        await self.host.receive(self, incoming)

    # --- Sending ----------------------------------------------------------------------

    async def request(self, method: str, path: str, **kwargs: Any) -> httpx2.Response:
        """A REST call, waiting out rate limits (retried on 429)."""
        if self._http is None:
            msg = f"Discord channel {self.name!r} is not connected"
            raise RuntimeError(msg)
        route = f"{method} {path}"
        for _ in range(MAX_RETRIES):
            await self._limits.wait(route)
            response = await self._http.request(method, path, **kwargs)
            if (retry_after := self._limits.update(route, response)) is None:
                response.raise_for_status()
                return response
            self.log.warning("Discord rate limit", route=route, retry_after=retry_after)
        msg = f"Discord kept rate-limiting {route}"
        raise RuntimeError(msg)

    async def send_text(self, chat_id: str, text: str, *, reply_to: ReplyRef | None = None) -> None:
        path = f"/channels/{chat_id}/messages"
        for index, chunk in enumerate(split_markdown(markdown_for_discord(text), MESSAGE_LIMIT)):
            payload: dict[str, Any] = {"content": chunk, "allowed_mentions": {"parse": []}}
            if index == 0 and reply_to is not None:
                reference = {"message_id": reply_to.message_id, "fail_if_not_exists": False}
                payload["message_reference"] = reference
            await self.request("POST", path, json=payload)

    async def send_file(
        self, chat_id: str, filename: str, data: bytes, caption: str | None = None
    ) -> None:
        payload = {"content": caption or "", "allowed_mentions": {"parse": []}}
        files = {"files[0]": (filename, data)}
        form = {"payload_json": json.dumps(payload)}
        await self.request("POST", f"/channels/{chat_id}/messages", data=form, files=files)

    def working(self, chat_id: str, reply_to: ReplyRef | None) -> AbstractAsyncContextManager[None]:
        """Typing indicator (renewed every 8 seconds, it lasts 10)."""

        async def typing() -> None:
            await self.request("POST", f"/channels/{chat_id}/typing")

        return self.repeating(typing, 8.0)
