"""One client's connection: JSON-RPC over a WebSocket.

Messages that depend on each other's order (subscribing, dispatching actions, creating a
session) are handled one after the other; a client sends them without waiting for the answers.
Lookups run beside them, so a slow one holds up nothing. What goes to the client is queued and
written by one task: a client that reads slowly never holds up a turn or another client.
"""

import asyncio
import contextlib
import json
from typing import TYPE_CHECKING, Any

from starlette.websockets import WebSocketDisconnect

from agentpool.log import get_logger
from agentpool.utils.tasks import TaskManager
from agentpool_server.ahp_server._spec import ACTION_INTRODUCED_IN, SUPPORTED_VERSIONS
from agentpool_server.ahp_server.channels import Origin
from agentpool_server.ahp_server.models import (
    InitializeParams,
    ReconnectParams,
    SubscribeParams,
    UnsubscribeParams,
)
from agentpool_server.ahp_server.wire import (
    AhpError,
    InvalidParamsError,
    InvalidRequestError,
    UnsupportedVersionError,
    negotiate,
    normalize_uri,
    parse_action,
    parse_params,
    parse_version,
)


if TYPE_CHECKING:
    from starlette.websockets import WebSocket

    from agentpool_server.ahp_server.channels import Envelope
    from agentpool_server.ahp_server.host import AHPHost
    from agentpool_server.ahp_server.wire import Json, Version


logger = get_logger(__name__)

OUTBOX_SIZE = 20_000
"""Messages a client may be behind before it is disconnected (it can reconnect)."""

TRY_AGAIN_LATER = 1013
"""WebSocket close code for a client that is too far behind."""

LOOKUPS = frozenset({
    "listSessions",
    "ping",
    "resolveSessionConfig",
    "resourceList",
    "resourceRead",
    "resourceResolve",
    "sessionConfigCompletions",
})
"""Requests that change nothing: they need not wait for the messages before them."""

FALLBACK_VERSION = min(SUPPORTED_VERSIONS, key=parse_version)
"""For clients that reconnect to a host that doesn't remember what they negotiated."""


class Connection:
    """A connected client."""

    def __init__(self, host: AHPHost, websocket: WebSocket) -> None:
        """Serve ``host`` on ``websocket`` (not accepted yet)."""
        self.host = host
        self.websocket = websocket
        self.client_id: str | None = None
        self.version: Version = parse_version(FALLBACK_VERSION)
        self._outbox: asyncio.Queue[str | None] = asyncio.Queue()
        self._close_code = 1000
        self._closing = False
        self._lookups = TaskManager()

    # --- sending -------------------------------------------------------------------------

    def _send(self, message: Json) -> None:
        if self._closing:
            return
        if self._outbox.qsize() >= OUTBOX_SIZE:
            logger.warning("Disconnecting a client that is too far behind", client=self.client_id)
            while not self._outbox.empty():
                self._outbox.get_nowait()
            self.close(TRY_AGAIN_LATER)
            return
        self._outbox.put_nowait(json.dumps({"jsonrpc": "2.0", **message}, separators=(",", ":")))

    def close(self, code: int = 1000) -> None:
        """Close the connection once what is queued has been sent."""
        if not self._closing:
            self._closing = True
            self._close_code = code
            self._outbox.put_nowait(None)

    def _understands(self, envelope: Envelope) -> bool:
        """Whether the negotiated version has the action."""
        return parse_version(ACTION_INTRODUCED_IN[envelope.action_type]) <= self.version

    def send_action(self, envelope: Envelope) -> None:
        """Send an action, unless it is newer than the client's version."""
        if self._understands(envelope):
            self._send({"method": "action", "params": envelope.data})

    def notify(self, method: str, params: Json) -> None:
        """Send a notification."""
        self._send({"method": method, "params": params})

    async def _write(self) -> None:
        with contextlib.suppress(WebSocketDisconnect, RuntimeError):  # Gone: the reader ends too
            while (text := await self._outbox.get()) is not None:
                await self.websocket.send_text(text)
            await self.websocket.close(self._close_code)

    # --- receiving -----------------------------------------------------------------------

    async def run(self) -> None:
        """Accept the connection and serve it until it closes."""
        await self.websocket.accept()
        writer = asyncio.create_task(self._write(), name="ahp-connection-writer")
        try:
            while True:
                await self._receive(await self.websocket.receive_text())
        except WebSocketDisconnect, RuntimeError, KeyError:  # KeyError: a binary frame
            pass
        finally:
            self._closing = True
            writer.cancel()
            await asyncio.wait([writer])
            await self._lookups.cancel_tasks()
            self.host.disconnected(self)

    async def _receive(self, text: str) -> None:
        try:
            message = json.loads(text)
        except ValueError:
            self._send({"id": None, "error": {"code": -32700, "message": "Invalid JSON"}})
            return
        match message:
            case {"method": str(method), "id": int() | str() as request_id}:
                params = message.get("params")
                if method in LOOKUPS:
                    self._lookups.create_task(self._answer(request_id, method, params))
                else:
                    await self._answer(request_id, method, params)
            case {"method": str(method)}:
                await self._notified(method, message.get("params"))
            case {"id": _}:
                pass  # An answer: the host asks its clients nothing
            case _:
                error = {"code": InvalidRequestError.code, "message": "Not a JSON-RPC message"}
                self._send({"id": None, "error": error})

    async def _answer(self, request_id: int | str, method: str, params: object) -> None:
        try:
            result = await self._request(method, params)
        except AhpError as e:
            error: Json = {"code": e.code, "message": e.message}
            if e.data is not None:
                error["data"] = e.data
            self._send({"id": request_id, "error": error})
            if isinstance(e, UnsupportedVersionError):
                self.close()
        except Exception:
            logger.exception("AHP request failed", method=method)
            error = {"code": AhpError.code, "message": f"{method} failed"}
            self._send({"id": request_id, "error": error})
        else:
            self._send({"id": request_id, "result": result})

    async def _request(self, method: str, params: object) -> Any:
        match method:
            case "ping":
                return None
            case "initialize":
                return await self._initialize(parse_params(InitializeParams, params))
            case "reconnect":
                return await self._reconnect(parse_params(ReconnectParams, params))
        self._require_initialized()
        if method == "subscribe":
            channel = normalize_uri(parse_params(SubscribeParams, params).channel)
            await self.host.open_channel(channel)
            return {"snapshot": self._subscribe(channel)}
        return await self.host.request(method, params)

    def _require_initialized(self) -> str:
        if self.client_id is None:
            raise InvalidRequestError("The connection is not initialized")
        return self.client_id

    # --- handshake -----------------------------------------------------------------------

    def _identify(self, client_id: str, version: str) -> None:
        if self.client_id is not None:
            raise InvalidRequestError("The connection is initialized already")
        self.client_id = client_id
        self.version = parse_version(version)
        self.host.connected(self, client_id, version)

    async def _initialize(self, params: InitializeParams) -> Json:
        version = negotiate(params.protocol_versions)
        self._identify(params.client_id, version)
        opened = await self._open([normalize_uri(c) for c in params.initial_subscriptions or []])
        # No await from here: the snapshots and ``serverSeq`` are of the same moment
        snapshots = [self._subscribe(channel) for channel in opened]
        return {
            "protocolVersion": version,
            "serverSeq": self.host.channels.seq,
            "snapshots": snapshots,
            **self.host.info(),
        }

    async def _reconnect(self, params: ReconnectParams) -> Json:
        version = self.host.version_of(params.client_id) or FALLBACK_VERSION
        self._identify(params.client_id, version)
        wanted = [normalize_uri(channel) for channel in params.subscriptions]
        opened = await self._open(wanted)
        since = int(params.last_seen_server_seq)
        missed = self.host.channels.missed(since, set(opened))
        snapshots = [self._subscribe(channel) for channel in opened]
        if missed is None:
            return {"type": "snapshot", "snapshots": snapshots}
        return {
            "type": "replay",
            "actions": [envelope.data for envelope in missed if self._understands(envelope)],
            "missing": [channel for channel in wanted if channel not in opened],
        }

    async def _open(self, channels: list[str]) -> list[str]:
        """Make channels ready to subscribe to; those that don't exist are left out."""
        opened: list[str] = []
        for channel in dict.fromkeys(channels):
            try:
                await self.host.open_channel(channel)
            except AhpError as e:
                logger.info("Not subscribed", channel=channel, reason=e.message)
            else:
                opened.append(channel)
        return [channel for channel in opened if channel in self.host.channels]

    def _subscribe(self, channel: str) -> Json:
        snapshot = self.host.channels.snapshot(channel)
        self.host.channels.subscribe(channel, self)
        return snapshot

    # --- notifications -------------------------------------------------------------------

    async def _notified(self, method: str, params: object) -> None:
        if self.client_id is None:
            return
        try:
            match method:
                case "unsubscribe":
                    channel = normalize_uri(parse_params(UnsubscribeParams, params).channel)
                    self.host.channels.unsubscribe(self, [channel])
                    self.host.left(channel, self.client_id)
                case "dispatchAction":
                    await self._dispatch(params, self.client_id)
                case _:
                    logger.debug("Ignoring an unknown notification", method=method)
        except AhpError as e:  # A notification has no answer
            logger.warning("Ignoring a notification", method=method, reason=e.message)
        except Exception:
            logger.exception("AHP notification failed", method=method)

    async def _dispatch(self, params: Any, client_id: str) -> None:
        match params:
            case {
                "channel": str(channel),
                "clientSeq": int(client_seq),
                "action": {"type": str(kind), **fields},
            }:
                data: Json = {"type": kind, **fields}
                channel = normalize_uri(channel)
                origin = Origin(client_id, client_seq)
            case _:
                raise InvalidParamsError("No channel, clientSeq or action")
        try:
            await self.host.open_channel(channel)
        except AhpError as e:  # As the spec says: no echo
            logger.info("Ignoring an action", channel=channel, reason=e.message)
            return
        try:
            reason = await self.host.dispatch(channel, parse_action(data), origin)
        except InvalidParamsError as e:
            reason = e.message
        if reason is not None:
            logger.info("Refused an action", channel=channel, action=kind, reason=reason)
            refused = self.host.channels.rejection(channel, data, origin, reason)
            self._send({"method": "action", "params": refused})
