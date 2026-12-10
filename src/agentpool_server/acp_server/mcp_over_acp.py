"""MCP servers a client provides over the ACP connection (MCP-over-ACP, ``"type": "acp"``).

A client declares such a server in ``session/new`` (or load / resume / fork) with a
``serverId``; agentpool then sends its MCP requests as ``mcp/message`` requests over the
session's ACP connection, through aclientp's :class:`~aclientp.mcp_over_acp.McpOverAcpCaller`.

The server is used like any other MCP server: :class:`AcpMcpTransport` is a FastMCP client
transport, so ``MCPClient`` and ``MCPResourceProvider`` (tools, prompts, resources, list
changes) work unchanged. Below the MCP client session it replaces the JSON-RPC dispatcher:

- every request goes out as one ``mcp/message`` naming the ACP session, and for
  ``tools/call`` the tool call (from ``_meta["claudecode/toolUseId"]``, which
  ``MCPClient.call_tool`` sets), so the client's admit check can tell what the call is for;
- the request's ``mcp/message`` notifications come back to it (progress to its progress
  callback, the rest to the session, e.g. the ``subscriptions/listen`` stream's events);
- cancelling a request (a cancelled turn, a timeout) sends ``$/cancel_request``.

The server lives on the client's side of one connection: while the session has no
connection (a detached session, ``DETACHED_SESSIONS.md``) its requests fail at once, and
:meth:`AcpMcpTransport.attach` points them at the next connection that serves it.

The binding speaks MCP 2026-07-28 only and has no handshake: the connection adopts that
version without a ``server/discover`` round trip. No request is sent before the client
was told about the session (``AcpMcpTransport.open``): its admit check may refuse
requests for a session it does not know yet.

Spec: the MCP-over-ACP RFD (``docs/rfds/mcp-over-acp.mdx`` of agent-client-protocol).
"""

import asyncio
import contextlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Unpack
import uuid

from aclientp.exceptions import RequestError
from aclientp.mcp_over_acp import MCP_PROTOCOL_VERSION
import anyio
import anyio.abc
from fastmcp.client.transports import ClientTransport
from fastmcp.client.transports.base import SessionKwargs, TransportOptions
from mcp.shared.dispatcher import run_notify_intercept
from mcp.shared.exceptions import MCPError, NoBackChannelError
from mcp.shared.transport_context import TransportContext
from mcp_types import CONNECTION_CLOSED, REQUEST_TIMEOUT

from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping

    from aclientp.mcp_over_acp import ConnectionLike, McpNotification, McpOverAcpCaller
    from mcp import ClientSession
    from mcp.shared.dispatcher import (
        CallOptions,
        OnNotify,
        OnNotifyIntercept,
        OnRequest,
        ProgressFnT,
    )
    from mcp_types import RequestId


logger = get_logger(__name__)

TOOL_CALL_ID_META = "claudecode/toolUseId"
"""Inner ``_meta`` key ``MCPClient.call_tool`` puts the tool call id in."""

_TRANSPORT = TransportContext(kind="acp", can_send_request=False)
"""MCP 2026-07-28 has no server-initiated requests: no back channel."""


@dataclass
class _NotificationContext:
    """``DispatchContext`` of a notification a request of ours received."""

    request_id: RequestId | None = None
    transport: TransportContext = _TRANSPORT
    message_metadata: None = None
    cancel_requested: anyio.Event = field(default_factory=anyio.Event)

    @property
    def can_send_request(self) -> bool:
        return False

    async def send_raw_request(
        self, method: str, params: Mapping[str, Any] | None, opts: CallOptions | None = None
    ) -> dict[str, Any]:
        raise NoBackChannelError(method)

    async def notify(
        self, method: str, params: Mapping[str, Any] | None, opts: CallOptions | None = None
    ) -> None:
        return

    async def progress(
        self, progress: float, total: float | None = None, message: str | None = None
    ) -> None:
        return


class _AcpDispatcher:
    """MCP ``Dispatcher`` sending each request as an ACP ``mcp/message`` request."""

    def __init__(self, transport: AcpMcpTransport) -> None:
        self._transport = transport
        self._on_notify: OnNotify | None = None
        self._intercept: OnNotifyIntercept | None = None
        self._closed = anyio.Event()

    async def run(
        self,
        on_request: OnRequest,
        on_notify: OnNotify,
        on_notify_intercept: OnNotifyIntercept | None = None,
        *,
        task_status: anyio.abc.TaskStatus[None] = anyio.TASK_STATUS_IGNORED,
    ) -> None:
        self._on_notify = on_notify
        self._intercept = on_notify_intercept
        task_status.started()
        try:
            await self._closed.wait()  # Requests go out from their callers' tasks
        finally:
            self._closed.set()

    async def notify(
        self, method: str, params: Mapping[str, Any] | None, opts: CallOptions | None = None
    ) -> None:
        # MCP 2026-07-28 defines no client notifications (cancelling is $/cancel_request)
        logger.debug("Dropping MCP notification to an ACP server", method=method)

    async def send_raw_request(
        self, method: str, params: Mapping[str, Any] | None, opts: CallOptions | None = None
    ) -> dict[str, Any]:
        """Send one MCP request as ``mcp/message`` and return its inner result.

        Raises:
            MCPError: The server's MCP error, an outer ACP failure (with its code), a
                timeout, or a closed connection.
        """
        opts = opts or {}
        transport = self._transport
        if self._closed.is_set():
            raise MCPError(CONNECTION_CLOSED, "Connection closed")
        request_id = str(opts.get("request_id") or f"agentpool:{uuid.uuid4()}")
        inner = dict(params or {})
        meta = dict(inner.get("_meta") or {})
        on_progress = opts.get("on_progress")
        if on_progress is not None:
            meta["progressToken"] = request_id
            inner["_meta"] = meta
        tool_call_id = meta.get(TOOL_CALL_ID_META) if method == "tools/call" else None
        tool_call_id_str = str(tool_call_id) if tool_call_id else None

        async def on_notification(notification: McpNotification) -> None:
            await self._deliver(request_id, notification, on_progress)

        try:
            with anyio.fail_after(opts.get("timeout")):
                await transport.opened.wait()
                session_id = (
                    await transport.resolve_session(tool_call_id_str)
                    if transport.resolve_session is not None
                    else transport.session_id
                )
                if transport.connection is None:
                    msg = (
                        f"MCP server {transport.server_id!r} is provided by the client, "
                        "which is not connected to this session"
                    )
                    raise MCPError(CONNECTION_CLOSED, msg)
                outcome = await transport.caller.request(
                    transport.connection,
                    transport.server_id,
                    method,
                    inner,
                    session_id=session_id,
                    tool_call_id=tool_call_id_str,
                    request_id=request_id,
                    on_notification=on_notification,
                )
        except TimeoutError:
            msg = f"Timed out after {opts.get('timeout')}s waiting for {method!r}"
            raise MCPError(REQUEST_TIMEOUT, msg) from None
        except RequestError as e:  # Outer ACP failure (binding error, cancelled, ...)
            raise MCPError(e.code, str(e), e.data) from e
        except ConnectionError as e:
            raise MCPError(CONNECTION_CLOSED, f"ACP connection closed: {e}") from e
        if outcome.error is not None:
            error = outcome.error
            raise MCPError(error["code"], error["message"], error.get("data"))
        result = outcome.result
        return result if isinstance(result, dict) else {}

    async def _deliver(
        self,
        request_id: str,
        notification: McpNotification,
        on_progress: ProgressFnT | None,
    ) -> None:
        method, params = notification.method, notification.params or {}
        if method == "notifications/progress":
            progress = params.get("progress")
            if on_progress is not None and isinstance(progress, int | float):
                await on_progress(progress, params.get("total"), params.get("message"))
            return
        if run_notify_intercept(self._intercept, method, params):
            return  # e.g. an event of a subscriptions/listen stream
        if self._on_notify is not None:
            await self._on_notify(_NotificationContext(request_id), method, params)


class AcpMcpTransport(ClientTransport):
    """FastMCP client transport to an MCP server provided over an ACP connection.

    Connect with ``fastmcp.Client(transport, mode=MCP_PROTOCOL_VERSION)``: the binding has
    no handshake. Requests wait until :meth:`open` (the client knows the session).
    """

    def __init__(
        self,
        caller: McpOverAcpCaller,
        connection: ConnectionLike,
        server_id: str,
        session_id: str,
        *,
        resolve_session: Callable[[str | None], Awaitable[str]] | None = None,
    ) -> None:
        """Create a transport.

        Args:
            caller: Sends the requests and routes their notifications (the connection's)
            connection: The ACP connection to the client providing the server
            server_id: The ``serverId`` the client declared
            session_id: The ACP session the server was declared for
            resolve_session: Optional async resolver mapping the active context (and optional
                tool call ID) to the session ID that owns the request (e.g. a child session)
        """
        self.caller = caller
        self.connection: ConnectionLike | None = connection
        """The connection to the client serving it; None while the session has none."""
        self.server_id = server_id
        self.session_id = session_id
        self.resolve_session = resolve_session
        self.opened = asyncio.Event()
        """Set once the client knows the session (its requests can go out)."""

    def open(self) -> None:
        """Let requests go out: the client was told about the session."""
        self.opened.set()

    def attach(self, caller: McpOverAcpCaller, connection: ConnectionLike, server_id: str) -> None:
        """Send the requests over another connection whose client serves the server."""
        self.caller, self.connection, self.server_id = caller, connection, server_id

    def detach(self) -> None:
        """The connection went away: requests fail until :meth:`attach`."""
        self.connection = None

    @contextlib.asynccontextmanager
    async def connect_session(
        self,
        *,
        transport_options: TransportOptions | None = None,
        **session_kwargs: Unpack[SessionKwargs],
    ) -> AsyncGenerator[ClientSession]:
        options = transport_options or TransportOptions()
        dispatcher = _AcpDispatcher(self)
        async with options.session_class(dispatcher=dispatcher, **session_kwargs) as session:
            yield session

    def __repr__(self) -> str:
        return f"<AcpMcpTransport(server_id={self.server_id!r}, session={self.session_id!r})>"


__all__ = ["MCP_PROTOCOL_VERSION", "AcpMcpTransport"]
