"""AHP server: a WebSocket on any path (VS Code uses ``/``), and ``/healthz``."""

from contextlib import asynccontextmanager
import hmac
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route, WebSocketRoute

from agentpool_server.ahp_server.connection import Connection
from agentpool_server.ahp_server.host import AHPHost
from agentpool_server.http_server import HTTPServer


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from starlette.requests import Request
    from starlette.routing import BaseRoute
    from starlette.websockets import WebSocket

    from agentpool import AgentPool


DEFAULT_PORT = 8770

FORBIDDEN = 4403
UNAUTHORIZED = 4401
"""WebSocket close codes for refused connections (before accepting: an HTTP 403)."""

TOKEN_PARAMETERS = ("tkn", "token")
"""Query parameters for the token (VS Code uses the first)."""


class AHPServer(HTTPServer):
    """Serves the agents of a pool to AHP clients, e.g. VS Code."""

    def __init__(
        self,
        pool: AgentPool[Any],
        *,
        name: str | None = None,
        host: str = "localhost",
        port: int = DEFAULT_PORT,
        working_dir: str | None = None,
        token: str | None = None,
        allowed_origins: Sequence[str] = (),
        raise_exceptions: bool = False,
    ) -> None:
        """Initialize the server.

        Args:
            pool: AgentPool containing available agents
            name: Optional server name (auto-generated if None)
            host: Host to bind server to. A non-loopback host requires ``token``.
            port: Port to bind server to
            working_dir: Where sessions work that name no directory (default: the current one)
            token: Token clients must send, as ``Authorization: Bearer <token>`` or in the URL
                (``?tkn=<token>``): VS Code and browsers can't set headers
            allowed_origins: Web origins whose pages may connect, e.g. ``https://ahp.example``.
                Others are refused: any site could reach a server on this machine.
            raise_exceptions: Whether to raise exceptions during server start

        Raises:
            ValueError: A non-loopback host without a token, or an empty token
        """
        super().__init__(
            pool, name=name, host=host, port=port, raise_exceptions=raise_exceptions, token=token
        )
        self.working_dir = working_dir
        self.allowed_origins = frozenset(origin.rstrip("/") for origin in allowed_origins)
        self.ahp_host: AHPHost | None = None
        """The host while the app runs."""

    async def get_routes(self) -> list[BaseRoute]:
        """The health check, and the WebSocket on any path."""
        return [
            Route("/healthz", self._health),
            WebSocketRoute("/{path:path}", self._connect),
        ]

    async def create_app(self) -> Starlette:
        """The app. It checks origin and token itself: not as other servers of the pool do."""
        return Starlette(routes=await self.get_routes(), lifespan=self.app_lifespan)

    @asynccontextmanager
    async def app_lifespan(self, app: Starlette) -> AsyncGenerator[None]:
        """Run the host."""
        host = self.ahp_host = AHPHost(self.pool, working_dir=self.working_dir)
        await host.start()
        try:
            yield
        finally:
            self.ahp_host = None
            await host.stop()

    async def _health(self, request: Request) -> PlainTextResponse:
        return PlainTextResponse("ok")

    def _allows_origin(self, origin: str | None) -> bool:
        """Whether a client may connect: programs say no origin, VS Code one of its own."""
        if origin is None or origin in self.allowed_origins:
            return True
        return urlsplit(origin).scheme.startswith("vscode-")

    def _allows_token(self, websocket: WebSocket) -> bool:
        if self.token is None:
            return True
        scheme, _, credentials = websocket.headers.get("authorization", "").partition(" ")
        given = [websocket.query_params.get(name, "") for name in TOKEN_PARAMETERS]
        if scheme.lower() == "bearer":
            given.append(credentials.strip())
        expected = self.token.encode()
        return any(hmac.compare_digest(token.encode(), expected) for token in given)

    async def _connect(self, websocket: WebSocket) -> None:
        origin = websocket.headers.get("origin")
        allowed = self._allows_token(websocket)
        websocket.scope["query_string"] = b""  # The web server logs it, with the token
        if not self._allows_origin(origin):
            self.log.warning("Refused a client of another site", origin=origin)
            await websocket.close(FORBIDDEN)
        elif not allowed:
            self.log.warning("Refused a client without a valid token")
            await websocket.close(UNAUTHORIZED)
        else:
            assert self.ahp_host is not None  # Requests come within the lifespan
            await Connection(self.ahp_host, websocket).run()

    @property
    def websocket_url(self) -> str:
        """Where clients connect (without the token)."""
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"ws://{host}:{self.port}"
