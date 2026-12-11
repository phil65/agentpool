"""Refuse requests another site's page sends through the user's browser.

Servers without auth trust whoever reaches them, a loopback host included. A page from
another site reaches them too: without CORS it can't read the answers, but the browser
still sends a ``no-cors`` request (a POST with a plain-text body needs no preflight), and
a server that parses the body as JSON whatever its content type runs it. Browsers say
where a request comes from (``Origin``, ``Sec-Fetch-Site``); scripts, SDKs and CLIs send
neither and pass.

With a token (``RequireBearerToken``), every request must carry it as well.
"""

from typing import TYPE_CHECKING
from urllib.parse import urlsplit


if TYPE_CHECKING:
    from collections.abc import Mapping

    from starlette.types import ASGIApp, Receive, Scope, Send


def is_cross_site_request(headers: Mapping[str, str]) -> bool:
    """Whether a browser sends this request for a page of another origin.

    Refused: an ``Origin`` other than the server's own (``Host``), and a navigation from
    another site (a link or form that opens the API as a page).
    """
    if (origin := headers.get("origin")) is not None:
        host = headers.get("host")
        return origin == "null" or host is None or urlsplit(origin).netloc != host
    site = headers.get("sec-fetch-site")
    return site in {"cross-site", "same-site"} and headers.get("sec-fetch-mode") == "navigate"


class RefuseCrossSite:
    """ASGI middleware: HTTP requests of another site's page get ``403``."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in {"http", "websocket"}:
            from starlette.datastructures import Headers

            if is_cross_site_request(Headers(scope=scope)):
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 4403})
                    return
                from starlette.responses import JSONResponse

                error = {"error": "Cross-site requests are not allowed"}
                await JSONResponse(error, status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


class RequireBearerToken:
    """ASGI middleware: requests without ``Authorization: Bearer <token>`` get ``401``.

    The comparison takes constant time. The token travels only in the header: query
    parameters end up in logs and browser history.
    """

    def __init__(self, app: ASGIApp, *, token: str) -> None:
        self.app = app
        self.expected = f"Bearer {token}".encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in {"http", "websocket"}:
            import hmac

            from starlette.datastructures import Headers

            given = Headers(scope=scope).get("authorization", "").encode()
            if not hmac.compare_digest(given, self.expected):
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 4401})
                    return
                from starlette.responses import JSONResponse

                headers = {"WWW-Authenticate": "Bearer"}
                error = {"error": "Missing or invalid bearer token"}
                await JSONResponse(error, status_code=401, headers=headers)(scope, receive, send)
                return
        await self.app(scope, receive, send)
