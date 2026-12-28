"""A T3 Code environment's ``/mcp`` that replays recorded answers, on a loopback port."""

from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread
from typing import TYPE_CHECKING, Any

from pyt3client import T3Client
import pytest


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


@dataclass
class ReplayServer:
    """Answers T3's ``/mcp`` endpoint with recorded tool results, in order."""

    script: list[dict[str, Any]]
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def handle(self, body: dict[str, Any]) -> tuple[int, dict[str, Any] | None] | None:
        """Status and JSON of the answer to a request; None drops the connection."""
        match body["method"]:
            case "initialize":
                result: dict[str, Any] = {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "T3 Code", "version": "replay"},
                }
            case "notifications/initialized":
                return 202, None
            case "tools/call":
                name, arguments = body["params"]["name"], body["params"]["arguments"]
                self.calls.append((name, arguments))
                assert self.script, f"called {name} after the recorded session's end"
                expected = self.script.pop(0)
                assert expected["tool"] == name, f"called {name}, expected {expected['tool']}"
                payload = expected["result"]
                result = {"content": [{"type": "text", "text": json.dumps(payload)}]}
                if expected.get("structured", True):
                    result["structuredContent"] = payload
            case other:
                raise AssertionError(f"unexpected MCP method {other}")
        return 200, {"jsonrpc": "2.0", "id": body["id"], "result": result}


def _handler(replay: ReplayServer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            try:
                answer = replay.handle(body)
            except AssertionError as error:
                answer = 400, {"error": str(error)}  # The client raises it in the test
            if answer is None:
                self.close_connection = True
                return
            status, payload = answer
            self._send(status, b"" if payload is None else json.dumps(payload).encode())

        def do_DELETE(self) -> None:
            self._send(200, b"")

        def _send(self, status: int, content: bytes) -> None:
            self.send_response(status)
            self.send_header("mcp-session-id", "s")
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

    return Handler


@pytest.fixture
def serve() -> Iterator[Callable[[ReplayServer], T3Client]]:
    """Serves a replay until the test ends; returns a client of it."""
    servers: list[ThreadingHTTPServer] = []

    def start(replay: ReplayServer) -> T3Client:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(replay))
        servers.append(server)
        Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        return T3Client(f"http://127.0.0.1:{server.server_port}", "token")

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()
