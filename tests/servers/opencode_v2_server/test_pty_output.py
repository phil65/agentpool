"""PTY websocket output: characters split between two chunks arrive whole."""

import asyncio
from typing import TYPE_CHECKING, Any

import pytest

from agentpool_server.opencode_v2_server.ptys import PtySession
from agentpool_server.opencode_v2_server.routes import pty
from opencode_v2_sdk.models import Pty


if TYPE_CHECKING:
    from collections.abc import MutableMapping

    from fastapi import FastAPI

    from agentpool_server.opencode_v2_server.state import ServerState


PTY_ID = "pty_1"


@pytest.fixture
def session(state: ServerState) -> PtySession:
    """A registered PTY without a process: the tests feed its output."""
    info = Pty(id=PTY_ID, title="t", command="sh", args=[], cwd="/", status="running", pid=1)
    entry = PtySession(info=info, raw_id="1", directory="/")
    state.ptys.sessions[PTY_ID] = entry
    return entry


async def _frames(app: FastAPI, session: PtySession, live: list[bytes]) -> tuple[str, str]:
    """The text a client gets as replay and, fed after it, as ``live`` output until the end."""
    replayed: list[str] = []
    received: list[str] = []
    texts = replayed
    closed = asyncio.Event()
    incoming = [{"type": "websocket.connect"}]

    async def receive() -> dict[str, Any]:
        if incoming:
            return incoming.pop(0)
        await closed.wait()
        return {"type": "websocket.disconnect", "code": 1000}

    async def send(message: MutableMapping[str, Any]) -> None:
        nonlocal texts
        if message["type"] == "websocket.close":
            closed.set()
        elif message.get("text") is not None:
            assert message["text"]  # No empty frames
            texts.append(message["text"])
        elif message.get("bytes") is not None:  # The cursor frame: live output follows
            texts = received
            for chunk in live:
                session.append(chunk)
            for queue in session.subscribers:
                queue.put_nowait(None)

    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0"},
        "scheme": "ws",
        "path": f"/api/pty/{PTY_ID}/connect",
        "raw_path": f"/api/pty/{PTY_ID}/connect".encode(),
        "query_string": b"",
        "headers": [(b"host", b"127.0.0.1:4096")],
        "client": ("127.0.0.1", 1234),
        "server": ("127.0.0.1", 4096),
        "subprotocols": [],
        "state": {},
    }
    await asyncio.wait_for(app(scope, receive, send), 10)
    return "".join(replayed), "".join(received)


async def test_live_characters_split_between_chunks(app: FastAPI, session: PtySession) -> None:
    text = "│ größe 中文 😀 │"
    chunks = [bytes([byte]) for byte in text.encode()]
    assert await _frames(app, session, chunks) == ("", text)


async def test_replayed_characters_split_between_chunks(
    app: FastAPI, session: PtySession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pty, "REPLAY_CHUNK", 2)
    text = "│ größe 中文 😀 │"
    session.append(text.encode())
    assert await _frames(app, session, []) == (text, "")


async def test_character_split_between_replay_and_live(app: FastAPI, session: PtySession) -> None:
    first, second = "中".encode()[:1], "中".encode()[1:]
    session.append(b"a" + first)
    assert await _frames(app, session, [second + b"b"]) == ("a", "中b")


async def test_invalid_and_incomplete_output_is_replaced(app: FastAPI, session: PtySession) -> None:
    assert await _frames(app, session, [b"a\xffb", b"c\xe4\xb8"]) == ("", "a\ufffdbc\ufffd")
