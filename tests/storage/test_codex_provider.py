"""The Codex storage provider against an app-server: every page, read-only."""

import asyncio
from typing import Any

from codexed import CodexClient

from agentpool_storage.codex_provider.provider import CodexStorageProvider
from agentpool_storage.models import QueryFilters


def _thread(thread_id: str) -> dict[str, Any]:
    return {
        "id": thread_id,
        "sessionId": f"session-{thread_id}",
        "preview": f"thread {thread_id}",
        "ephemeral": False,
        "modelProvider": "openai",
        "createdAt": 1796130517,
        "updatedAt": 1796130539,
        "status": {"type": "notLoaded"},
        "cwd": "/work",
        "cliVersion": "0.174.0",
        "source": "vscode",
        "projectId": None,
        "turns": [],
    }


def _turn(turn_id: str, prompt: str, answer: str) -> dict[str, Any]:
    return {
        "id": turn_id,
        "status": "completed",
        "itemsView": "full",
        "items": [
            {
                "type": "userMessage",
                "id": f"{turn_id}-u",
                "content": [{"type": "text", "text": prompt, "text_elements": []}],
            },
            {"type": "agentMessage", "id": f"{turn_id}-a", "text": answer},
        ],
    }


class FakeAppServer:
    """A Codex app-server: answers requests from pages, records the methods called."""

    def __init__(self) -> None:
        self.methods: list[str] = []
        self.turn_params: list[dict[str, Any]] = []
        self._outbox: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._connected = False

    async def start(self) -> None:
        self._connected = True

    async def stop(self) -> None:
        self._connected = False
        self._outbox.put_nowait(None)

    @property
    def is_connected(self) -> bool:
        return self._connected

    async def receive(self) -> dict[str, Any] | None:
        return await self._outbox.get()

    async def send(self, message: dict[str, Any]) -> None:
        if "id" not in message:
            return  # A notification
        method: str = message["method"]
        params: dict[str, Any] = message.get("params") or {}
        self.methods.append(method)
        match method, params.get("cursor"):
            case "initialize", _:
                result: dict[str, Any] = {"userAgent": "fake"}
            case "thread/list", None:
                result = {"data": [_thread("t1"), _thread("t2")], "nextCursor": "page-2"}
            case "thread/list", "page-2":
                result = {"data": [_thread("t3")], "nextCursor": None}
            case "thread/turns/list", None:
                self.turn_params.append(params)
                result = {"data": [_turn("turn1", "first?", "one")], "nextCursor": "turns-2"}
            case "thread/turns/list", "turns-2":
                self.turn_params.append(params)
                result = {"data": [_turn("turn2", "second?", "two")], "nextCursor": None}
            case _:
                error = {"code": -32601, "message": f"unexpected {method}"}
                self._outbox.put_nowait({"id": message["id"], "error": error})
                return
        self._outbox.put_nowait({"id": message["id"], "result": result})


async def test_sessions_come_from_every_page_of_threads() -> None:
    server = FakeAppServer()
    async with CodexClient(transport=server) as client:
        provider = CodexStorageProvider(client=client)
        sessions = await provider.get_sessions(QueryFilters())
        limited = await provider.get_sessions(QueryFilters(limit=2))
    assert [s["id"] for s in sessions] == ["t1", "t2", "t3"]
    assert [s["id"] for s in limited] == ["t1", "t2"]


async def test_messages_are_read_from_every_page_of_turns_without_resuming() -> None:
    server = FakeAppServer()
    async with CodexClient(transport=server) as client:
        provider = CodexStorageProvider(client=client)
        messages = await provider.get_session_messages("t1")
    assert [str(m.content) for m in messages if m.role == "assistant"] == ["one", "two"]
    assert "thread/resume" not in server.methods
    # Full items (the default view is a summary), oldest first
    assert {p.get("itemsView") for p in server.turn_params} == {"full"}
    assert {p.get("sortDirection") for p in server.turn_params} == {"asc"}
