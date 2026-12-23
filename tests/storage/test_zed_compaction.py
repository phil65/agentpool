"""Zed threads with compactions (``Message::Compaction``, since November 2026)."""

from contextlib import closing
from datetime import UTC, datetime
import sqlite3
from typing import TYPE_CHECKING, Any

from pydantic_ai import ModelRequest, UserPromptPart

from agentpool_config.session import SessionQuery
from agentpool_config.storage import ZedStorageConfig
from agentpool_storage.models import QueryFilters
from agentpool_storage.zed_provider import helpers
from agentpool_storage.zed_provider.helpers import COMPACTION_PREAMBLE, thread_to_chat_messages
from agentpool_storage.zed_provider.models import ZedThread
from agentpool_storage.zed_provider.provider import ZedStorageProvider


if TYPE_CHECKING:
    from pathlib import Path

    import pytest

    from agentpool.messaging import ChatMessage


def _user(text: str, message_id: str) -> dict[str, Any]:
    return {"User": {"id": message_id, "content": [{"Text": text}]}}


def _agent(text: str) -> dict[str, Any]:
    return {"Agent": {"content": [{"Text": text}], "tool_results": {}}}


def _thread(*messages: Any) -> ZedThread:
    return ZedThread.model_validate({
        "title": "t",
        "messages": list(messages),
        "updated_at": "2026-12-01T10:00:00Z",
        "version": "0.3.0",
    })


def test_a_summary_compaction_is_the_user_message_zed_sends() -> None:
    """Zed continues from a compaction with its summary as a user message: so does history."""
    thread = _thread(
        _user("first", "u1"),
        _agent("one"),
        {"Compaction": {"Summary": "We talked about one."}},
        _user("second", "u2"),
        _agent("two"),
    )
    messages = thread_to_chat_messages(thread, "thread-1")
    assert [m.role for m in messages] == ["user", "assistant", "user", "user", "assistant"]
    compaction = messages[2]
    assert compaction.content == f"{COMPACTION_PREAMBLE}We talked about one."
    [request] = compaction.messages
    assert isinstance(request, ModelRequest)
    [part] = request.parts
    assert isinstance(part, UserPromptPart)
    assert part.content == compaction.content


def test_a_provider_native_compaction_adds_no_message() -> None:
    """Its items are the provider's own (Zed sends nothing for them either)."""
    native = {"ProviderNative": {"provider": "openai", "items": [{"type": "compaction"}]}}
    thread = _thread(_user("first", "u1"), {"Compaction": native}, _agent("one"))
    messages = thread_to_chat_messages(thread, "thread-1")
    assert [m.content for m in messages] == ["first", "one"]


def _database(path: Path, threads: dict[str, ZedThread]) -> None:
    columns = (
        "id TEXT, summary TEXT, updated_at TEXT, data_type TEXT, data BLOB, parent_id TEXT,"
        " worktree_branch TEXT, folder_paths TEXT, folder_paths_order TEXT, created_at TEXT"
    )
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(f"CREATE TABLE threads ({columns})")
        for thread_id, thread in threads.items():
            data = thread.model_dump_json(by_alias=True).encode()
            conn.execute(
                "INSERT INTO threads (id, summary, updated_at, data_type, data)"
                " VALUES (?, ?, ?, ?, ?)",
                (thread_id, thread.title, thread.updated_at, "plain", data),
            )
        conn.commit()


async def test_a_thread_that_fails_to_convert_hides_no_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "threads.db"
    good = _thread(_user("hello", "u1"), _agent("hi"))
    _database(db, {"good": good, "broken": good})
    convert = helpers.thread_to_chat_messages

    def failing(thread: ZedThread, thread_id: str) -> list[ChatMessage[str]]:
        if thread_id == "broken":
            raise ValueError("a shape this version can't convert")
        return convert(thread, thread_id)

    monkeypatch.setattr(helpers, "thread_to_chat_messages", failing)
    async with ZedStorageProvider(ZedStorageConfig(path=str(db))) as provider:
        sessions = await provider.get_sessions(QueryFilters())
        broken = await provider.get_session_messages("broken")
    assert [s["id"] for s in sessions] == ["good"]
    assert broken == []


async def test_filter_messages_until_a_time_period(tmp_path: Path) -> None:
    db = tmp_path / "threads.db"
    old = _thread(_user("old", "u1"))
    now = datetime.now(UTC).isoformat()
    recent = _thread(_user("recent", "u2")).model_copy(update={"updated_at": now})
    _database(db, {"old": old, "recent": recent})
    async with ZedStorageProvider(ZedStorageConfig(path=str(db))) as provider:
        messages = await provider.filter_messages(SessionQuery(until="1h"))
    assert [m.content for m in messages] == ["old"]
