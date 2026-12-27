"""Zed's threads of the formats 0.1.0 and 0.2.0, limited queries, and token counts."""

from contextlib import closing
import json
import sqlite3
from typing import TYPE_CHECKING, Any

from pydantic_ai import ToolCallPart, ToolReturnPart, UserPromptPart
import pytest

from agentpool_config.session import SessionQuery
from agentpool_config.storage import ZedStorageConfig
from agentpool_storage.models import QueryFilters
from agentpool_storage.zed_provider.provider import ZedStorageProvider


if TYPE_CHECKING:
    from pathlib import Path


COLUMNS = (
    "id TEXT PRIMARY KEY, summary TEXT, updated_at TEXT, data_type TEXT, data BLOB,"
    " created_at TEXT, parent_id TEXT, worktree_branch TEXT, folder_paths TEXT,"
    " folder_paths_order TEXT"
)


def _message(number: int, role: str, text: str = "", **fields: Any) -> dict[str, Any]:
    segments = [{"type": "text", "text": text}] if text else []
    return {"id": number, "role": role, "segments": segments, **fields}


def _provider(tmp_path: Path, **threads: list[dict[str, Any]]) -> ZedStorageProvider:
    """A provider of ``threads``, each updated a day after the one before."""
    path = tmp_path / "threads.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute(f"CREATE TABLE threads ({COLUMNS})")
        for day, (name, messages) in enumerate(threads.items(), start=1):
            updated = f"2026-12-{day:02}T00:00:00Z"
            thread = {"version": "0.2.0", "summary": name, "updated_at": updated}
            data = json.dumps({**thread, "messages": messages}).encode()
            db.execute(
                "INSERT INTO threads (id, summary, updated_at, data_type, data)"
                " VALUES (?, ?, ?, 'plain', ?)",
                (name, name, updated, data),
            )
        db.commit()
    return ZedStorageProvider(ZedStorageConfig(path=str(path)))


async def test_old_threads_keep_tool_calls_and_attached_files(tmp_path: Path) -> None:
    read = {"id": "t1", "name": "read_file", "input": {"path": "a"}}
    grep = {"id": "t2", "name": "grep", "input": {}}
    thread = [
        _message(1, "user", context="attached file"),
        _message(
            *(2, "assistant", "reading"),
            tool_uses=[read],
            tool_results=[{"tool_use_id": "t1", "is_error": False, "content": "file body"}],
        ),
        _message(3, "assistant", tool_uses=[grep]),
        # A result can come with a later message
        _message(
            *(4, "user"),
            tool_results=[{"tool_use_id": "t2", "is_error": True, "content": {"Text": "boom"}}],
        ),
        _message(5, "user"),
        _message(6, "assistant", "done"),
    ]
    messages = await _provider(tmp_path, thread=thread).get_session_messages("thread")
    assert [(m.role, m.content) for m in messages] == [
        ("user", "attached file"),
        ("assistant", "reading\n[Tool: read_file]"),
        ("assistant", "[Tool: grep]"),
        ("user", ""),
        ("assistant", "done"),
    ]
    parts = [part for m in messages for request in m.messages for part in request.parts]
    assert [p.content for p in parts if isinstance(p, UserPromptPart)] == ["attached file"]
    calls = [(p.tool_name, p.args, p.tool_call_id) for p in parts if isinstance(p, ToolCallPart)]
    assert calls == [("read_file", {"path": "a"}, "t1"), ("grep", {}, "t2")]
    assert [
        (p.tool_name, p.content, p.tool_call_id, p.outcome)
        for p in parts
        if isinstance(p, ToolReturnPart)
    ] == [("read_file", "file body", "t1", "success"), ("grep", "boom", "t2", "failed")]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (SessionQuery(name="new", limit=2), ["m3", "m4"]),
        (SessionQuery(name="new", limit=1, roles={"user"}), ["m3"]),
        (SessionQuery(limit=5), ["old", "m1", "m2", "m3", "m4"]),
        (SessionQuery(name="new"), ["m1", "m2", "m3", "m4"]),
    ],
)
async def test_a_limit_gives_the_newest_messages(
    tmp_path: Path, query: SessionQuery, expected: list[str]
) -> None:
    roles = ("assistant", "user")
    new = [_message(n, roles[n % 2], f"m{n}") for n in range(1, 5)]
    provider = _provider(tmp_path, old=[_message(1, "user", "old")], new=new)
    assert [m.content for m in await provider.filter_messages(query)] == expected


async def test_cached_tokens_are_part_of_the_input(tmp_path: Path) -> None:
    """Zed counts them apart from the input, like Anthropic."""
    provider = _provider(tmp_path, thread=[_message(1, "user", "hi")])
    usage = {
        "input_tokens": 20,
        "output_tokens": 300,
        "cache_creation_input_tokens": 4000,
        "cache_read_input_tokens": 50_000,
    }
    with closing(sqlite3.connect(provider.db_path)) as db:
        db.execute(
            "UPDATE threads SET data = json_set(data, '$.cumulative_token_usage', json(?))",
            (json.dumps(usage),),
        )
        db.commit()
    [session] = await provider.get_sessions(QueryFilters())
    used = session["token_usage"]
    assert used is not None
    assert (used.input_tokens, used.total_tokens) == (54_020, 54_320)
    assert (used.cache_write_tokens, used.cache_read_tokens) == (4000, 50_000)
