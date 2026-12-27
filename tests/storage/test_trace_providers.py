"""Codex' threads and OpenCode's sessions, read from disk."""

from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
import json
import sqlite3
from typing import TYPE_CHECKING, Any

from pydantic_ai import (
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
import pytest

from agentpool_config.session import SessionQuery
from agentpool_config.storage import CodexStorageConfig, OpenCodeStorageConfig
from agentpool_storage.models import QueryFilters, StatsFilters


if TYPE_CHECKING:
    from pathlib import Path

    from agentpool_storage.base import StorageProvider

CODEX = "01a00000-0000-7000-8000-00000000000"
START = 1_796_119_200_000  # 2026-12-01T10:00:00Z


def _said(role: str, text: str) -> tuple[str, dict[str, Any]]:
    kind = "input_text" if role == "user" else "output_text"
    content = [{"type": kind, "text": text}]
    return "response_item", {"type": "message", "role": role, "content": content}


def _codex(home: Path) -> StorageProvider:
    """Two threads: one with two rounds of tools, a newer one in another folder."""
    folder = home / "sessions" / "2026" / "12" / "01"
    folder.mkdir(parents=True)
    tokens = {
        "input_tokens": 10,
        "cached_input_tokens": 4,
        "output_tokens": 5,
        "reasoning_output_tokens": 1,
        "total_tokens": 15,
    }
    threads = {
        "1": [
            ("session_meta", {"id": f"{CODEX}1", "cwd": "/work"}),
            ("event_msg", {"type": "task_started", "turn_id": "t1"}),
            ("turn_context", {"turn_id": "t1", "model": "gpt-5.5"}),
            _said("user", "Fix it"),
            *[
                item
                for n in (1, 2)
                for item in (
                    (
                        "response_item",
                        {
                            "type": "function_call",
                            "name": "bash",
                            "call_id": f"c{n}",
                            "arguments": json.dumps({"n": n}),
                        },
                    ),
                    (
                        "response_item",
                        {"type": "function_call_output", "call_id": f"c{n}", "output": f"r{n}"},
                    ),
                )
            ],
            _said("assistant", "Done"),
            (
                "event_msg",
                {
                    "type": "token_count",
                    "info": {"total_token_usage": tokens, "last_token_usage": tokens},
                },
            ),
            ("event_msg", {"type": "task_complete", "turn_id": "t1"}),
        ],
        "2": [
            ("session_meta", {"id": f"{CODEX}2", "cwd": "/other"}),
            ("event_msg", {"type": "task_started", "turn_id": "t2"}),
            _said("user", "Hello"),
            _said("assistant", "Hi"),
        ],
    }
    for hour, (name, items) in enumerate(threads.items(), start=10):
        lines = [
            {"timestamp": f"2026-12-01T{hour}:00:{at:02}.000Z", "type": kind, "payload": payload}
            for at, (kind, payload) in enumerate(items)
        ]
        path = folder / f"rollout-2026-12-01T{hour}-00-00-{CODEX}{name}.jsonl"
        path.write_text("".join(f"{json.dumps(line)}\n" for line in lines))
    return CodexStorageConfig(path=str(home)).get_provider()


def _opencode(home: Path) -> StorageProvider:
    """The same two as sessions of OpenCode."""

    def tool(n: int) -> dict[str, Any]:
        content = [{"type": "text", "text": f"r{n}"}]
        state = {"status": "completed", "input": {"n": n}, "content": content}
        return {"type": "tool", "id": f"c{n}", "name": "bash", "state": state}

    def answer(*content: dict[str, Any], output: int = 0) -> dict[str, Any]:
        cache = {"read": 4, "write": 0}
        return {
            "model": {"id": "gpt-5.5", "providerID": "openai"},
            "content": content,
            "finish": "stop",
            "tokens": {"input": 6, "output": output, "reasoning": 1, "cache": cache},
        }

    done, hi = ({"type": "text", "text": text} for text in ("Done", "Hi"))
    messages = [
        ("t1-user", f"{CODEX}1", "user", {"text": "Fix it"}),
        ("t1-assistant", f"{CODEX}1", "assistant", answer(tool(1), tool(2), done, output=4)),
        ("t2-user", f"{CODEX}2", "user", {"text": "Hello"}),
        ("t2-assistant", f"{CODEX}2", "assistant", answer(hi)),
    ]
    with closing(sqlite3.connect(home / "opencode.db")) as db, db:
        db.execute(
            "CREATE TABLE session_v2 (id TEXT PRIMARY KEY, title TEXT, directory TEXT NOT NULL,"
            " parent_id TEXT, fork_session_id TEXT, model TEXT, revert TEXT,"
            " time_created INTEGER NOT NULL, time_updated INTEGER NOT NULL,"
            " time_archived INTEGER, cost REAL NOT NULL DEFAULT 0,"
            " tokens_input INTEGER NOT NULL DEFAULT 0, tokens_output INTEGER NOT NULL DEFAULT 0,"
            " tokens_reasoning INTEGER NOT NULL DEFAULT 0,"
            " tokens_cache_read INTEGER NOT NULL DEFAULT 0,"
            " tokens_cache_write INTEGER NOT NULL DEFAULT 0)"
        )
        db.execute(
            "CREATE TABLE session_message (id TEXT PRIMARY KEY, session_id TEXT NOT NULL,"
            " type TEXT NOT NULL, seq INTEGER NOT NULL, time_created INTEGER NOT NULL,"
            " data TEXT NOT NULL)"
        )
        for hour, (name, title, cwd) in enumerate([
            ("1", "Fix it", "/work"),
            ("2", "Hello", "/other"),
        ]):
            time = START + hour * 3_600_000
            db.execute(
                "INSERT INTO session_v2 (id, title, directory, time_created, time_updated)"
                " VALUES (?, ?, ?, ?, ?)",
                (f"{CODEX}{name}", title, cwd, time, time),
            )
        for at, (message_id, session, kind, data) in enumerate(messages):
            time = START + (at // 2) * 3_600_000 + at * 1000
            row = (message_id, session, kind, at, time, json.dumps(data))
            db.execute("INSERT INTO session_message VALUES (?, ?, ?, ?, ?, ?)", row)
    return OpenCodeStorageConfig(path=str(home)).get_provider()


@pytest.fixture(params=[_codex, _opencode], ids=["codex", "opencode"])
def provider(request: pytest.FixtureRequest, tmp_path: Path) -> StorageProvider:
    return request.param(tmp_path)


async def test_sessions_come_newest_first(provider: StorageProvider) -> None:
    second, first = await provider.get_sessions(QueryFilters())
    assert [m.content for m in first["messages"]] == ["Fix it", "Done"]
    assert [m.content for m in second["messages"]] == ["Hello", "Hi"]
    assert (first["id"], first["title"]) == (f"{CODEX}1", "Fix it")
    assert first["start_time"] == "2026-12-01T10:00:00+00:00"
    assert await provider.get_session_counts() == (2, 4)


async def test_sessions_can_be_filtered(provider: StorageProvider) -> None:
    async def ids(**filters: Any) -> list[str]:
        return [c["id"][-1] for c in await provider.get_sessions(QueryFilters(**filters))]

    assert await ids(limit=1) == ["2"]
    assert await ids(cwd="/work") == ["1"]
    assert await ids(query="fix") == ["1"]
    assert await ids(since=datetime(2026, 12, 1, 10, 30, tzinfo=UTC)) == ["2"]
    assert await ids(agent_name="someone") == []
    assert "1" in await ids(model="gpt-5.5")
    assert await ids(model="claude") == []
    assert await provider.get_session_counts(agent_name="someone") == (0, 0)


async def test_a_turn_with_tools_is_a_response_per_round(provider: StorageProvider) -> None:
    _, answer = await provider.get_session_messages(f"{CODEX}1")
    kinds = [[type(part) for part in message.parts] for message in answer.messages]
    calls = [
        part.args for m in answer.messages for part in m.parts if isinstance(part, ToolCallPart)
    ]
    returns = [
        part for m in answer.messages for part in m.parts if isinstance(part, ToolReturnPart)
    ]
    rounds = [[ToolCallPart], [ToolReturnPart]] * 2
    assert kinds == [*rounds, [TextPart]]
    assert calls == [{"n": 1}, {"n": 2}]
    assert [(p.tool_call_id, p.tool_name, p.content) for p in returns] == [
        ("c1", "bash", "r1"),
        ("c2", "bash", "r2"),
    ]
    used = [m.usage for m in answer.messages if isinstance(m, ModelResponse)]
    assert [u.input_tokens for u in used] == [0, 0, 10]
    assert (used[-1].cache_read_tokens, used[-1].output_tokens) == (4, 5)


async def test_a_message_is_found(provider: StorageProvider) -> None:
    found = await provider.get_message("t1-assistant")
    assert found
    assert (found.content, found.session_id) == ("Done", f"{CODEX}1")
    assert await provider.get_message("t1-assistant", session_id=f"{CODEX}1")
    assert await provider.get_message("t1-assistant", session_id=f"{CODEX}2") is None
    assert await provider.get_message("nothing") is None
    for unknown in ("nothing", "2026", CODEX, ""):
        assert await provider.get_session_messages(unknown) == []
        assert await provider.get_message("t1-assistant", session_id=unknown) is None


async def test_messages_are_filtered_by_session_and_role(provider: StorageProvider) -> None:
    query = SessionQuery(name=f"{CODEX}1", roles={"user"})
    assert [m.content for m in await provider.filter_messages(query)] == ["Fix it"]
    newest = await provider.filter_messages(SessionQuery(limit=3))
    assert [m.content for m in newest] == ["Done", "Hello", "Hi"]


async def test_usage_by_day(provider: StorageProvider) -> None:
    filters = StatsFilters(cutoff=datetime(2026, 11, 1, tzinfo=UTC), group_by="day")
    stats = await provider.get_session_stats(filters)
    assert list(stats) == ["2026-12-01"]
    assert stats["2026-12-01"]["usage"].output_tokens >= 5
    assert await provider.get_session_stats(replace(filters, agent_name="someone")) == {}


@pytest.mark.parametrize("config", [CodexStorageConfig, OpenCodeStorageConfig])
async def test_without_the_tool_there_is_nothing(config: Any, tmp_path: Path) -> None:
    provider = config(path=str(tmp_path / "none")).get_provider()
    assert await provider.get_sessions(QueryFilters()) == []
    assert await provider.get_message("m") is None
    assert await provider.get_session_counts() == (0, 0)
