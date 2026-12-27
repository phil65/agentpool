"""Session metadata, usage stats and transcript search of the Claude provider (jsonlscan)."""

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import anyenv
import pytest

from agentpool_config.storage import ClaudeStorageConfig
from agentpool_storage.claude_provider.provider import ClaudeStorageProvider
from agentpool_storage.models import QueryFilters, StatsFilters


if TYPE_CHECKING:
    from pathlib import Path

    from agentpool_storage.models import GroupBy


def _user(
    uuid: str, timestamp: str, text: str | list[dict[str, Any]], **extra: Any
) -> dict[str, Any]:
    return {
        "type": "user",
        "uuid": uuid,
        "timestamp": timestamp,
        "cwd": "/work/project",
        "message": {"role": "user", "content": text},
        **extra,
    }


def _assistant(
    uuid: str, timestamp: str, model: str, tokens: tuple[int, int, int, int]
) -> dict[str, Any]:
    return {
        "type": "assistant",
        "uuid": uuid,
        "timestamp": timestamp,
        "message": {
            "id": f"msg_{uuid}",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{"type": "text", "text": "answer"}],
            "usage": {
                "input_tokens": tokens[0],
                "output_tokens": tokens[1],
                "cache_read_input_tokens": tokens[2],
                "cache_creation_input_tokens": tokens[3],
            },
        },
    }


def _write(project: Path, session_id: str, entries: list[dict[str, Any] | str]) -> None:
    lines = [e if isinstance(e, str) else anyenv.dump_json(e) for e in entries]
    (project / f"{session_id}.jsonl").write_text("\n".join(lines) + "\n")


@pytest.fixture
def provider(tmp_path: Path) -> ClaudeStorageProvider:
    project = tmp_path / "projects" / "-work-project"
    project.mkdir(parents=True)
    _write(
        project,
        "session-a",
        [
            {"type": "summary", "summary": "Fix the parser", "leafUuid": "a2"},
            {
                "type": "progress",
                "data": {"message": {"type": "user"}},
                "timestamp": "2026-12-01T09:00:00.000Z",
            },
            _user("u1", "2026-12-01T10:00:00.000Z", "hello\nthere"),
            _assistant("a1", "2026-12-01T10:00:05.000Z", "claude-opus-5-5", (10, 3, 100, 7)),
            # agentpool writes microseconds
            _assistant("a2", "2026-12-02T11:30:00.123456Z", "claude-sonnet-5-5", (7, 2, 0, 0)),
            # cut off by a crash: not a message
            '{"type":"assistant","uuid":"a3","timestamp":"2026-12-02T12:00:00.000Z","message":{"model"',
        ],
    )
    _write(
        project,
        "session-b",
        [
            _user("u2", "2026-12-03T08:00:00.000Z", [{"type": "text", "text": "second session"}]),
            _assistant("a4", "2026-12-03T08:00:09.000Z", "claude-opus-5-5", (1, 1, 1, 1)),
        ],
    )
    # No messages at all: not a session in the list.
    _write(project, "session-empty", [{"type": "progress", "data": {}}])
    return ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))


def test_session_metadata(provider: ClaudeStorageProvider) -> None:
    meta = {m.path.stem: m for m in provider.list_session_metadata()}
    assert set(meta) == {"session-a", "session-b"}
    a = meta["session-a"]
    assert a.message_count == 3
    assert a.started_at == datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    assert a.updated_at == datetime(2026, 12, 2, 11, 30, 0, 123456, tzinfo=UTC)
    assert a.cwd == "/work/project"
    assert a.title == "Fix the parser"
    b = meta["session-b"]
    assert (b.message_count, b.cwd, b.title) == (2, "/work/project", "second session")


async def test_load_session_uses_the_metadata(provider: ClaudeStorageProvider) -> None:
    session = await provider.load_session("session-a")
    assert session is not None
    assert session.cwd == "/work/project"
    assert session.created_at == datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    assert session.metadata == {"title": "Fix the parser", "message_count": 3}
    assert await provider.load_session("session-empty") is None


async def test_stats_by_model(provider: ClaudeStorageProvider) -> None:
    stats = await provider.get_session_stats(
        StatsFilters(cutoff=datetime(2000, 1, 1, tzinfo=UTC), group_by="model")
    )
    opus = stats.pop(next(k for k in stats if "opus" in k))
    assert opus["messages"] == 2
    usage = opus["usage"]
    assert (
        usage.input_tokens,
        usage.output_tokens,
        usage.cache_read_tokens,
        usage.cache_write_tokens,
    ) == (
        120,  # pydantic-ai's convention: incl. the cache reads and writes
        4,
        101,
        8,
    )
    (sonnet,) = stats.values()
    assert sonnet["messages"] == 1
    assert sonnet["usage"].output_tokens == 2


@pytest.mark.parametrize(
    ("group_by", "expected"),
    [
        ("day", {"2026-12-01": 1, "2026-12-02": 1, "2026-12-03": 1}),
        ("hour", {"2026-12-01 10:00": 1, "2026-12-02 11:00": 1, "2026-12-03 08:00": 1}),
        ("agent", {"claude": 3}),
    ],
)
async def test_stats_grouped_by_time(
    provider: ClaudeStorageProvider, group_by: str, expected: dict[str, int]
) -> None:
    filters = StatsFilters(cutoff=datetime(2000, 1, 1, tzinfo=UTC), group_by=group_by)  # type: ignore[arg-type]
    stats = await provider.get_session_stats(filters)
    assert {k: v["messages"] for k, v in stats.items()} == expected


@pytest.mark.parametrize(
    ("group_by", "key"),
    [("hour", "2026-12-02 00:00"), ("day", "2026-12-02"), ("model", "opus")],
)
async def test_response_usage_across_midnight(tmp_path: Path, group_by: GroupBy, key: str) -> None:
    project = tmp_path / "projects" / "-work"
    project.mkdir(parents=True)
    first = _assistant("a", "2026-12-01T23:59:59Z", "opus", (10, 3, 100, 7))
    last = _assistant("b", "2026-12-02T00:00:01Z", "opus", (10, 8, 100, 7))
    last["message"]["id"] = first["message"]["id"]
    _write(project, "session", [first, last])
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))

    filters = StatsFilters(cutoff=datetime(2026, 12, 1, tzinfo=UTC), group_by=group_by)
    stats = await provider.get_session_stats(filters)
    assert list(stats) == [key]
    assert stats[key]["messages"] == 1
    usage = stats[key]["usage"]
    assert (usage.input_tokens, usage.output_tokens) == (117, 8)
    assert (usage.cache_read_tokens, usage.cache_write_tokens) == (100, 7)


async def test_session_keeps_blocks_but_counts_usage_once(tmp_path: Path) -> None:
    project = tmp_path / "projects" / "-work"
    project.mkdir(parents=True)
    first = _assistant("a", "2026-12-01T10:00:01Z", "opus", (10, 3, 100, 7))
    other = _assistant("b", "2026-12-01T10:00:02Z", "opus", (1, 1, 0, 0))
    last = _assistant("c", "2026-12-01T10:00:03Z", "opus", (10, 8, 100, 7))
    last["message"]["id"] = first["message"]["id"]
    _write(project, "session", [dict(e, sessionId="session") for e in (first, other, last)])
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))

    (session,) = await provider.get_sessions(QueryFilters())
    assert [m.message_id for m in session["messages"]] == ["a", "b", "c"]
    usage = session["token_usage"]
    assert usage is not None
    assert (usage.input_tokens, usage.output_tokens) == (118, 9)


async def test_stats_keep_unidentified_entries_and_separate_files(tmp_path: Path) -> None:
    project = tmp_path / "projects" / "-work"
    project.mkdir(parents=True)
    block = _assistant("a", "2026-12-01T10:00:00Z", "opus", (1, 2, 0, 0))
    no_id = _assistant("b", "2026-12-01T10:00:01Z", "opus", (1, 2, 0, 0))
    del no_id["message"]["id"]
    _write(project, "one", [block, no_id, no_id])
    partial = _assistant("c", "2026-12-01T10:00:02Z", "opus", (1, 0, 0, 0))
    partial["message"]["usage"] = {"input_tokens": 1, "output_tokens": None}
    _write(project, "two", [block, partial])
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))

    filters = StatsFilters(cutoff=datetime(2026, 12, 1, tzinfo=UTC), group_by="agent")
    stats = await provider.get_session_stats(filters)
    assert stats["claude"]["messages"] == 5
    assert stats["claude"]["usage"].input_tokens == 5
    assert stats["claude"]["usage"].output_tokens == 8


async def test_stats_cutoff(provider: ClaudeStorageProvider) -> None:
    # Microsecond and millisecond timestamps compare by their time, not their text.
    cutoff = datetime(2026, 12, 2, 11, 30, tzinfo=UTC)
    stats = await provider.get_session_stats(StatsFilters(cutoff=cutoff, group_by="day"))
    assert {k: v["messages"] for k, v in stats.items()} == {"2026-12-02": 1, "2026-12-03": 1}
    later = await provider.get_session_stats(
        StatsFilters(cutoff=datetime(2027, 1, 1, tzinfo=UTC), group_by="day")
    )
    assert later == {}


async def test_an_id_no_transcript_can_have_finds_nothing(provider: ClaudeStorageProvider) -> None:
    found = await provider.get_message("a4")
    assert found is not None
    assert found.session_id == "session-b"
    for message_id in ("no-such-id", "a\nb", ""):
        assert await provider.get_message(message_id) is None


async def test_times_without_a_zone_are_local(provider: ClaudeStorageProvider) -> None:
    old, future = datetime(2000, 1, 1), datetime(2100, 1, 1)
    assert await provider.get_session_stats(StatsFilters(cutoff=old, group_by="day"))
    assert not await provider.get_session_stats(StatsFilters(cutoff=future, group_by="day"))
    assert await provider.get_sessions(QueryFilters(since=old))
    assert not await provider.get_sessions(QueryFilters(since=future))


async def test_a_transcript_that_cant_be_read_is_logged(
    provider: ClaudeStorageProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentpool_storage.claude_provider import provider as module

    logged: list[str] = []
    monkeypatch.setattr(module.logger, "warning", lambda event, **_: logged.append(event))
    path = provider._find_session_path("session-a")
    assert path is not None
    (path.parent / "broken.jsonl").mkdir()  # Can't be read, whoever runs the tests
    assert {s["id"] for s in await provider.get_sessions(QueryFilters())} >= {"session-a"}
    assert logged.count("Could not read Claude transcript") == 1
    assert "Skipped broken lines" in logged  # In session-a
    monkeypatch.setattr(provider, "_find_session_path", lambda _: path.with_name("gone.jsonl"))
    assert await provider.get_session_messages("gone") == []
    assert logged.count("Could not read Claude transcript") == 2
