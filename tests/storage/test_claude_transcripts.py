"""Transcripts agentpool writes are ones Claude Code reads, and it reads them like the CLI."""

import asyncio
from collections.abc import AsyncIterator  # noqa: TC003
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from clawd_code_sdk import get_session_info, get_session_messages
from clawd_code_sdk.storage.chain import resolve_chain
from clawd_code_sdk.storage.helpers import read_session
from pydantic_ai import (
    BinaryContent,
    ModelRequest,
    ModelResponse,
    RequestUsage,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
import pytest

from agentpool import AgentPool, AgentsManifest
from agentpool.messaging import ChatMessage
from agentpool.messaging.compaction import CompactionPipeline, KeepLastMessages
from agentpool_config.session import SessionQuery
from agentpool_config.storage import ClaudeStorageConfig
from agentpool_storage.claude_provider import ClaudeStorageProvider
from agentpool_storage.claude_provider.transcript import append_message, last_message_entry
from agentpool_storage.models import QueryFilters


if TYPE_CHECKING:
    from pydantic_ai import ModelMessage


SESSION = "11111111-2222-4333-8444-555555555555"
START = datetime(2026, 12, 1, 10, tzinfo=UTC)

PROMPT_KEYS = {"parentUuid", "isSidechain", "type", "message", "uuid", "timestamp"} | {
    *("userType", "entrypoint", "cwd", "sessionId", "version", "gitBranch"),
}
"""What every line Claude Code writes for a prompt has (it adds more, all optional)."""
API_KEYS = {"model", "id", "type", "role", "content", "stop_reason", "stop_sequence", "usage"}


def _line(kind: str, uuid: str, parent: str | None, content: Any, minute: int) -> dict[str, Any]:
    """A line as the CLI writes it."""
    message: dict[str, Any] = {"role": kind, "content": content}
    if kind == "assistant":
        usage = {"input_tokens": 1, "output_tokens": 1, "service_tier": "standard"}
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
        message |= {"model": "claude-opus-5-5", "id": f"msg_{uuid}", "type": "message"}
        message |= {"content": blocks, "stop_reason": None, "stop_sequence": None, "usage": usage}
    timestamp = (START + timedelta(minutes=minute)).isoformat().replace("+00:00", ".000Z")
    return {
        "parentUuid": parent,
        "isSidechain": False,
        "userType": "external",
        "cwd": "/home/me/app",
        "sessionId": SESSION,
        "version": "3.0.0",
        "gitBranch": "main",
        "type": kind,
        "message": message,
        "uuid": uuid,
        "timestamp": timestamp,
        "entrypoint": "cli",
    }


def _write(home: Path, lines: list[dict[str, Any]], *, project: str = "-home-me-app") -> Path:
    path = home / "projects" / project / f"{SESSION}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(line, separators=(",", ":")) + "\n" for line in lines)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _pool(home: Path, seen: list[list[ModelMessage]] | None = None) -> AgentPool[None]:
    config = {
        "agents": {"main": {"type": "native", "model": "test"}},
        "storage": {"providers": [{"type": "claude", "path": str(home)}]},
    }
    pool = AgentPool(AgentsManifest.model_validate(config))

    def add(a: int, b: int) -> int:
        """Add."""
        return a + b

    async def model(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        if seen is not None:
            seen.append(list(messages))
        last = messages[-1].parts[-1]
        if isinstance(last, UserPromptPart) and "add" in str(last.content):
            for index in range(2):
                args = json.dumps({"a": index, "b": 1})
                call = DeltaToolCall(
                    name="add", json_args=args, tool_call_id=f"functions.add:{index}"
                )
                yield {index: call}
        else:
            yield "an answer"

    agent = pool.get_agent("main")
    agent._model = FunctionModel(stream_function=model)
    agent.tools.register_tool(add)
    return pool


def _said(messages: list[ModelMessage]) -> list[Any]:
    said: list[Any] = []
    for part in (part for message in messages for part in message.parts):
        match part:
            case UserPromptPart(content=content):
                said.append(content if isinstance(content, str) else "".join(map(str, content)))
            case TextPart(content=content):
                said.append(content)
            case ToolCallPart():
                said.append((part.tool_name, part.args_as_dict(), part.tool_call_id))
            case ToolReturnPart():
                said.append((part.tool_name, part.content, part.tool_call_id))
    return said


CONVERSATION = [
    "please add",
    ("add", {"a": 0, "b": 1}, "functions_add_0"),
    ("add", {"a": 1, "b": 1}, "functions_add_1"),
    ("add", "1", "functions_add_0"),
    ("add", "2", "functions_add_1"),
    "an answer",
]


async def test_a_turn_is_written_with_prompt_and_tool_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Continued after a restart, and in the project of the working directory."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    async with _pool(tmp_path / "claude") as pool:
        session = await pool.sessions.open(SESSION, "main")
        answer = await pool.get_agent("main").run("please add", session=session)
        await pool.get_agent("main").run("thanks", session=session)
    [path] = (tmp_path / "claude").rglob("*.jsonl")
    lines = _read(path)
    kinds = ["user", "assistant", "assistant", "user", "user", "assistant", "user", "assistant"]
    assert [line["type"] for line in lines] == kinds
    prompt, call, other_call, result, other_result, final, *_ = lines
    # The chain, as in Claude Code's own transcripts of parallel calls
    assert prompt["parentUuid"] is None
    assert call["parentUuid"] == prompt["uuid"]
    assert other_call["parentUuid"] == call["uuid"]
    assert result["parentUuid"] == result["sourceToolAssistantUUID"] == call["uuid"]
    assert other_result["parentUuid"] == other_call["uuid"]
    assert final["parentUuid"] == other_result["uuid"]
    assert final["uuid"] == answer.message_id
    for line in lines:
        assert line.keys() >= PROMPT_KEYS
        assert UUID(line["uuid"])
        assert line["cwd"] == str(Path.cwd().resolve())
        assert line["sessionId"] == path.stem == SESSION
        assert line["timestamp"].endswith("Z")
        if line["type"] == "assistant":
            assert line["message"].keys() >= API_KEYS
            [_one_block] = line["message"]["content"]
    assert [line["timestamp"] for line in lines] == sorted(line["timestamp"] for line in lines)
    assert call["message"]["id"] == other_call["message"]["id"] != final["message"]["id"]
    assert [m["message"]["stop_reason"] for m in (call, final)] == ["tool_use", "end_turn"]
    assert prompt["message"] == {"role": "user", "content": "please add"}
    assert result["message"]["content"] == [
        {"type": "tool_result", "tool_use_id": "functions_add_0", "content": "1"}
    ]

    # What the SDK's functions for the CLI's sessions make of it
    info = get_session_info(SESSION)
    assert info is not None
    assert info.first_prompt == "please add"
    assert [m.type for m in get_session_messages(SESSION)] == kinds
    assert len(resolve_chain(read_session(path))) == len(kinds)

    seen: list[list[ModelMessage]] = []
    async with _pool(tmp_path / "claude", seen) as pool:
        session = await pool.sessions.open(SESSION, "main")
        await pool.get_agent("main").run("again", session=session)
    assert _said(seen[0]) == [*CONVERSATION, "thanks", "an answer", "again"]


async def test_a_session_of_claude_code_continues_in_its_file(tmp_path: Path) -> None:
    system = {
        **_line("user", "s1", "a2", "", 3),
        "type": "system",
        "subtype": "turn_duration",
        "durationMs": 5,
    }
    del system["message"]
    lines = [
        _line("user", "a1", None, "first question", 1),
        _line("assistant", "a2", "a1", "first answer", 2),
        system,
        {"type": "custom-title", "sessionId": SESSION, "customTitle": "Mine"},
    ]
    path = _write(tmp_path, lines)
    before = path.read_bytes()
    async with _pool(tmp_path) as pool:
        session = await pool.sessions.open(SESSION, "main")
        await pool.get_agent("main").run("second question", session=session)
    assert list(tmp_path.rglob("*.jsonl")) == [path]
    assert path.read_bytes().startswith(before)  # Nothing in the file changed
    prompt, answer = _read(path)[len(lines) :]
    assert (prompt["parentUuid"], answer["parentUuid"]) == ("a2", prompt["uuid"])
    assert (prompt["cwd"], prompt["gitBranch"]) == ("/home/me/app", "main")
    async with _pool(tmp_path) as pool:
        session = await pool.sessions.open(SESSION, "main")
        said = [m.content for m in session.history.get_history()]
    assert said == ["first question", "first answer", "second question", "an answer"]


def _exchange(*messages: ModelRequest | ModelResponse, **kwargs: Any) -> ChatMessage[str]:
    values = {"content": "done", "role": "assistant", "session_id": SESSION, **kwargs}
    return ChatMessage[str](messages=list(messages), **values)


async def test_what_claudes_api_would_refuse_is_left_out(tmp_path: Path) -> None:
    """Another provider's thinking and call IDs, empty texts, and times before the prompt's."""
    image = BinaryContent(b"\x89PNG", media_type="image/png")
    prompt = ["Look", image, BinaryContent(b"%PDF", media_type="application/pdf"), " "]
    request = ModelRequest(parts=[UserPromptPart(prompt)], timestamp=START)
    early = START - timedelta(seconds=30)  # A provider's clock
    first = ModelResponse(
        parts=[
            ThinkingPart("secret", signature="abc", provider_name="openai"),
            ThinkingPart("mine", signature="def", provider_name="anthropic"),
            TextPart(""),
            ToolCallPart("shot", {}, tool_call_id="call:1|x"),
        ],
        usage=RequestUsage(input_tokens=11, cache_read_tokens=10, output_tokens=5),
        model_name="m",
        timestamp=early,
    )
    result = ToolReturnPart("shot", ["taken", image], tool_call_id="call:1|x", outcome="failed")
    last = ModelResponse(parts=[TextPart("done")], timestamp=early, finish_reason="length")
    message = _exchange(request, first, ModelRequest(parts=[result], timestamp=early), last)
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    await provider.log_message(message=message)
    [path] = tmp_path.rglob("*.jsonl")
    asked, thinking, call, returned, final = _read(path)
    assert [b["type"] for b in asked["message"]["content"]] == ["text", "image", "document"]
    [thought] = thinking["message"]["content"]
    assert (thought["thinking"], thought["signature"]) == ("mine", "def")
    [use] = call["message"]["content"]
    [answer] = returned["message"]["content"]
    assert use["id"] == answer["tool_use_id"] == "call_1_x"
    assert answer["is_error"]
    assert [item["type"] for item in answer["content"]] == ["text", "image"]
    assert thinking["message"]["usage"] == call["message"]["usage"]
    assert call["message"]["usage"]["input_tokens"] == 1
    assert final["message"]["stop_reason"] == "max_tokens"
    assert {line["timestamp"] for line in (thinking, final)} == {asked["timestamp"]}
    [loaded] = await provider.get_sessions(QueryFilters())
    assert loaded["token_usage"].input_tokens == 11  # Once, not per block


async def test_answers_of_the_cli_itself_are_not_written_twice(tmp_path: Path) -> None:
    path = _write(tmp_path, [_line("user", "a1", None, "hi", 1)])
    before = path.read_bytes()
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    response = ModelResponse(parts=[TextPart("done")])
    await provider.log_message(message=_exchange(response, metadata={"sdk_session_id": SESSION}))
    assert path.read_bytes() == before


async def test_answers_of_another_backend_are_written(tmp_path: Path) -> None:
    """A Codex agent that goes on with a session of the CLI names its own thread."""
    path = _write(tmp_path, [_line("user", "a1", None, "hi", 1)])
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    response = ModelResponse(parts=[TextPart("done")])
    metadata = {"sdk_session_id": "a-codex-thread", "sdk_position": "turn-1"}
    await provider.log_message(message=_exchange(response, metadata=metadata))
    assert [line["parentUuid"] for line in _read(path)] == [None, "a1"]


def test_writers_at_the_same_time_write_whole_lines_in_one_chain(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"

    def write(number: int) -> None:
        request = ModelRequest(parts=[UserPromptPart(f"{number}" * 5000)], timestamp=START)
        response = ModelResponse(parts=[TextPart(f"answer {number}")], timestamp=START)
        append_message(path, _exchange(request, response), "s", cwd="/work")

    with ThreadPoolExecutor(8) as threads:
        list(threads.map(write, range(20)))
    lines = _read(path)
    parents = [None, *(line["uuid"] for line in lines)]
    assert [line["parentUuid"] for line in lines] == parents[:-1]


@pytest.mark.parametrize("half", [b'{"type":"user","uuid":"x","mess', b'{"type":"user"'])
def test_a_line_cut_off_stays_apart(tmp_path: Path, half: bytes) -> None:
    path = _write(tmp_path, [_line("user", "a1", None, "hi", 1)])
    with path.open("ab") as file:
        file.write(half)
    append_message(path, _exchange(ModelResponse(parts=[TextPart("x")])), SESSION, cwd="/work")
    first, broken, new = path.read_bytes().splitlines()
    assert broken == half
    assert json.loads(new)["parentUuid"] == json.loads(first)["uuid"] == "a1"


def test_the_last_message_is_found_from_the_end(tmp_path: Path) -> None:
    filler = {"type": "attachment", "uuid": "x", "parentUuid": "a1", "text": 'é"user"' * 30_000}
    side = {**_line("assistant", "side", "a1", "sub", 2), "isSidechain": True}
    path = _write(tmp_path, [_line("user", "a1", None, "é" * 90_000, 1), side, filler, filler])
    last = last_message_entry(path)
    assert last is not None
    assert last["uuid"] == "a1"
    assert last["message"]["content"] == "é" * 90_000
    assert last_message_entry(tmp_path / "missing.jsonl") is None
    (tmp_path / "empty.jsonl").touch()
    assert last_message_entry(tmp_path / "empty.jsonl") is None


async def test_answers_agentpool_wrote_to_a_second_file(tmp_path: Path) -> None:
    """Earlier versions did so: the session's own file is the one that counts."""
    old = _line("assistant", "old", "gone", "an old answer", 9) | {"version": "agentpool"}
    del old["entrypoint"]
    misplaced = _write(tmp_path, [old], project="-tmp")
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    assert [m.content for m in await provider.get_session_messages(SESSION)] == ["an old answer"]
    path = _write(tmp_path, [_line("user", "a1", None, "hi", 1)])
    assert [m.content for m in await provider.get_session_messages(SESSION)] == ["hi"]
    # A session with such lines is shown whole: they have no chain to follow
    misplaced.unlink()
    _write(tmp_path, [_line("user", "a1", None, "hi", 1), old, _line("user", "b", "old", "yo", 10)])
    said = [m.content for m in await provider.get_session_messages(SESSION)]
    assert said == ["hi", "an old answer", "yo"]
    assert path.exists()


# --- Reading: rewound prompts, compactions, limits ------------------------------------------


REWOUND = [
    _line("user", "a1", None, "plan a trip", 1),
    _line("assistant", "a2", "a1", "Rome?", 2),
    _line("user", "b1", "a2", "book hotel A", 3),
    _line("assistant", "b2", "b1", "booked A", 4),
    {
        "type": "attachment",
        "uuid": "t1",
        "parentUuid": "a2",
        "sessionId": SESSION,
        "timestamp": "2026-12-01T10:05:00.000Z",
        "attachment": {"type": "date"},
    },
    _line("user", "c1", "t1", "book hotel B", 6),
    _line("assistant", "c2", "c1", "booked B", 7),
]


async def _contents(provider: ClaudeStorageProvider, query: SessionQuery) -> list[str]:
    return [message.content for message in await provider.filter_messages(query)]


async def test_what_a_compaction_kept_follows_the_summary(tmp_path: Path) -> None:
    """Claude Code keeps the last messages as they are, and has their IDs in the boundary."""
    boundary = {
        **_line("user", "s1", None, "", 5),
        "type": "system",
        "subtype": "compact_boundary",
        "logicalParentUuid": "b2",
        "compactMetadata": {
            "trigger": "auto",
            "preservedSegment": {"headUuid": "a2", "anchorUuid": "s2", "tailUuid": "b2"},
            "preservedMessages": {"anchorUuid": "s2", "uuids": ["a2", "b1", "b2"]},
        },
    }
    del boundary["message"]
    summary = _line("user", "s2", "s1", "Summary: a trip", 5) | {"isCompactSummary": True}
    lines = [*REWOUND[:4], boundary, summary, _line("user", "s3", "s2", "Go on", 6)]
    _write(tmp_path, lines)
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    expected = ["Summary: a trip", "Rome?", "book hotel A", "booked A", "Go on"]
    assert [m.content for m in await provider.get_session_messages(SESSION)] == expected
    assert await _contents(provider, SessionQuery(name=SESSION)) == expected


async def test_undone_prompts_stay_undone(tmp_path: Path) -> None:
    _write(tmp_path, REWOUND)
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    expected = ["plan a trip", "Rome?", "book hotel B", "booked B"]
    assert [m.content for m in await provider.get_session_messages(SESSION)] == expected
    assert await _contents(provider, SessionQuery(name=SESSION)) == expected
    [session] = await provider.get_sessions(QueryFilters())
    assert [m.content for m in session["messages"]] == expected
    assert session["token_usage"].output_tokens == 3  # What was undone was still paid for


async def test_after_a_compaction_the_summary_starts_the_conversation(tmp_path: Path) -> None:
    boundary = {
        **_line("user", "s1", None, "", 5),
        "type": "system",
        "subtype": "compact_boundary",
        "logicalParentUuid": "a2",
    }
    del boundary["message"]
    summary = _line("user", "s2", "s1", "Summary: a trip to Rome", 5) | {"isCompactSummary": True}
    lines = [*REWOUND[:2], boundary, summary, _line("assistant", "s3", "s2", "Go on?", 6)]
    _write(tmp_path, lines)
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    said = [m.content for m in await provider.get_session_messages(SESSION)]
    assert said == ["Summary: a trip to Rome", "Go on?"]


async def _loaded(home: Path, session_id: str = SESSION) -> list[str]:
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(home)))
    return [message.content for message in await provider.get_session_messages(session_id)]


async def test_a_rewound_conversation_replaces_the_one_of_the_cli(tmp_path: Path) -> None:
    """Its lines stay, but neither agentpool nor the CLI goes on from them."""
    path = _write(tmp_path, REWOUND[:4])
    before = path.read_bytes()
    async with _pool(tmp_path) as pool:
        session = await pool.sessions.open(SESSION, "main")
        agent = pool.get_agent("main")
        await agent.rewind_session("a2", session=session)
        assert await _loaded(tmp_path) == ["plan a trip", "Rome?"]
        await agent.run("book hotel B", session=session)
    expected = ["plan a trip", "Rome?", "book hotel B", "an answer"]
    assert await _loaded(tmp_path) == expected
    assert path.read_bytes().startswith(before)
    lines = _read(path)
    assert len({line["uuid"] for line in lines}) == len(lines)
    thread = resolve_chain(read_session(path))
    assert [entry.type for entry in thread] == ["system", *["user", "assistant"] * 2]


async def test_a_compacted_conversation_is_not_stored_twice(tmp_path: Path) -> None:
    async with _pool(tmp_path) as pool:
        session = await pool.sessions.open(SESSION, "main")
        agent = pool.get_agent("main")
        await agent.run("please add", session=session)
        await agent.run("thanks", session=session)
        pipeline = CompactionPipeline(steps=[KeepLastMessages(count=2)])
        await agent.compact(pipeline, session=session)
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    stored = await provider.get_session_messages(SESSION)
    said = _said([message for entry in stored for message in entry.messages])
    assert said[-2:] == ["thanks", "an answer"]
    assert said.count("thanks") == 1
    [path] = tmp_path.rglob("*.jsonl")
    assert len(resolve_chain(read_session(path))) == len(stored) + 1


async def test_a_response_that_is_stored_again_gets_another_id(tmp_path: Path) -> None:
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    parts = [TextPart("one"), TextPart("two")]
    response = ModelResponse(parts=parts, provider_response_id="msg_1", timestamp=START)
    message = _exchange(ModelRequest(parts=[UserPromptPart("hi")], timestamp=START), response)
    await provider.log_message(message=message)
    await provider.delete_session_messages(SESSION)
    await provider.log_message(message=message)
    [path] = tmp_path.rglob("*.jsonl")
    assert [entry.type for entry in resolve_chain(read_session(path))] == [
        *("system", "user", "assistant", "assistant")
    ]
    assert await _loaded(tmp_path) == ["hi", "one", "two"]


async def test_a_cleared_conversation_is_empty(tmp_path: Path) -> None:
    path = _write(tmp_path, REWOUND)
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    for _ in range(2):
        assert await provider.delete_session_messages(SESSION) == 0
    assert len(_read(path)) == len(REWOUND) + 1
    assert await _loaded(tmp_path) == []
    assert await provider.delete_session_messages("missing") == 0


async def test_a_thread_that_cannot_be_followed_is_shown_whole(tmp_path: Path) -> None:
    lines = [
        REWOUND[0],
        _line("assistant", "x", "gone", "Rome?", 2),
        REWOUND[2] | {"parentUuid": "x"},
    ]
    _write(tmp_path, lines)
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    said = [m.content for m in await provider.get_session_messages(SESSION)]
    assert said == ["plan a trip", "Rome?", "book hotel A"]


def _use(uuid: str, parent: str, minute: int) -> dict[str, Any]:
    block = {"type": "tool_use", "id": f"toolu_{uuid}", "name": "Read", "input": {}}
    line = _line("assistant", uuid, parent, [block], minute)
    line["message"]["id"] = "msg_parallel"
    return line


def _result(uuid: str, call: str, minute: int) -> dict[str, Any]:
    block = {"type": "tool_result", "tool_use_id": f"toolu_{call}", "content": uuid}
    return _line("user", uuid, call, [block], minute)


@pytest.mark.parametrize(
    ("limit", "expected"),
    [
        (None, ["q", "u1", "u2", "r1", "r2", "done"]),
        (5, ["u1", "u2", "r1", "r2", "done"]),
        (4, ["done"]),  # The results of both calls came after the first call was cut off
        (1, ["done"]),
    ],
)
async def test_a_limit_gives_the_newest_messages(
    tmp_path: Path, limit: int | None, expected: list[str]
) -> None:
    """And never the result of a tool call without the call."""
    _write(
        tmp_path,
        [
            *(_line("user", "q", None, "q", 1), _use("u1", "q", 2), _use("u2", "u1", 3)),
            *(_result("r1", "u1", 4), _result("r2", "u2", 5)),
            _line("assistant", "done", "r1", "done", 6),
        ],
    )
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    found = await provider.filter_messages(SessionQuery(name=SESSION, limit=limit))
    assert [m.message_id for m in found] == expected


async def test_answers_logged_at_the_same_time_keep_their_prompts(tmp_path: Path) -> None:
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    messages = [
        _exchange(
            ModelRequest(parts=[UserPromptPart(str(n))]), ModelResponse(parts=[TextPart("ok")])
        )
        for n in range(5)
    ]
    await asyncio.gather(*(provider.log_message(message=m) for m in messages))
    said = [m.content for m in await provider.get_session_messages(SESSION)]
    assert sorted(said[::2]) == ["0", "1", "2", "3", "4"]
    assert said[1::2] == ["ok"] * 5


async def test_a_forked_session_keeps_the_tool_results(tmp_path: Path) -> None:
    """Loaded messages have their tool results in a user message without text."""
    result = _result("r1", "u1", 3)
    result["message"]["content"][0]["is_error"] = True
    lines = [_line("user", "q", None, "q", 1), _use("u1", "q", 2), result]
    path = _write(tmp_path, [*lines, _line("assistant", "done", "r1", "done", 4)])
    async with _pool(tmp_path) as pool:
        session = await pool.sessions.open(SESSION, "main")
        fork = await pool.get_agent("main").fork_session(session=session)
    [copy] = tmp_path.rglob(f"{fork.session_id}.jsonl")
    assert [line["type"] for line in _read(copy)] == [line["type"] for line in _read(path)]
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    messages = await provider.get_session_messages(fork.session_id)
    [returned] = messages[2].messages[0].parts
    assert isinstance(returned, ToolReturnPart)
    assert (returned.content, returned.outcome) == ("r1", "failed")


def test_a_last_line_with_half_an_emoji_is_continued(tmp_path: Path) -> None:
    """The CLI cuts texts between the halves and writes one half as an escape."""
    path = _write(tmp_path, [_line("user", "a1", None, "hi", 1), _line("user", "a2", "a1", "x", 2)])
    path.write_bytes(path.read_bytes().replace(b'"content":"x"', b'"content":"x\\ud83d"'))
    last = last_message_entry(path)
    assert last is not None
    assert last["uuid"] == "a2"


async def test_of_copies_in_two_projects_the_one_used_last_goes_on(tmp_path: Path) -> None:
    projects = ["-a", "-b", "-c"]
    paths = [
        _write(tmp_path, [_line("user", "a1", None, "hi", 1)], project=project)
        for project in [*projects, "-tmp"]
    ]
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    for used_last in range(3):
        for index, path in enumerate(paths):  # Earlier versions of agentpool wrote to -tmp
            time = 2 if index == used_last else 3 if index == len(projects) else 1
            os.utime(path, (time, time))
        await provider.log_message(message=_exchange(ModelResponse(parts=[TextPart("x")])))
        lines = [len(_read(path)) for path in paths]
        assert lines == [2 if index <= used_last else 1 for index in range(4)]


async def test_call_ids_that_every_turn_repeats(tmp_path: Path) -> None:
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    for tools in (("read", "write"), ("grep", "edit")):
        calls = [ToolCallPart(tool, {}, tool_call_id=f"call_{i}") for i, tool in enumerate(tools)]
        results = [ToolReturnPart(c.tool_name, c.tool_name, c.tool_call_id) for c in calls]
        exchange = [
            ModelRequest(parts=[UserPromptPart("go")]),
            ModelResponse(parts=calls),
            ModelRequest(parts=results),
            ModelResponse(parts=[TextPart("done")]),
        ]
        await provider.log_message(message=_exchange(*exchange))
    parts = [
        part
        for message in await provider.get_session_messages(SESSION)
        for model_message in message.messages
        for part in model_message.parts
    ]
    called = {part.tool_call_id: part.tool_name for part in parts if isinstance(part, ToolCallPart)}
    returned = {p.tool_call_id: p.tool_name for p in parts if isinstance(p, ToolReturnPart)}
    assert called == returned
    assert sorted(called.values()) == ["edit", "grep", "read", "write"]


async def test_a_limit_for_the_users_messages_only(tmp_path: Path) -> None:
    """Tool results count as the user's, but their calls aren't in the result anyway."""
    _write(tmp_path, [_line("user", "q", None, "q", 1), _use("u1", "q", 2), _result("r1", "u1", 3)])
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    for limit, expected in ((1, ["r1"]), (2, ["q", "r1"])):
        query = SessionQuery(name=SESSION, roles={"user"}, limit=limit)
        assert [m.message_id for m in await provider.filter_messages(query)] == expected


async def test_a_claude_code_agents_turns_get_no_second_transcript(tmp_path: Path) -> None:
    """The session has an ID of agentpool's, and the CLI writes its transcript under its own."""
    path = _write(tmp_path, [_line("user", "a1", None, "hi", 1)])
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    response = ModelResponse(parts=[TextPart("done")])
    for sdk_id in (SESSION, "of-another-backend"):
        message = _exchange(response, session_id="ses_1", metadata={"sdk_session_id": sdk_id})
        await provider.log_message(message=message)
        expected = 1 if sdk_id == SESSION else 2
        assert len(list(tmp_path.rglob("*.jsonl"))) == expected
    assert len(_read(path)) == 1
