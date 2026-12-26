"""The Antigravity provider reads Antigravity's index and transcripts (synthetic app data)."""

from datetime import UTC, datetime
import sqlite3
from typing import TYPE_CHECKING, Any
from urllib.request import url2pathname

import anyenv
from pydantic_ai import (
    ImageUrl,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    TextPart,
    ThinkingPart,
    UserPromptPart,
)
import pytest

from agentpool.messaging import ChatMessage
from agentpool.models.manifest import AgentsManifest
from agentpool_config.session import SessionQuery
from agentpool_config.storage import AntigravityStorageConfig
from agentpool_storage.antigravity_provider import (
    AntigravityStorageProvider,
    store as store_module,
    transcript as transcript_module,
)
from agentpool_storage.antigravity_provider.transcript import (
    steps_to_chat_messages,
    transcripts_containing,
    user_request,
)
from agentpool_storage.models import QueryFilters, StatsFilters


if TYPE_CHECKING:
    from pathlib import Path


def _folder(path: str) -> str:
    """A folder as the provider gives it: in the platform's spelling (backslashes on Windows)."""
    return url2pathname(path)


MAIN = "11111111-1111-4111-8111-111111111111"
OTHER = "22222222-2222-4222-8222-222222222222"
CHILD = "33333333-3333-4333-8333-333333333333"
EMPTY = "44444444-4444-4444-8444-444444444444"
SDK = "5555555555555555aaaaaaaaaaaaaaaa"

COLUMNS = (
    "conversation_id",
    "title",
    "preview",
    "step_count",
    "last_modified_time",
    "workspace_uris",
    "status",
    "source",
    "project_id",
    "agent_name",
    "parent_conversation_id",
    "nesting_depth",
    "last_user_input_time",
)


def _index(root: Path, rows: list[dict[str, Any]], columns: tuple[str, ...] = COLUMNS) -> None:
    """Write an index like Antigravity's (the columns the provider reads, as text/integer)."""
    root.mkdir(parents=True, exist_ok=True)
    defaults: dict[str, Any] = {
        "title": "",
        "preview": "",
        "step_count": 0,
        "last_modified_time": "2026-12-01 00:00:00+00:00",
        "workspace_uris": "",
        "status": "CASCADE_RUN_STATUS_IDLE",
        "source": "",
        "project_id": "",
        "agent_name": "",
        "parent_conversation_id": "",
        "nesting_depth": 0,
        "last_user_input_time": "0001-01-01 00:00:00+00:00",
    }
    with sqlite3.connect(root / "conversation_summaries.db") as conn:
        conn.execute(f"CREATE TABLE conversation_summaries ({', '.join(columns)})")
        marks = ", ".join("?" for _ in columns)
        for row in rows:
            values = [(defaults | row)[column] for column in columns]
            conn.execute(f"INSERT INTO conversation_summaries VALUES ({marks})", values)
    conn.close()


def _transcript(
    root: Path,
    conversation_id: str,
    steps: list[dict[str, Any] | str],
    *,
    compact: list[dict[str, Any] | str] | None = None,
) -> Path:
    """Write both transcripts (and the chunk copies the harness keeps next to them)."""
    logs = root / "brain" / conversation_id / ".system_generated" / "logs"
    (logs / "chunks" / "transcript").mkdir(parents=True, exist_ok=True)

    def lines(entries: list[dict[str, Any] | str]) -> str:
        return "".join((e if isinstance(e, str) else anyenv.dump_json(e)) + "\n" for e in entries)

    (logs / "transcript_full.jsonl").write_text(lines(steps))
    (logs / "transcript.jsonl").write_text(lines(compact if compact is not None else steps))
    (logs / "chunks" / "transcript" / "00000000.jsonl").write_text(lines(steps))
    return logs


def _step(index: int, at: str, kind: str, source: str, **extra: Any) -> dict[str, Any]:
    step = {"step_index": index, "source": source, "type": kind, "status": "DONE", "created_at": at}
    return step | extra


def _user(index: int, at: str, text: str, **extra: Any) -> dict[str, Any]:
    content = (
        f"<USER_REQUEST>\n{text}\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\n"
        f"The current local time is: {at}.\n</ADDITIONAL_METADATA>"
    )
    return _step(index, at, "USER_INPUT", "USER_EXPLICIT", content=content, **extra)


def _planner(
    index: int,
    at: str,
    *,
    model: str = "gemini-test-high",
    tokens: tuple[int, int, int] = (10, 0, 5),
    **extra: Any,
) -> dict[str, Any]:
    usage = {"input_tokens": tokens[0], "cache_read_tokens": tokens[1], "output_tokens": tokens[2]}
    return _step(index, at, "PLANNER_RESPONSE", "MODEL", model=model, **usage, **extra)


def _result(index: int, at: str, content: str, **extra: Any) -> dict[str, Any]:
    return _step(index, at, "GENERIC", "MODEL", content=content, **extra)


MAIN_STEPS: list[dict[str, Any] | str] = [
    _user(0, "2026-12-01T10:00:00Z", "list the files\nand count them"),
    _planner(
        1,
        "2026-12-01T10:00:01Z",
        thinking="needs a listing",
        tokens=(100, 0, 20),
        tool_calls=[
            {"name": "run_command", "args": {"CommandLine": "ls"}},
            {"name": "read_file", "args": {"Path": "/work/app/a.txt"}},
        ],
    ),
    _result(2, "2026-12-01T10:00:02Z", "a.txt\nb.txt", exit_code=0),
    _result(3, "2026-12-01T10:00:02Z", "alpha " * 400),
    _planner(4, "2026-12-01T10:00:05Z", tokens=(30, 120, 8), content="Two files."),
    _step(
        5,
        "2026-12-01T10:05:00Z",
        "SYSTEM_MESSAGE",
        "SYSTEM",
        content="<SYSTEM_MESSAGE>\nbackground task done\n</SYSTEM_MESSAGE>",
    ),
    _planner(
        6, "2026-12-02T08:00:00Z", model="gemini-test-low", tokens=(7, 0, 2), content="Noted."
    ),
]


@pytest.fixture
def app(tmp_path: Path) -> Path:
    """A desktop app directory: two conversations, a subagent's and one without steps."""
    root = tmp_path / "antigravity"
    _index(
        root,
        [
            {
                "conversation_id": MAIN,
                "title": "Count the files",
                "preview": "list the files and count them",
                "step_count": 7,
                "last_modified_time": "2026-12-02 08:00:01.123456789+00:00",
                "workspace_uris": '["file:///work/app","file:///work/lib%20two"]',
            },
            {
                "conversation_id": OTHER,
                "preview": "explain the parser\nin detail",
                "step_count": 2,
                "last_modified_time": "2026-12-03 09:00:00+00:00",
                "workspace_uris": '["file:///work/other"]',
            },
            {
                "conversation_id": CHILD,
                "step_count": 2,
                "last_modified_time": "2026-12-02 07:00:00+00:00",
                "workspace_uris": '["file:///work/app"]',
                "agent_name": "research",
                "parent_conversation_id": MAIN,
                "nesting_depth": 1,
            },
            {"conversation_id": EMPTY, "last_modified_time": "2026-11-30 00:00:00+00:00"},
        ],
    )
    compact = [*MAIN_STEPS]
    compact[3] = _result(3, "2026-12-01T10:00:02Z", "alpha …", truncated_fields=["content"])
    _transcript(root, MAIN, MAIN_STEPS, compact=compact)
    _transcript(
        root,
        OTHER,
        [
            _user(0, "2026-12-03T08:59:00Z", "explain the parser"),
            _planner(1, "2026-12-03T08:59:30Z", tokens=(50, 0, 40), content="It is a parser."),
        ],
    )
    _transcript(
        root,
        CHILD,
        [
            _step(0, "2026-12-02T06:59:00Z", "SYSTEM_MESSAGE", "SYSTEM", content="research it"),
            _planner(1, "2026-12-02T06:59:30Z", tokens=(1000, 0, 400), content="Researched."),
        ],
    )
    return root


def _provider(*roots: Path, **settings: Any) -> AntigravityStorageProvider:
    config = AntigravityStorageConfig(paths=[str(root) for root in roots], **settings)
    return AntigravityStorageProvider(config)


# --- Listing --------------------------------------------------------------------------


async def test_conversations_are_sessions_newest_first(app: Path) -> None:
    provider = _provider(app)
    sessions = await provider.list_sessions()
    assert [s.session_id for s in sessions] == [OTHER, MAIN, EMPTY]
    other, main, empty = sessions
    assert (main.agent_name, main.agent_type, main.sdk_session_id) == (
        "antigravity",
        "antigravity",
        MAIN,
    )
    assert main.cwd == _folder("/work/app")
    assert main.title == "Count the files"
    assert main.metadata["workspaces"] == [_folder("/work/app"), _folder("/work/lib two")]
    assert (main.metadata["message_count"], main.metadata["step_count"]) == (5, 7)
    assert main.created_at == datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC)
    assert main.last_active == datetime(2026, 12, 2, 8, 0, 1, 123456, tzinfo=UTC)
    assert main.parent_id is None
    assert other.title == "explain the parser"  # No title: the first line of the first request
    assert (empty.cwd, empty.title, empty.metadata["message_count"]) == (None, None, 0)
    assert empty.created_at == empty.last_active == datetime(2026, 11, 30, tzinfo=UTC)
    assert await provider.list_session_ids() == [OTHER, MAIN, EMPTY]
    assert await provider.get_session_title(OTHER) == "explain the parser"
    assert await provider.get_session_title("unknown") is None


async def test_sessions_filter_by_folder_agent_and_limit(app: Path) -> None:
    provider = _provider(app, agent_name="agy")
    assert [s.session_id for s in await provider.list_sessions(cwd="/work/app")] == [MAIN]
    # Any workspace folder counts, however it is written
    assert [s.session_id for s in await provider.list_sessions(cwd="/work/lib two/")] == [MAIN]
    assert await provider.list_sessions(cwd="/work") == []
    assert [s.session_id for s in await provider.list_sessions(limit=1)] == [OTHER]
    assert [s.agent_name for s in await provider.list_sessions(agent_name="agy")] == ["agy"] * 3
    assert await provider.list_sessions(agent_name="antigravity") == []
    assert await provider.list_session_ids(agent_name="antigravity") == []


async def test_subagent_conversations_are_listed_on_request(app: Path) -> None:
    hidden = _provider(app)
    child = await hidden.load_session(CHILD)  # By id it is there either way
    assert child is not None
    assert (child.parent_id, child.metadata["subagent"]) == (MAIN, "research")
    assert [m.content for m in await hidden.get_session_messages(CHILD)] == [
        "research it",
        "Researched.",
    ]
    shown = _provider(app, include_subagents=True)
    sessions = await shown.list_sessions(cwd="/work/app")
    assert [(s.session_id, s.parent_id) for s in sessions] == [(MAIN, None), (CHILD, MAIN)]


async def test_a_conversation_in_two_indexes_is_listed_once(app: Path, tmp_path: Path) -> None:
    """The desktop app's index lists the CLI's conversations; the transcript is the CLI's."""
    cli = tmp_path / "antigravity-cli"
    cli_only = "66666666-6666-4666-8666-666666666666"
    shared = {"conversation_id": cli_only, "workspace_uris": '["file:///work/cli"]'}
    _index(cli, [shared | {"last_modified_time": "2026-12-04 00:00:00+00:00", "step_count": 2}])
    _transcript(
        cli,
        cli_only,
        [
            _user(0, "2026-12-03T23:59:00Z", "from the cli"),
            _planner(1, "2026-12-03T23:59:30Z", content="Hello CLI."),
        ],
    )
    with sqlite3.connect(app / "conversation_summaries.db") as conn:  # The app's copy is newer
        conn.execute(
            "INSERT INTO conversation_summaries (conversation_id, last_modified_time,"
            " workspace_uris, source)"
            " VALUES (?, '2026-12-05 00:00:00+00:00', '', 'CORTEX_TRAJECTORY_SOURCE_CLI')",
            (cli_only,),
        )
    conn.close()
    provider = _provider(app, cli, tmp_path / "missing")
    ids = await provider.list_session_ids()
    assert ids.count(cli_only) == 1
    assert sorted(ids) == sorted([cli_only, OTHER, MAIN, EMPTY])
    session = await provider.load_session(cli_only)
    assert session is not None
    # The row of the directory that has the transcript
    assert session.cwd == _folder("/work/cli")
    assert [m.content for m in await provider.get_session_messages(cli_only)] == [
        "from the cli",
        "Hello CLI.",
    ]
    # With the app's directory alone it is listed, without messages
    alone = _provider(app)
    assert cli_only in await alone.list_session_ids()
    assert await alone.get_session_messages(cli_only) == []


# --- Messages -------------------------------------------------------------------------


async def test_messages_come_from_the_full_transcript(app: Path) -> None:
    provider = _provider(app)
    messages = await provider.get_session_messages(MAIN)
    assert [(m.role, m.content) for m in messages] == [
        ("user", "list the files\nand count them"),
        ("assistant", "Two files."),
        ("user", "<SYSTEM_MESSAGE>\nbackground task done\n</SYSTEM_MESSAGE>"),
        ("assistant", "Noted."),
    ]
    user, answer, system, last = messages
    assert [m.message_id for m in messages] == [f"{MAIN}:{i}" for i in (0, 1, 5, 6)]
    assert [m.parent_id for m in messages] == [None, f"{MAIN}:0", f"{MAIN}:1", f"{MAIN}:5"]
    assert {m.session_id for m in messages} == {MAIN}
    assert (user.name, user.metadata, system.metadata) == (
        None,
        {},
        {"step_type": "SYSTEM_MESSAGE"},
    )
    assert user.timestamp == datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC)
    [request] = user.messages
    assert isinstance(request, ModelRequest)
    [prompt] = request.parts
    assert isinstance(prompt, UserPromptPart)
    assert prompt.content == "list the files\nand count them"

    assert (answer.name, answer.model_name) == ("antigravity", "gemini-test-high")
    assert answer.timestamp == datetime(2026, 12, 1, 10, 0, 1, tzinfo=UTC)
    first, second = answer.messages
    assert isinstance(first, ModelResponse)
    assert isinstance(second, ModelResponse)
    thinking, call_a, result_a, call_b, result_b = first.parts
    assert isinstance(thinking, ThinkingPart)
    assert thinking.content == "needs a listing"
    assert isinstance(call_a, NativeToolCallPart)
    assert isinstance(call_b, NativeToolCallPart)
    assert (call_a.tool_name, call_a.args) == ("run_command", {"CommandLine": "ls"})
    assert (call_b.tool_name, call_b.args) == ("read_file", {"Path": "/work/app/a.txt"})
    assert isinstance(result_a, NativeToolReturnPart)
    assert isinstance(result_b, NativeToolReturnPart)
    assert (result_a.tool_call_id, result_a.content) == (call_a.tool_call_id, "a.txt\nb.txt")
    assert result_b.tool_call_id == call_b.tool_call_id != call_a.tool_call_id
    assert result_b.content == "alpha " * 400  # Not the compact transcript's truncated one
    assert [type(part) for part in second.parts] == [TextPart]
    # Cached tokens count as input, as pydantic-ai has it
    assert (first.usage.input_tokens, first.usage.output_tokens) == (100, 20)
    assert (second.usage.input_tokens, second.usage.cache_read_tokens) == (150, 120)
    assert (answer.usage.input_tokens, answer.usage.output_tokens) == (250, 28)
    assert last.model_name == "gemini-test-low"


async def test_a_message_and_its_ancestry_by_id(app: Path) -> None:
    provider = _provider(app)
    message = await provider.get_message(f"{MAIN}:5")
    assert message is not None
    assert message.metadata == {"step_type": "SYSTEM_MESSAGE"}
    assert await provider.get_message(f"{MAIN}:2") is None  # A tool result is no message
    assert await provider.get_message("no-such-id") is None
    chain = await provider.get_message_ancestry(f"{MAIN}:5", session_id=MAIN)
    assert [m.message_id for m in chain] == [f"{MAIN}:0", f"{MAIN}:1", f"{MAIN}:5"]
    assert await provider.get_message_ancestry(f"{OTHER}:9") == []


def test_results_are_matched_to_calls_by_order() -> None:
    """No call ids in a transcript: unanswered calls stay open, extra results stay visible."""
    steps = [
        _planner(
            0,
            "2026-12-01T10:00:00Z",
            tool_calls=[{"name": "a", "args": {}}, {"name": "b", "args": "broken"}],
        ),
        _result(1, "2026-12-01T10:00:01Z", "result of a"),
        _planner(2, "2026-12-01T10:00:02Z", tool_calls=[{"name": "c", "args": {"x": 1}}]),
        _result(3, "2026-12-01T10:00:03Z", "", status="ERROR", error="file does not exist"),
        _result(4, "2026-12-01T10:00:04Z", "one more"),
        _step(5, "2026-12-01T10:00:05Z", "ERROR_MESSAGE", "SYSTEM", error="stream idle timeout"),
        _planner(6, "2026-12-01T10:00:06Z", status="ERROR", error="stream error", thinking="hm"),
    ]
    [message] = steps_to_chat_messages(steps, session_id="s", agent_name="agent")
    assert (message.role, message.content, message.finish_reason) == ("assistant", "", "error")
    assert message.message_id == "s:0"
    first, second, third = message.messages
    assert isinstance(first, ModelResponse)
    assert isinstance(second, ModelResponse)
    assert isinstance(third, ModelResponse)
    assert [
        (type(p), p.tool_name)
        for p in first.parts
        if isinstance(p, NativeToolCallPart | NativeToolReturnPart)
    ] == [
        (NativeToolCallPart, "a"),
        (NativeToolReturnPart, "a"),
        (NativeToolCallPart, "b"),  # Never answered
    ]
    assert len(first.parts) == 3
    call_b = first.parts[2]
    assert isinstance(call_b, NativeToolCallPart)
    assert call_b.args == {}
    call_c, result_c, extra_call, extra_result = second.parts
    assert isinstance(result_c, NativeToolReturnPart)
    assert isinstance(call_c, NativeToolCallPart)
    assert (result_c.tool_call_id, result_c.content) == (call_c.tool_call_id, "file does not exist")
    assert isinstance(extra_call, NativeToolCallPart)
    assert isinstance(extra_result, NativeToolReturnPart)
    assert (extra_call.tool_name, extra_result.content) == ("unknown", "one more")
    assert extra_call.tool_call_id == extra_result.tool_call_id
    assert [type(p) for p in third.parts] == [ThinkingPart]
    ids = [
        p.tool_call_id
        for r in (first, second)
        for p in r.parts
        if isinstance(p, NativeToolCallPart)
    ]
    assert len(ids) == len(set(ids))


def test_the_users_text_is_unwrapped_and_attachments_are_kept() -> None:
    assert user_request("<USER_REQUEST>\nhi\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nx") == "hi"
    quoted = (
        "<USER_REQUEST>\nwhat is\n</USER_REQUEST>\nfor?\n</USER_REQUEST>\n<ADDITIONAL_METADATA>"
    )
    assert user_request(quoted) == "what is\n</USER_REQUEST>\nfor?"
    assert user_request("<USER_REQUEST>\n\n</USER_REQUEST>") == ""
    assert user_request("plain text") == "plain text"
    assert user_request("<USER_REQUEST>\nnever closed") == "<USER_REQUEST>\nnever closed"
    media = [{"mime_type": "image/png", "uri": "file:///work/shot.png"}, {"uri": 5}]
    steps = [
        _user(0, "2026-12-01T10:00:00Z", "look at this", media=media),
        _step(
            1, "2026-12-01T10:00:01Z", "CHECKPOINT", "SYSTEM", content="# Summary", input_tokens=5
        ),
    ]
    user, checkpoint = steps_to_chat_messages(steps, session_id="s", agent_name="agent")
    [request] = user.messages
    assert isinstance(request, ModelRequest)
    [prompt] = request.parts
    assert isinstance(prompt, UserPromptPart)
    text, image = prompt.content
    assert text == user.content == "look at this"
    assert isinstance(image, ImageUrl)
    assert (image.url, image.media_type) == ("file:///work/shot.png", "image/png")
    assert (checkpoint.role, checkpoint.metadata) == ("user", {"step_type": "CHECKPOINT"})


async def test_a_transcript_being_written_is_read_up_to_its_last_whole_line(tmp_path: Path) -> None:
    root = tmp_path / "antigravity"
    _transcript(
        root,
        MAIN,
        [
            _user(0, "2026-12-01T10:00:00Z", "hello"),
            "",
            "[1, 2]",
            '{"step_index":1,"source":"MODEL","type":"PLANNER_RESPONSE","content":"cut o',
        ],
    )
    provider = _provider(root)
    assert [m.content for m in await provider.get_session_messages(MAIN)] == ["hello"]


# --- Queries, search and statistics ---------------------------------------------------


async def test_get_sessions_filters_and_searches(
    app: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _provider(app)
    conversations = await provider.get_sessions(QueryFilters())
    assert [c["id"] for c in conversations] == [OTHER, MAIN]  # The one without steps has none
    other, main = conversations
    assert (main["agent"], main["title"]) == ("antigravity", "Count the files")
    assert main["start_time"] == "2026-12-01T10:00:00+00:00"
    assert len(main["messages"]) == 4
    assert main["token_usage"] is not None
    assert (main["token_usage"].input_tokens, main["token_usage"].output_tokens) == (257, 30)
    assert other["title"] == "explain the parser"

    async def ids(**filters: Any) -> list[str]:
        return [c["id"] for c in await provider.get_sessions(QueryFilters(**filters))]

    assert await ids(cwd="/work/other") == [OTHER]
    assert await ids(since=datetime(2026, 12, 2, 12, tzinfo=UTC)) == [OTHER]
    assert await ids(limit=1) == [OTHER]
    assert await ids(model="test-low") == [MAIN]
    assert await ids(agent_name="someone-else") == []

    loaded: list[str] = []
    real_load = transcript_module.load_messages

    def load(path: Path, *, session_id: str, agent_name: str) -> list[ChatMessage[str]]:
        loaded.append(session_id)
        return real_load(path, session_id=session_id, agent_name=agent_name)

    monkeypatch.setattr(transcript_module, "load_messages", load)
    assert await ids(query="Two files") == [MAIN]
    assert loaded == [MAIN]  # The other transcript can't contain it: not parsed
    loaded.clear()
    # In a tool's output only: a candidate, but no message has it
    assert await ids(query="b.txt") == []
    assert loaded == [MAIN]
    loaded.clear()
    # Escaped in the file (a line break): every transcript is parsed
    assert await ids(query="files\nand count") == [MAIN]
    assert sorted(loaded) == sorted([OTHER, MAIN])


def test_only_plain_text_is_searched_raw(app: Path) -> None:
    paths = [
        app / "brain" / cid / ".system_generated" / "logs" / "transcript_full.jsonl"
        for cid in (MAIN, OTHER)
    ]
    assert transcripts_containing(paths, "the parser") == {paths[1]}
    assert transcripts_containing(paths, "nothing has this") == set()
    assert transcripts_containing([], "x") == set()
    for text in ('say "hi"', "back\\slash", "line\nbreak", "tab\there", ""):
        assert transcripts_containing(paths, text) is None


async def test_filter_messages(app: Path) -> None:
    provider = _provider(app)
    by_id = await provider.filter_messages(SessionQuery(name=OTHER))
    assert [m.content for m in by_id] == ["explain the parser", "It is a parser."]
    by_title = await provider.filter_messages(SessionQuery(name="Count the files", roles={"user"}))
    assert [m.message_id for m in by_title] == [f"{MAIN}:0", f"{MAIN}:5"]
    # Without a title of its own: by the one it is listed with
    listed_as = await provider.get_session_title(OTHER)
    assert listed_as == "explain the parser"
    by_listed_title = await provider.filter_messages(SessionQuery(name=listed_as))
    assert [m.message_id for m in by_listed_title] == [f"{OTHER}:0", f"{OTHER}:1"]
    found = await provider.filter_messages(SessionQuery(contains="parser"))
    assert [m.message_id for m in found] == [f"{OTHER}:0", f"{OTHER}:1"]
    answers = await provider.filter_messages(SessionQuery(agents={"antigravity"}, limit=2))
    assert [m.message_id for m in answers] == [f"{MAIN}:6", f"{OTHER}:1"]  # The newest
    until = await provider.filter_messages(SessionQuery(until="2026-12-01T10:00:01+00:00"))
    assert [m.message_id for m in until] == [f"{MAIN}:0", f"{MAIN}:1"]
    assert await provider.filter_messages(SessionQuery(name="no such conversation")) == []


async def test_filter_messages_reads_only_transcripts_in_the_time_range(
    app: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime.now(UTC).replace(microsecond=0)
    at = now.isoformat().replace("+00:00", "Z")
    # No index row, so no modification time but the file's: just written
    _transcript(app, SDK, [_user(0, at, "fresh"), _planner(1, at, content="Fresh answer.")])
    read: list[str] = []
    load = transcript_module.load_messages

    def recording(path: Path, **kwargs: Any) -> list[ChatMessage[str]]:
        read.append(path.parts[-4])
        return load(path, **kwargs)

    monkeypatch.setattr(transcript_module, "load_messages", recording)
    provider = _provider(app)
    recent = await provider.filter_messages(SessionQuery(since="1h"))
    assert [m.content for m in recent] == ["fresh", "Fresh answer."]
    assert read == [SDK]  # The others were last modified before
    read.clear()
    early = await provider.filter_messages(SessionQuery(until="2026-12-01T10:00:01+00:00"))
    assert [m.message_id for m in early] == [f"{MAIN}:0", f"{MAIN}:1"]
    assert read == [MAIN]  # The others start later
    read.clear()
    before = await provider.filter_messages(SessionQuery(until="1h"))
    assert len(before) == 6
    assert SDK not in read
    read.clear()
    assert len(await provider.filter_messages(SessionQuery())) == 8
    assert read == [SDK, OTHER, MAIN]


async def test_usage_statistics(app: Path) -> None:
    provider = _provider(app)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    by_model = await provider.get_session_stats(StatsFilters(cutoff=start, group_by="model"))
    assert set(by_model) == {"gemini-test-high", "gemini-test-low"}
    high = by_model["gemini-test-high"]
    # The subagent's answer counts too, though its conversation isn't listed
    assert high["messages"] == 4
    assert high["models"] == ["gemini-test-high"]
    assert (high["usage"].input_tokens, high["usage"].cache_read_tokens) == (1300, 120)
    assert high["usage"].output_tokens == 468
    assert by_model["gemini-test-low"]["usage"].input_tokens == 7

    by_day = await provider.get_session_stats(StatsFilters(cutoff=start, group_by="day"))
    assert {day: entry["messages"] for day, entry in by_day.items()} == {
        "2026-12-01": 2,
        "2026-12-02": 2,
        "2026-12-03": 1,
    }
    by_hour = await provider.get_session_stats(StatsFilters(cutoff=start, group_by="hour"))
    assert by_hour["2026-12-02 06:00"]["usage"].output_tokens == 400
    by_agent = await provider.get_session_stats(StatsFilters(cutoff=start, group_by="agent"))
    assert list(by_agent) == ["antigravity"]
    assert by_agent["antigravity"]["messages"] == 5
    assert by_agent["antigravity"]["models"] == ["gemini-test-high", "gemini-test-low"]

    cutoff = datetime(2026, 12, 2, 7, tzinfo=UTC)
    recent = await provider.get_session_stats(StatsFilters(cutoff=cutoff, group_by="model"))
    assert {model: entry["messages"] for model, entry in recent.items()} == {
        "gemini-test-high": 1,
        "gemini-test-low": 1,
    }
    other_agent = StatsFilters(cutoff=start, group_by="model", agent_name="someone-else")
    assert await provider.get_session_stats(other_agent) == {}
    assert await provider.get_session_counts() == (2, 7)
    assert await provider.get_session_counts(agent_name="someone-else") == (0, 0)


async def test_a_compactions_tokens_count_without_a_model(tmp_path: Path) -> None:
    root = tmp_path / "antigravity"
    _transcript(
        root,
        MAIN,
        [
            _user(0, "2026-12-01T10:00:00Z", "go on"),
            _step(
                1,
                "2026-12-01T10:00:01Z",
                "CHECKPOINT",
                "SYSTEM",
                content="# Summary",
                input_tokens=10,
                cache_read_tokens=90,
                output_tokens=30,
            ),
            _planner(2, "2026-12-01T10:00:02Z", tokens=(1, 0, 1), content="ok"),
        ],
    )
    provider = _provider(root)
    filters = StatsFilters(cutoff=datetime(2026, 1, 1, tzinfo=UTC), group_by="model")
    stats = await provider.get_session_stats(filters)
    assert (stats["unknown"]["messages"], stats["unknown"]["usage"].input_tokens) == (0, 100)
    assert stats["gemini-test-high"]["messages"] == 1
    # The same tokens are on the summary's message: a session's total is the statistics'
    request, summary, answer = await provider.get_session_messages(MAIN)
    assert request.usage.total_tokens == 0
    assert (summary.role, summary.metadata) == ("user", {"step_type": "CHECKPOINT"})
    assert (summary.usage.input_tokens, summary.usage.cache_read_tokens) == (100, 90)
    assert (summary.usage.output_tokens, answer.usage.input_tokens) == (30, 1)
    [session] = await provider.get_sessions(QueryFilters())
    assert (usage := session["token_usage"]) is not None
    assert usage.input_tokens == sum(entry["usage"].input_tokens for entry in stats.values())
    assert usage.output_tokens == 31


# --- Missing and odd data -------------------------------------------------------------


async def test_a_conversation_without_a_transcript_is_listed_without_messages(app: Path) -> None:
    provider = _provider(app)
    session = await provider.load_session(EMPTY)
    assert session is not None
    assert session.metadata == {"message_count": 0, "step_count": 0}
    assert await provider.get_session_messages(EMPTY) == []
    assert await provider.get_message(f"{EMPTY}:0") is None
    assert await provider.get_session_messages("not-there") == []
    assert await provider.load_session("not-there") is None


async def test_transcripts_without_an_index_are_listed(tmp_path: Path) -> None:
    """A directory without the index (and an SDK run's transcript, which no index lists)."""
    root = tmp_path / "antigravity"
    _transcript(
        root,
        SDK,
        [
            _user(0, "2026-12-01T10:00:00Z", "review the diff\nplease"),
            _planner(1, "2026-12-01T10:00:09Z", content="Looks fine."),
        ],
    )
    (root / "brain" / "tempmediaStorage").mkdir()  # Not a conversation
    (root / "brain" / "no-logs" / ".system_generated").mkdir(parents=True)
    provider = _provider(root)
    [session] = await provider.list_sessions()
    assert (session.session_id, session.cwd, session.title) == (SDK, None, "review the diff")
    assert session.created_at == datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC)
    assert session.metadata["message_count"] == 2
    loaded = await provider.load_session(SDK)
    assert loaded is not None
    assert loaded.title == "review the diff"
    assert [m.content for m in await provider.get_session_messages(SDK)] == [
        "review the diff\nplease",
        "Looks fine.",
    ]
    assert await provider.get_session_counts() == (1, 2)


async def test_a_subagents_transcript_without_an_index_is_not_listed(tmp_path: Path) -> None:
    """An SDK run's subagent: no index names its parent, its transcript has no user input."""
    root = tmp_path / "antigravity"
    _transcript(
        root,
        SDK,
        [
            _user(0, "2026-12-01T10:00:00Z", "review the diff"),
            _planner(1, "2026-12-01T10:00:09Z", content="Asked a subagent."),
            # A harness message later in a conversation makes it no subagent's
            _step(2, "2026-12-01T10:01:00Z", "SYSTEM_MESSAGE", "SYSTEM", content="it is done"),
        ],
    )
    _transcript(
        root,
        CHILD,
        [
            _step(0, "2026-12-01T10:00:10Z", "SYSTEM_MESSAGE", "SYSTEM", content="read the diff"),
            _planner(1, "2026-12-01T10:00:20Z", content="Read."),
        ],
    )
    hidden = _provider(root)
    assert await hidden.list_session_ids() == [SDK]
    assert await hidden.get_session_counts() == (1, 3)
    child = await hidden.load_session(CHILD)  # By id it is there either way
    assert child is not None
    assert child.parent_id is None  # Only the index knows the parent
    assert [m.content for m in await hidden.get_session_messages(CHILD)] == [
        "read the diff",
        "Read.",
    ]
    shown = _provider(root, include_subagents=True)
    assert sorted(await shown.list_session_ids()) == sorted([SDK, CHILD])


async def test_an_index_row_decides_whether_a_conversation_is_a_subagents(tmp_path: Path) -> None:
    """A listed conversation that starts with a harness message is what its index row says."""
    root = tmp_path / "antigravity"
    _index(root, [{"conversation_id": MAIN}])
    _transcript(
        root,
        MAIN,
        [
            _step(0, "2026-12-01T10:00:00Z", "SYSTEM_MESSAGE", "SYSTEM", content="task done"),
            _planner(1, "2026-12-01T10:00:09Z", content="Noted."),
        ],
    )
    assert await _provider(root).list_session_ids() == [MAIN]


async def test_a_transcript_deleted_while_listing_does_not_break_the_listing(
    app: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    found = store_module.AppDataDir.all_transcripts

    def with_a_deleted_one(self: store_module.AppDataDir) -> dict[str, Any]:
        gone = self.brain / SDK / ".system_generated" / "logs" / "transcript.jsonl"
        return found(self) | {SDK: (gone, None)}  # Seen in the directory, gone since

    monkeypatch.setattr(store_module.AppDataDir, "all_transcripts", with_a_deleted_one)
    provider = _provider(app)
    assert (await provider.list_session_ids())[:3] == [OTHER, MAIN, EMPTY]
    assert [s.session_id for s in await provider.list_sessions()][:3] == [OTHER, MAIN, EMPTY]
    assert await provider.get_session_messages(SDK) == []


async def test_missing_directories_and_unreadable_indexes_give_nothing(tmp_path: Path) -> None:
    missing = _provider(tmp_path / "nowhere")
    assert await missing.list_sessions() == []
    assert await missing.get_sessions(QueryFilters()) == []
    assert await missing.filter_messages(SessionQuery()) == []
    assert await missing.get_session_counts() == (0, 0)
    filters = StatsFilters(cutoff=datetime(2026, 1, 1, tzinfo=UTC), group_by="day")
    assert await missing.get_session_stats(filters) == {}
    assert not (tmp_path / "nowhere").exists()

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "conversation_summaries.db").write_bytes(b"this is not a database")
    other_table = tmp_path / "other-table"
    other_table.mkdir()
    with sqlite3.connect(other_table / "conversation_summaries.db") as conn:
        conn.execute("CREATE TABLE something_else (id)")
    conn.close()
    provider = _provider(broken, other_table)
    assert await provider.list_sessions() == []
    assert await provider.load_session(MAIN) is None


async def test_an_index_of_another_version_is_read_as_far_as_it_goes(tmp_path: Path) -> None:
    root = tmp_path / "antigravity"
    rows = [
        {"conversation_id": MAIN, "title": "Old", "last_modified_time": "not a time"},
        {"conversation_id": "../escape", "title": "Bad id"},
        {"conversation_id": OTHER, "workspace_uris": "not json"},
    ]
    _index(root, rows, columns=("conversation_id", "title", "last_modified_time", "workspace_uris"))
    provider = _provider(root)
    sessions = {s.session_id: s for s in await provider.list_sessions()}
    assert set(sessions) == {MAIN, OTHER}
    assert (sessions[MAIN].title, sessions[MAIN].cwd, sessions[MAIN].parent_id) == (
        "Old",
        None,
        None,
    )
    assert sessions[OTHER].cwd is None


async def test_ids_that_are_not_plain_names_address_nothing(app: Path, tmp_path: Path) -> None:
    secret = tmp_path / "secret" / ".system_generated" / "logs"
    secret.mkdir(parents=True)
    (secret / "transcript_full.jsonl").write_text(
        anyenv.dump_json(_user(0, "2026-12-01T10:00:00Z", "outside")) + "\n"
    )
    provider = _provider(app)
    for session_id in ("../../secret", "..", "", "a/b", str(tmp_path / "secret")):
        assert await provider.load_session(session_id) is None
        assert await provider.get_session_messages(session_id) == []
        assert await provider.get_session_title(session_id) is None


# --- Read-only ------------------------------------------------------------------------


async def test_nothing_is_written_and_the_index_is_opened_read_only(
    app: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def snapshot() -> dict[str, tuple[int, int]]:
        return {
            str(p.relative_to(app)): (p.stat().st_mtime_ns, p.stat().st_size)
            for p in sorted(app.rglob("*"))
            if p.is_file()
        }

    before = snapshot()
    opened: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    connections: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    def connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        opened.append((args, kwargs))
        connection = real_connect(*args, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(store_module.sqlite3, "connect", connect)
    provider = _provider(app)
    async with provider:
        await provider.list_sessions()
        await provider.load_session(MAIN)
        await provider.get_sessions(QueryFilters(query="files"))
        await provider.get_session_messages(MAIN)
        cutoff = datetime(2026, 1, 1, tzinfo=UTC)
        await provider.get_session_stats(StatsFilters(cutoff=cutoff, group_by="day"))
        # Writes do nothing
        message = ChatMessage[str](content="x", role="user", session_id=MAIN)
        await provider.log_message(message=message)
        await provider.log_session(session_id="new", node_name="antigravity")
        await provider.update_session_title(MAIN, "Renamed")
        assert await provider.delete_session(MAIN) is False
        assert await provider.reset(hard=True) == (0, 0)
        assert await provider.fork_conversation(source_session_id=MAIN, new_session_id="n") is None
    assert provider.owns_data is False
    assert provider.can_load_history is True
    assert await provider.get_session_title(MAIN) == "Count the files"
    assert snapshot() == before
    assert opened
    for args, kwargs in opened:
        assert args[0].startswith("file:")
        assert args[0].endswith("?mode=ro")
        assert kwargs == {"uri": True}
    for connection in connections:
        with pytest.raises(sqlite3.ProgrammingError):  # Closed
            connection.execute("SELECT 1")
    uri = f"{(app / 'conversation_summaries.db').as_uri()}?mode=ro"
    with real_connect(uri, uri=True) as read_only, pytest.raises(sqlite3.OperationalError):
        read_only.execute("DELETE FROM conversation_summaries")
    read_only.close()


async def test_rows_the_running_app_has_not_checkpointed_are_read(tmp_path: Path) -> None:
    """Antigravity's index is a WAL database: what the app committed is in the WAL first."""
    root = tmp_path / "antigravity"
    _index(root, [{"conversation_id": MAIN}])
    database = root / "conversation_summaries.db"
    app_connection = sqlite3.connect(database, autocommit=True)  # The app: open, writing
    try:
        assert app_connection.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        app_connection.execute("PRAGMA wal_autocheckpoint=0")
        app_connection.execute(
            "INSERT INTO conversation_summaries (conversation_id, last_modified_time)"
            " VALUES (?, '2026-12-09 00:00:00+00:00')",
            (OTHER,),
        )
        wal = root / "conversation_summaries.db-wal"
        before = (database.stat().st_mtime_ns, database.stat().st_size, wal.stat().st_size)
        assert before[2] > 0
        provider = _provider(root)
        assert await provider.list_session_ids() == [OTHER, MAIN]
        session = await provider.load_session(OTHER)
        assert session is not None
        # Not checkpointed by the provider: the database file and the WAL are as they were
        assert (database.stat().st_mtime_ns, database.stat().st_size, wal.stat().st_size) == before
    finally:
        app_connection.close()


async def test_a_changed_transcript_is_scanned_again(app: Path) -> None:
    provider = _provider(app)
    before = await provider.load_session(OTHER)
    assert before is not None
    assert before.metadata["message_count"] == 2
    path = app / "brain" / OTHER / ".system_generated" / "logs" / "transcript.jsonl"
    with path.open("a") as file:
        file.write(anyenv.dump_json(_user(2, "2026-12-03T09:10:00Z", "and now?")) + "\n")
    session = await provider.load_session(OTHER)
    assert session is not None
    assert session.metadata["message_count"] == 3


# --- Configuration --------------------------------------------------------------------


def test_the_manifest_takes_an_antigravity_storage_provider(tmp_path: Path) -> None:
    manifest = AgentsManifest.model_validate({
        "storage": {
            "providers": [
                {"type": "antigravity", "paths": [str(tmp_path)], "include_subagents": True}
            ]
        }
    })
    [config] = manifest.storage.providers or []
    assert isinstance(config, AntigravityStorageConfig)
    provider = config.get_provider()
    assert isinstance(provider, AntigravityStorageProvider)
    assert [d.root for d in provider.store.dirs] == [tmp_path]
    default = AntigravityStorageConfig()
    assert default.paths == ["~/.gemini/antigravity", "~/.gemini/antigravity-cli"]
    assert (default.agent_name, default.include_subagents) == ("antigravity", False)
