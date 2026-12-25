"""A stored turn is one message, the answer: its prompt still shows, is found, and is shared."""

import base64
from datetime import UTC, datetime, timedelta
import json
import os
from typing import TYPE_CHECKING, Any

import httpx
from pydantic_ai import (
    BinaryContent,
    CachePoint,
    ImageUrl,
    ModelRequest,
    ModelResponse,
    RunUsage,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
import pytest

from agentpool import AgentPool, AgentsManifest
from agentpool.messaging import ChatMessage
from agentpool.messaging.spoken import content_text, spoken
from agentpool.storage import StorageManager
from agentpool_config.session import SessionQuery
from agentpool_config.storage import (
    ClaudeStorageConfig,
    CodexStorageConfig,
    FileStorageConfig,
    MemoryStorageConfig,
    SQLStorageConfig,
    StorageConfig,
)
from agentpool_storage.claude_provider import ClaudeStorageProvider
from agentpool_storage.codex_provider import CodexStorageProvider
from agentpool_storage.models import QueryFilters, StatsFilters


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


START = datetime(2026, 12, 1, 10, tzinfo=UTC)
TURNS = [
    ("s1", "What does the Rechnung from Müller say?", "It says 42."),
    ("s1", 'A "quoted"\nquestion, 100% sure', "Noted."),
    ("s2", "Hello", "The invoice is due."),
    ("s3", "Hi", "Bye."),
]


def _turn(number: int, session_id: str, prompt: Any, answer: str) -> ChatMessage[str]:
    """A turn as it is stored: with a tool call whose name and fields nobody said."""
    at = START + timedelta(hours=number)
    call = ToolCallPart("lookup_customer", {"id": 1}, tool_call_id="c1")
    return ChatMessage[str](
        content=answer,
        role="assistant",
        name="main",
        model_name="m",
        session_id=session_id,
        message_id=f"a{number}",
        parent_id=f"q{number}",
        timestamp=at,
        usage=RunUsage(input_tokens=2, output_tokens=1),
        messages=[
            ModelRequest(parts=[UserPromptPart(prompt)], timestamp=at - timedelta(minutes=1)),
            ModelResponse(parts=[call]),
            ModelRequest(parts=[ToolReturnPart("lookup_customer", "Mr. X", tool_call_id="c1")]),
            ModelResponse(parts=[TextPart(answer)]),
        ],
    )


@pytest.fixture(params=["sql", "file", "memory"])
async def storage(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[StorageManager]:
    match request.param:
        case "sql":
            config = SQLStorageConfig(url=f"sqlite+aiosqlite:///{tmp_path / 'history.db'}")
        case "file":
            config = FileStorageConfig(path=str(tmp_path / "store.json"))
        case _:
            config = MemoryStorageConfig()
    async with StorageManager(StorageConfig(providers=[config])) as manager:
        provider = manager.get_history_provider()
        for number, (session_id, prompt, answer) in enumerate(TURNS):
            if number != 1:
                await provider.log_session(
                    session_id=session_id,
                    node_name="main",
                    start_time=START + timedelta(hours=number),
                )
            await provider.log_message(message=_turn(number, session_id, prompt, answer))
        yield manager


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("rechnung", ["q0", "a0"]),  # A prompt, in any case
        ("Müller", ["q0", "a0"]),
        ("MÜLLER", ["q0", "a0"]),
        ("42", ["q0", "a0"]),  # An answer
        ('"quoted"\nq', ["q1", "a1"]),
        ("100%", ["q1", "a1"]),
        ("1_0%", []),  # No wildcards
        ("lookup_customer", []),  # Stored with the turn, but not said
        ("part_kind", []),
        ("i", ["q3", "a3", "q2", "a2", "q0", "a0", "q1", "a1"]),
    ],
)
async def test_search_finds_prompts_and_answers(
    storage: StorageManager, query: str, expected: list[str]
) -> None:
    provider = storage.get_history_provider()
    found = await provider.get_filtered_conversations(query=query)
    assert [m.message_id for c in found for m in c["messages"]] == expected


async def test_history_shows_the_prompts(storage: StorageManager) -> None:
    provider = storage.get_history_provider()
    found = await provider.get_filtered_conversations(include_tokens=True)
    assert [c["id"] for c in found] == ["s3", "s2", "s1"]
    first = found[-1]
    said = [(m.role, m.content) for m in first["messages"]]
    assert said == [
        *(("user", TURNS[0][1]), ("assistant", TURNS[0][2])),
        *(("user", TURNS[1][1]), ("assistant", TURNS[1][2])),
    ]
    assert first["token_usage"] is not None
    assert first["token_usage"].total_tokens == 6
    [compact] = await provider.get_filtered_conversations(query="Müller", compact=True)
    assert [m.message_id for m in compact["messages"]] == ["q0", "a0"]
    # The limit counts conversations with a match only
    [limited] = await provider.get_filtered_conversations(query="rechnung", limit=1)
    assert limited["id"] == "s1"
    # As the command line gives it: without a time zone
    later = (START + timedelta(hours=3)).astimezone().replace(tzinfo=None)
    [recent] = await provider.get_filtered_conversations(since=later)
    assert recent["id"] == "s3"


async def test_statistics(storage: StorageManager) -> None:
    provider = storage.get_history_provider()
    filters = StatsFilters(cutoff=START - timedelta(days=1), group_by="model")
    stats = await provider.get_session_stats(filters)
    assert stats["m"]["messages"] == 4
    assert stats["m"]["usage"].total_tokens == 12


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (SessionQuery(name="s1", roles={"user"}), ["q0", "q1"]),
        (SessionQuery(name="s1", roles={"user"}, limit=1), ["q1"]),
        (SessionQuery(roles={"user"}, contains="Hello"), ["q2"]),
        (SessionQuery(name="s1", roles={"user", "assistant"}), ["a0", "a1"]),
        (SessionQuery(name="s1", roles={"assistant"}), ["a0", "a1"]),
    ],
)
async def test_a_query_for_the_users_messages(
    storage: StorageManager, query: SessionQuery, expected: list[str]
) -> None:
    messages = await storage.filter_messages(query)
    assert [m.message_id for m in messages] == expected
    for message in messages:
        assert (len(message.messages) == 1) == (message.role == "user")


async def test_the_newest_claude_sessions_come_first(tmp_path: Path) -> None:
    import json

    folder = tmp_path / "projects" / "-work"
    folder.mkdir(parents=True)
    for name, minute in (("b", 2), ("c", 3), ("a", 1)):
        line = {
            "type": "user",
            "uuid": f"u{name}",
            "parentUuid": None,
            "sessionId": name,
            "timestamp": f"2026-12-01T10:0{minute}:00Z",
            "cwd": "/work",
            "version": "3",
            "userType": "external",
            "isSidechain": False,
            "message": {"role": "user", "content": name},
        }
        (folder / f"{name}.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    found = await provider.get_sessions(QueryFilters(limit=2))
    assert [c["id"] for c in found] == ["c", "b"]
    shown = await provider.get_filtered_conversations(limit=1)
    assert [m.content for c in shown for m in c["messages"]] == ["c"]


async def test_a_search_in_claudes_sessions_ignores_case(tmp_path: Path) -> None:
    path = tmp_path / "projects" / "-app" / "s.jsonl"
    path.parent.mkdir(parents=True)
    line = {
        "type": "user",
        "uuid": "u1",
        "parentUuid": None,
        "sessionId": "s",
        "timestamp": "2026-12-01T10:00:00.000Z",
        "message": {"role": "user", "content": "The Rechnung"},
    }
    path.write_text(json.dumps(line) + "\n")
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    [found] = await provider.get_filtered_conversations(query="rechnung")
    assert [m.content for m in found["messages"]] == ["The Rechnung"]


async def test_a_store_that_asks_an_agent_says_so() -> None:
    provider = CodexStorageProvider(CodexStorageConfig())
    with pytest.raises(RuntimeError, match="isn't connected"):
        await provider.get_filtered_conversations()


def test_content_as_text() -> None:
    image = BinaryContent(b"\x89PNG", media_type="image/png")
    content = [
        *("Look", image, CachePoint(), TextContent("closely"), ImageUrl("https://x.org/a.png")),
        ImageUrl("data:image/jpeg;base64,AAAA"),
    ]
    text = "Look\n[image/png]\nclosely\nhttps://x.org/a.png\n[image/jpeg]"
    assert content_text(content) == text
    assert content_text({"a": 1}) == "{'a': 1}"


def test_a_prompt_with_a_message_of_its_own_is_not_repeated() -> None:
    turn = _turn(0, "s", "Q", "A")
    prompt = ChatMessage[str](content="Q", role="user", message_id="q0")
    assert [s.text for s in spoken([prompt, turn])] == ["Q", "A"]
    assert [s.text for s in spoken([turn, _turn(1, "s", "R", "B")])] == ["Q", "A", "R", "B"]
    turn.parent_id = None
    assert [s.text for s in spoken([turn])] == ["Q", "A"]


async def test_compacted_and_shared_conversations_are_text(tmp_path: Path) -> None:
    """The same for a conversation of this process and one from before a restart."""
    pytest.importorskip("fastapi")
    from agentpool_server.openai_api_server.responses.inputs import decode_compaction
    from agentpool_server.openai_api_server.server import OpenAIAPIServer
    from agentpool_server.served_turns.conversations import ResponseRef

    config = {
        "agents": {
            "main": {
                "type": "native",
                "model": {"type": "test", "custom_output_text": "A cat."},
            }
        },
        "storage": {
            "title_generation_model": None,
            "providers": [{"type": "sql", "url": f"sqlite:///{tmp_path / 'h.db'}"}],
        },
    }
    image = base64.b64encode(b"\x89PNG\r\n\x1a\n" + os.urandom(1000)).decode()
    content = [
        {"type": "input_text", "text": "What is this?"},
        {
            "type": "input_image",
            "detail": "auto",
            "image_url": f"data:image/png;base64,{image}",
        },
    ]
    response_id = None
    for _start in range(2):
        async with AgentPool(AgentsManifest.model_validate(config)) as pool:
            transport = httpx.ASGITransport(OpenAIAPIServer(pool).app)
            async with httpx.AsyncClient(transport=transport, base_url="http://x") as client:
                if response_id is None:
                    asked = {"input": [{"role": "user", "content": content}]}
                    response_id = (await client.post("/v1/responses", json=asked)).json()["id"]
                body = {"previous_response_id": response_id, "model": "main"}
                window = (await client.post("/v1/responses/compact", json=body)).json()
            compacted = decode_compaction(window["output"][0]["encrypted_content"])
            assert [(m.role, m.text) for m in compacted] == [
                ("user", "What is this?\n[image/png]"),
                ("assistant", "A cat."),
            ]
            ref = ResponseRef.decode(response_id)
            assert ref is not None
            session = await pool.sessions.open(ref.session_id, "main")
            shared = await session.history.format_history()
            answered = "Agent main: A cat.\n"
            assert shared == f"Agent User: What is this?\n[image/png]\n\n{answered}"
            assert await session.history.format_history(num_messages=1) == answered
