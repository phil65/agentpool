"""Session persistence: save/load round trips and model message (de)serialization."""

from datetime import UTC, datetime, timedelta
import json
from typing import TYPE_CHECKING

from pydantic_ai import ModelRequest, ModelRequestPart, ModelResponse, ModelResponsePart
from pydantic_ai.messages import BinaryContent, TextPart, UserPromptPart
import pytest

from agentpool import AgentPool, AgentsManifest
from agentpool.messaging import ChatMessage
from agentpool.sessions import SessionData
from agentpool.storage.manager import StorageManager
from agentpool.storage.serialization import (
    deserialize_messages,
    deserialize_parts,
    serialize_messages,
    serialize_parts,
)
from agentpool_config.storage import (
    FileStorageConfig,
    MemoryStorageConfig,
    SQLStorageConfig,
    StorageConfig,
)
from agentpool_storage.file_provider import FileProvider
from agentpool_storage.memory_provider import MemoryStorageProvider
from agentpool_storage.sql_provider import SQLModelProvider


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from pydantic_ai import ModelMessage

    from agentpool_storage.base import StorageProvider


@pytest.fixture(params=["sql", "memory", "file"])
async def provider(
    request: pytest.FixtureRequest, tmp_path: Path
) -> AsyncIterator[StorageProvider]:
    if request.param == "sql":
        config = SQLStorageConfig(url="sqlite+aiosqlite:///:memory:")
        async with SQLModelProvider(config) as sql:
            yield sql
    elif request.param == "file":
        yield FileProvider(FileStorageConfig(path=str(tmp_path / "history.json")))
    else:
        yield MemoryStorageProvider(MemoryStorageConfig())


async def test_load_returns_stored_title(provider: StorageProvider) -> None:
    await provider.save_session(SessionData(session_id="s", agent_name="a"))
    await provider.update_session_title("s", "My title")
    loaded = await provider.load_session("s")
    assert loaded is not None
    assert loaded.title == "My title"


async def test_load_save_round_trip_is_lossless(provider: StorageProvider) -> None:
    original = SessionData(session_id="s", agent_name="a", cwd="/p", sdk_session_id="sdk-1")
    await provider.save_session(original)
    await provider.update_session_title("s", "My title")
    loaded = await provider.load_session("s")
    assert loaded is not None
    await provider.save_session(loaded.with_agent("b"))
    reloaded = await provider.load_session("s")
    assert reloaded is not None
    assert reloaded.title == "My title"
    assert reloaded.agent_name == "b"
    assert reloaded.sdk_session_id == "sdk-1"
    assert reloaded.created_at == original.created_at


async def test_saving_fresh_data_keeps_creation_time_and_title(provider: StorageProvider) -> None:
    original = SessionData(session_id="s", agent_name="a")
    await provider.save_session(original)
    await provider.update_session_title("s", "My title")
    later = SessionData(
        session_id="s",
        agent_name="a",
        cwd="/new",
        created_at=original.created_at + timedelta(hours=1),
    )
    await provider.save_session(later)  # No title: must not clear the stored one
    loaded = await provider.load_session("s")
    assert loaded is not None
    assert loaded.title == "My title"
    assert loaded.cwd == "/new"
    assert loaded.created_at == original.created_at


async def test_title_is_not_duplicated_into_stored_metadata(provider: StorageProvider) -> None:
    data = SessionData(session_id="s", agent_name="a", metadata={"title": "T", "k": 1})
    await provider.save_session(data)
    await provider.update_session_title("s", "Renamed")
    loaded = await provider.load_session("s")
    assert loaded is not None
    assert loaded.metadata == {"title": "Renamed", "k": 1}


async def test_deleting_a_session_deletes_its_messages(provider: StorageProvider) -> None:
    """The prompts and tool results stayed in the store, where nobody saw them (#166)."""
    for session_id in ("s", "other"):
        await provider.save_session(SessionData(session_id=session_id, agent_name="a"))
        await provider.log_message(
            message=ChatMessage(content="secret", role="user", session_id=session_id)
        )
    assert await provider.delete_session("s")
    assert await provider.load_session("s") is None
    assert await provider.get_session_messages("s") == []
    assert len(await provider.get_session_messages("other")) == 1
    assert not await provider.delete_session("s")


@pytest.mark.parametrize("extension", ["json", "yml"])
async def test_file_sessions_survive_a_restart(tmp_path: Path, extension: str) -> None:
    """Everything stored of a session is there again, most recently active first (#173)."""
    config = FileStorageConfig(path=str(tmp_path / f"history.{extension}"))
    now = datetime(2026, 1, 1, tzinfo=UTC)
    sessions = [
        SessionData(
            session_id=f"s{number}",
            agent_name="a" if number else "b",
            pool_id="p",
            parent_id="s0",
            cwd=f"/{number}",
            sdk_session_id="sdk",
            created_at=now,
            last_active=now + timedelta(minutes=number),
            metadata={"k": None, "title": f"Title {number}"},
        )
        for number in range(3)
    ]
    provider = FileProvider(config)
    for data in sessions:
        await provider.save_session(data)
        await provider.log_session(session_id=data.session_id, node_name="a")  # Known already
    await provider.update_sdk_session_id("s2", "sdk-2")

    restarted = FileProvider(config)
    sessions[2] = sessions[2].model_copy(update={"sdk_session_id": "sdk-2"})
    assert await restarted.load_session("s2") == sessions[2]
    assert await restarted.list_sessions() == sessions[::-1]
    assert await restarted.list_sessions(limit=1) == [sessions[2]]
    assert await restarted.list_sessions(cwd="/1") == [sessions[1]]
    assert await restarted.list_session_ids(agent_name="a", pool_id="p") == ["s2", "s1"]
    assert await restarted.list_session_ids(pool_id="other") == []


async def test_file_sessions_keep_their_fields_next_to_the_id(tmp_path: Path) -> None:
    path = tmp_path / "history.json"
    provider = FileProvider(FileStorageConfig(path=str(path)))
    await provider.log_session(session_id="child", node_name="a", parent_id="s")
    await provider.save_session(SessionData(session_id="s", agent_name="a", cwd="/work"))
    await provider.update_sdk_session_id("s", "sdk")
    child, parent = json.loads(path.read_text())["conversations"]
    assert child["parent_id"] == "s"
    assert (parent["cwd"], parent["sdk_session_id"]) == ("/work", "sdk")


async def test_file_sessions_from_before_can_be_loaded(tmp_path: Path) -> None:
    """Older files have only a session's agent, title and start, once per process (#173)."""
    path = tmp_path / "history.json"
    provider = FileProvider(FileStorageConfig(path=str(path)))
    message = ChatMessage(content="hi", role="user", session_id="s")
    await provider.log_message(message=message)
    data = json.loads(path.read_text())
    entry = {"id": "s", "agent_name": "a", "title": "T", "start_time": "2020-01-01T00:00:00+00:00"}
    data["conversations"] = [entry, {**entry, "title": None}, {**entry, "id": "t"}]
    path.write_text(json.dumps(data))

    provider = FileProvider(FileStorageConfig(path=str(path)))
    assert await provider.list_session_ids() == ["s", "t"]
    loaded = await provider.load_session("s")
    assert loaded is not None
    assert (loaded.agent_name, loaded.title) == ("a", "T")
    assert loaded.created_at == datetime(2020, 1, 1, tzinfo=UTC)
    assert loaded.last_active > loaded.created_at  # The time of its message
    await provider.save_session(loaded)
    assert await provider.delete_session("s")
    assert await provider.list_session_ids() == ["t"]


@pytest.mark.parametrize("providers", [["file"], ["sql"], ["file", "sql"], ["sql", "file"]])
async def test_a_conversation_continues_after_a_restart(
    tmp_path: Path, providers: list[str]
) -> None:
    urls: dict[str, dict[str, str]] = {
        "file": {"path": str(tmp_path / "history.json")},
        "sql": {"url": f"sqlite:///{(tmp_path / 'history.db').as_posix()}"},
    }
    manifest = AgentsManifest.model_validate({
        "storage": {
            "title_generation_model": None,
            "providers": [{"type": name, **urls[name]} for name in providers],
        },
        "agents": {"a": {"type": "native", "model": "test"}},
    })
    async with AgentPool(manifest) as pool:
        session = await pool.sessions.open("s", "a")
        await pool.get_agent("a").run("my name is Ada", session=session)
    async with AgentPool(manifest) as pool:
        assert "s" in [data.session_id for data in await pool.storage.list_sessions()]
        session = await pool.sessions.open("s", "a")
        assert len(session.history.get_history()) == 1


async def test_a_session_is_found_after_a_file_was_put_first(tmp_path: Path) -> None:
    """Sessions went to the SQL provider after a file provider, which didn't keep them."""
    file = FileStorageConfig(path=str(tmp_path / "history.json"))
    sql = SQLStorageConfig(url=f"sqlite:///{(tmp_path / 'history.db').as_posix()}")
    data = SessionData(session_id="s", agent_name="a", cwd="/work")
    async with StorageManager(StorageConfig(providers=[sql])) as storage:
        await storage.save_session(data)
    async with StorageManager(StorageConfig(providers=[file, sql])) as storage:
        loaded = await storage.load_session("s")
        assert loaded is not None
        assert loaded.cwd == "/work"
        assert await storage.delete_session("s")
        assert await storage.load_session("s") is None


async def test_sql_save_keeps_conversation_totals() -> None:
    from sqlmodel.ext.asyncio.session import AsyncSession

    from agentpool_storage.sql_provider.models import Conversation

    config = SQLStorageConfig(url="sqlite+aiosqlite:///:memory:")
    async with SQLModelProvider(config) as provider:
        await provider.save_session(SessionData(session_id="s", agent_name="a"))
        async with AsyncSession(provider.engine) as session:
            convo = await session.get(Conversation, "s")
            assert convo is not None
            convo.total_tokens = 1234
            convo.total_cost = 0.5
            convo.model = "m"
            session.add(convo)
            await session.commit()
        await provider.save_session(SessionData(session_id="s", agent_name="b"))
        async with AsyncSession(provider.engine) as session:
            convo = await session.get(Conversation, "s")
            assert convo is not None
            assert (convo.total_tokens, convo.total_cost, convo.model) == (1234, 0.5, "m")
            assert convo.agent_name == "b"


def test_model_messages_round_trip_as_objects() -> None:
    image = BinaryContent(data=b"\x00\x01", media_type="image/png")
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=["look", image])]),
        ModelResponse(parts=[TextPart(content="done")]),
    ]
    restored = deserialize_messages(serialize_messages(messages))
    assert isinstance(restored[0], ModelRequest)
    assert isinstance(restored[1], ModelResponse)
    prompt = restored[0].parts[0]
    assert isinstance(prompt, UserPromptPart)
    assert isinstance(prompt.content, list)
    text, restored_image = prompt.content
    assert text == "look"
    assert isinstance(restored_image, BinaryContent)
    assert (restored_image.data, restored_image.media_type) == (image.data, image.media_type)


def test_parts_round_trip_as_objects() -> None:
    parts: list[ModelRequestPart | ModelResponsePart] = [
        UserPromptPart(content="q"),
        TextPart(content="a"),
    ]
    restored = deserialize_parts(serialize_parts(parts))
    assert [type(p) for p in restored] == [UserPromptPart, TextPart]
