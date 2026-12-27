"""Several processes with the same storage file keep each other's data (#123)."""

import asyncio
import sys
from typing import TYPE_CHECKING

import pytest

from agentpool.messaging import ChatMessage
from agentpool.sessions.models import ProjectData
from agentpool_config.session import SessionQuery
from agentpool_config.storage import FileStorageConfig
from agentpool_storage.file_provider import FileProvider


if TYPE_CHECKING:
    from pathlib import Path


WRITER = """
import asyncio, sys
from agentpool.messaging import ChatMessage
from agentpool_config.storage import FileStorageConfig
from agentpool_storage.file_provider import FileProvider

async def main(path, name):
    async with FileProvider(FileStorageConfig(path=path)) as provider:
        print("ready", flush=True)
        sys.stdin.readline()
        for number in range(20):
            message = ChatMessage(content=f"{name}{number}", role="user", session_id="s")
            await provider.log_message(message=message)

asyncio.run(main(*sys.argv[1:]))
"""


@pytest.fixture(params=["json", "yml"])
def config(request: pytest.FixtureRequest, tmp_path: Path) -> FileStorageConfig:
    return FileStorageConfig(path=str(tmp_path / f"history.{request.param}"))


async def _log(provider: FileProvider, content: str) -> None:
    await provider.log_message(message=ChatMessage(content=content, role="user", session_id="s"))


async def _contents(provider: FileProvider) -> list[str]:
    return [message.content for message in await provider.filter_messages(SessionQuery())]


async def test_two_writers_keep_each_others_messages(config: FileStorageConfig) -> None:
    async with FileProvider(config) as a, FileProvider(config) as b:
        await _log(a, "from A")
        await _log(b, "from B")
        assert await _contents(a) == await _contents(b) == ["from A", "from B"]
    assert await _contents(FileProvider(config)) == ["from A", "from B"]


async def test_a_reader_leaves_the_file_alone(config: FileStorageConfig) -> None:
    async with FileProvider(config) as writer:
        async with FileProvider(config) as reader:
            await _log(writer, "one")
            assert await _contents(reader) == ["one"]
            await _log(writer, "two")
        assert await _contents(FileProvider(config)) == ["one", "two"]


async def test_changes_start_from_what_is_stored(config: FileStorageConfig) -> None:
    """Every kind of change keeps what another provider stored after this one last read."""
    async with FileProvider(config) as a, FileProvider(config) as b:
        await a.log_session(session_id="s", node_name="a")
        await b.log_session(session_id="t", node_name="b")
        await a.update_session_title("t", "Title")
        assert await b.get_session_title("t") == "Title"
        await b.save_project(ProjectData(project_id="p", worktree="/p"))
        await a.log_command(agent_name="a", session_id="s", command="/help")
        assert await b.get_commands("a", "s") == ["/help"]
        await _log(b, "kept")
        assert await a.delete_session("t")
        assert await b.list_session_ids() == ["s"]
        assert await a.get_project("p") is not None
        assert await b.reset() == (1, 1)
        assert await a.get_session_counts() == (0, 0)


async def test_a_change_that_could_not_be_stored_is_forgotten(
    config: FileStorageConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next one starts from the file again, not from half of the failed one."""

    def full(*args: object) -> None:
        raise OSError("No space left on device")

    async with FileProvider(config) as provider:
        await _log(provider, "one")
        with monkeypatch.context() as patch:
            patch.setattr("agentpool_storage.file_provider.provider.atomic_write_text", full)
            with pytest.raises(OSError, match="No space"):
                await provider.reset()
        await _log(provider, "two")
        assert await _contents(FileProvider(config)) == ["one", "two"]


@pytest.mark.parametrize("protocol", ["file", "local", "memory"])
async def test_paths_with_a_protocol(tmp_path: Path, protocol: str) -> None:
    config = FileStorageConfig(path=f"{protocol}://{tmp_path.as_posix()}/history.json")
    await _log(FileProvider(config), "one")
    await _log(FileProvider(config), "two")
    assert await _contents(FileProvider(config)) == ["one", "two"]


async def test_processes_writing_at_once_lose_nothing(tmp_path: Path) -> None:
    path = str(tmp_path / "history.json")
    processes = [
        await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            WRITER,
            path,
            name,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        for name in "ab"
    ]
    for process in processes:
        assert process.stdout is not None
        assert (await process.stdout.readline()).strip() == b"ready"
    await asyncio.gather(*(process.communicate(b"\n") for process in processes))
    assert [process.returncode for process in processes] == [0, 0]
    contents = await _contents(FileProvider(FileStorageConfig(path=path)))
    assert sorted(contents) == sorted(f"{name}{number}" for name in "ab" for number in range(20))
