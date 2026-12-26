"""Calls that change one file at the same time: none of them undoes another."""

import asyncio
import os
from typing import TYPE_CHECKING, Any

from fsspec.asyn import AsyncFileSystem
from fsspec.implementations.dirfs import DirFileSystem
from pydantic_ai import RunContext, RunUsage
from pydantic_ai.models.function import FunctionModel
import pytest
from upathtools.filesystems import AsyncLocalFileSystem

from agentpool import Agent
from agentpool.tool_impls.delete_path import create_delete_path_tool
from agentpool.utils import file_locks
from agentpool.utils.file_locks import file_key, file_lock
from agentpool_toolsets.builtin.file_edit import edit_file_tool
from agentpool_toolsets.fsspec_toolset import FSSpecTools


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from pydantic_ai import ModelMessage
    from pydantic_ai.models.function import AgentInfo


class SlowFileSystem(AsyncFileSystem):
    """Files in memory; each access gives other tasks the chance to run."""

    cachable = False

    def __init__(self, files: dict[str, bytes]) -> None:
        super().__init__(asynchronous=True)
        self.files = files

    async def _pause(self) -> None:
        for _ in range(5):
            await asyncio.sleep(0)

    async def _info(self, path: str, **kwargs: Any) -> dict[str, Any]:
        await self._pause()
        if path not in self.files:
            raise FileNotFoundError(path)
        return {"name": path, "type": "file", "size": len(self.files[path])}

    async def _cat_file(self, path: str, **kwargs: Any) -> bytes:  # ty: ignore[incompatible-method-override]
        await self._pause()
        return self.files[path]

    async def _pipe_file(self, path: str, value: bytes, **kwargs: Any) -> None:  # ty: ignore[incompatible-method-override]
        await self._pause()
        self.files[path] = value

    async def _rm_file(self, path: str, **kwargs: Any) -> None:
        await self._pause()
        del self.files[path]


LINES = "".join(f"line{i}\n" for i in range(1, 9))


@pytest.fixture
def fs() -> SlowFileSystem:
    return SlowFileSystem({"/x.txt": LINES.encode()})


async def test_parallel_edits_are_all_saved(fs: SlowFileSystem) -> None:
    """The tools of two agents that share the files."""
    async with Agent(name="a", model="test") as a, Agent(name="b", model="test") as b:
        one, two = a.get_context(), b.get_context()
        first, second = FSSpecTools(fs), FSSpecTools(fs)
        results = await asyncio.gather(
            first.edit(one, "/x.txt", "line1\n", "edited\n", "d"),
            second.edit(two, "/x.txt", "line3\n", "edited\n", "d"),
            first.write(one, "/x.txt", "appended\n", mode="a"),
            second.regex_replace_lines(two, "/x.txt", 5, 5, r"line\d", "edited"),
            first.edit_batch(one, "/x.txt", [("line7", "edited"), ("line8", "edited")], "d"),
        )
    assert not [r for r in results if "rror" in str(r)]
    expected = ["edited", "line2", "edited", "line4", "edited", "line6", "edited", "edited"]
    assert fs.files["/x.txt"].decode().split() == [*expected, "appended"]


async def test_delete_waits_for_an_edit(fs: SlowFileSystem) -> None:
    """Else the edit writes the deleted file again."""
    async with Agent(name="a", model="test") as agent:
        delete = create_delete_path_tool(fs=fs)._delete_path(agent.get_context(), "/x.txt")
        async with file_lock(fs, "/x.txt"):
            deletion = asyncio.create_task(delete)
            await asyncio.wait([deletion], timeout=0.05)
            assert not deletion.done()
        assert (await deletion)["deleted"]
    assert not fs.files


@pytest.mark.parametrize("mode", ["edit", "create", "overwrite"])
async def test_agentic_edit_keeps_what_others_wrote_meanwhile(
    fs: SlowFileSystem, mode: Any
) -> None:
    """The file isn't locked while the model works."""

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        await tools.write(ctx, path, "theirs\n", overwrite=True)
        yield "<diff>\n-line1\n+edited\n</diff>" if mode == "edit" else "mine\n"

    path = "/new.txt" if mode == "create" else "/x.txt"
    tools = FSSpecTools(fs)
    async with Agent(name="a", model=FunctionModel(stream_function=model)) as agent:
        ctx = agent.get_context()
        run = RunContext(deps=None, model=FunctionModel(stream_function=model), usage=RunUsage())
        result = await tools.agentic_edit(run, ctx, path, "d", mode=mode)
    assert "not saved" in result
    assert fs.files[path] == b"theirs\n"


async def test_edit_file_tool_waits_for_other_tools(tmp_path: Path) -> None:
    file = tmp_path / "x.txt"
    file.write_text(LINES)
    async with file_lock(AsyncLocalFileSystem(), str(file)):
        edit = asyncio.create_task(edit_file_tool(str(file), "line1", "edited"))
        await asyncio.sleep(0)
        file.write_text("line1 changed\n")
    await edit
    assert file.read_text() == "edited changed\n"


async def _take_lock(fs: AsyncFileSystem) -> None:
    async with file_lock(fs, "/x.txt"):
        pytest.fail("Somebody else has the lock")


async def test_nested_and_failed_use_leaves_nothing_behind(fs: SlowFileSystem) -> None:
    async with asyncio.timeout(5):
        async with file_lock(fs, "/x.txt"), file_lock(fs, "/x.txt"):
            waiting = asyncio.create_task(_take_lock(fs))
            await asyncio.sleep(0)
            waiting.cancel()
            await asyncio.wait([waiting])
        with pytest.raises(ValueError, match="x"):
            async with file_lock(fs, "/x.txt"):
                raise ValueError("x")
    assert not file_locks._locks


def test_a_file_has_one_key(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    local = AsyncLocalFileSystem()
    file = str(tmp_path / "real" / "x.txt")
    key = file_key(None, file)
    assert file_key(local, file) == key
    assert file_key(local, f"file://{tmp_path.as_posix()}/real/../real/x.txt") == key
    assert file_key(DirFileSystem(str(tmp_path), local), "real/x.txt") == key
    if os.name != "nt":  # Links need a privilege there
        (tmp_path / "link").symlink_to(tmp_path / "real")
        assert file_key(local, str(tmp_path / "link" / "x.txt")) == key
    memory = SlowFileSystem({})
    assert file_key(memory, "/w/./x") == file_key(memory, "w//x") != file_key(local, "/w/x")
