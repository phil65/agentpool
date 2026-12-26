"""delete_path deletes the path it is given: no pattern, and no other files."""

import sys
from typing import TYPE_CHECKING, Any

from fsspec.asyn import AsyncFileSystem
from fsspec.implementations.dirfs import DirFileSystem
from fsspec.implementations.memory import MemoryFileSystem
import pytest
from upathtools import to_async_fs
from upathtools.filesystems import AsyncLocalFileSystem, UnionFileSystem

from agentpool import Agent, AgentContext
from agentpool.tool_impls.delete_path import create_delete_path_tool


if TYPE_CHECKING:
    from pathlib import Path

FILES = ["[id].tsx", "i.tsx", "d.tsx", "app/[slug]/page", "app/[slug]/in/x", "app/s/x", "app/l/x"]
BACKENDS = ["local", "memory", "objects", "folder", "mounts"]


class ObjectStore(AsyncFileSystem):
    """Files under keys: there are directories as long as they have files (as in S3)."""

    cachable = False

    def __init__(self) -> None:
        super().__init__(asynchronous=True)
        self.files: set[str] = set()

    async def _info(self, path: str, **kwargs: Any) -> dict[str, Any]:
        if path in self.files:
            return {"name": path, "type": "file", "size": 1}
        if any(file.startswith(f"{path}/") for file in self.files):
            return {"name": path, "type": "directory", "size": 0}
        raise FileNotFoundError(path)

    async def _ls(self, path: str, detail: bool = True, **kwargs: Any) -> list[Any]:
        prefix = f"{path.rstrip('/')}/"
        names = {
            prefix + file.removeprefix(prefix).split("/")[0]
            for file in self.files
            if file.startswith(prefix)
        }
        return [await self._info(name) if detail else name for name in sorted(names)]

    async def _pipe_file(self, path: str, value: bytes, **kwargs: Any) -> None:  # ty: ignore[incompatible-method-override]
        self.files.add(path)

    async def _rm_file(self, path: str, **kwargs: Any) -> None:
        self.files.remove(path)


@pytest.fixture(params=BACKENDS)
async def place(request: pytest.FixtureRequest, tmp_path: Path) -> tuple[AsyncFileSystem, str]:
    """A filesystem with the files, and the folder they are in."""
    memory = MemoryFileSystem(skip_instance_cache=True)
    memory.store, memory.pseudo_dirs = {}, [""]
    fs: AsyncFileSystem
    match request.param:
        case "local":
            fs, root = AsyncLocalFileSystem(), tmp_path.as_posix()
        case "memory":
            fs, root = to_async_fs(memory), "/w"
        case "objects":
            fs, root = ObjectStore(), "bucket"
        case "folder":  # Its own name isn't a pattern either
            fs, root = DirFileSystem("/[w]", to_async_fs(memory), asynchronous=True), "x"
            memory.pipe("/w/x/[id].tsx", b"x")
        case _:
            fs, root = UnionFileSystem({"m": to_async_fs(memory)}), "m/w"
    for file in FILES:
        if isinstance(fs, AsyncLocalFileSystem):
            (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        await fs._pipe_file(f"{root}/{file}", b"x")
    return fs, root


async def _left(fs: AsyncFileSystem, root: str) -> list[str]:
    return [file for file in FILES if await fs._exists(f"{root}/{file}")]


async def _delete(fs: AsyncFileSystem, path: str, recursive: bool = False) -> dict[str, Any]:
    agent = Agent[None](name="a", model="test")
    ctx = AgentContext(node=agent, tool_call_id="c", tool_name="delete_path", tool_input={})
    return await create_delete_path_tool(fs=fs)._delete_path(ctx, path, recursive=recursive)


async def test_file(place: tuple[AsyncFileSystem, str]) -> None:
    fs, root = place
    assert (await _delete(fs, f"{root}/[id].tsx"))["deleted"]
    assert await _left(fs, root) == FILES[1:]


async def test_folder(place: tuple[AsyncFileSystem, str]) -> None:
    fs, root = place
    folder = f"{root}/app/[slug]"
    assert "not empty" in (await _delete(fs, folder))["error"]
    assert (await _delete(fs, folder, recursive=True))["deleted"]
    assert not await fs._exists(folder)
    assert await _left(fs, root) == [*FILES[:3], *FILES[5:]]


async def test_empty_folder() -> None:
    memory = MemoryFileSystem(skip_instance_cache=True)
    memory.store, memory.pseudo_dirs = {}, ["", "/w", "/w/[a]", "/w/a"]
    assert (await _delete(to_async_fs(memory), "/w/[a]"))["deleted"]
    assert memory.pseudo_dirs == ["", "/w", "/w/a"]


async def test_what_is_still_there_is_not_reported_as_deleted() -> None:
    class KeepsAll(ObjectStore):
        async def _rm_file(self, path: str, **kwargs: Any) -> None:
            pass

    fs = KeepsAll()
    await fs._pipe_file("b/[id]", b"x")
    assert "not deleted" in (await _delete(fs, "b/[id]"))["error"]


@pytest.mark.skipif(sys.platform == "win32", reason="Links need a privilege there")
async def test_links_are_deleted_and_not_what_they_lead_to(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "keep").touch()
    (tmp_path / "[a]").mkdir()
    for link in ("[link]", "[a]/link"):
        (tmp_path / link).symlink_to(tmp_path / "real")
        name = link.split("/")[0]
        assert (await _delete(AsyncLocalFileSystem(), str(tmp_path / name), True))["deleted"]
        assert not (tmp_path / name).exists()
    assert (tmp_path / "real" / "keep").exists()
