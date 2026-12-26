"""Locks for tools that read a file, change it and write it back."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import os
import posixpath
from typing import TYPE_CHECKING

from fsspec.implementations.dirfs import DirFileSystem
from fsspec.implementations.local import LocalFileSystem
from upathtools.filesystems import UnionFileSystem


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from fsspec.asyn import AsyncFileSystem


@dataclass
class _FileLock:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    owner: asyncio.Task[object] | None = None
    users: int = 0
    """Tasks that hold it or wait for it: the last one takes it out of the table."""


_locks: dict[tuple[asyncio.AbstractEventLoop, str, str], _FileLock] = {}


@asynccontextmanager
async def file_lock(fs: AsyncFileSystem | None, path: str) -> AsyncGenerator[None]:
    """Be the only one that changes a file, among the tools of all agents and sessions.

    A model can send several calls for one file at once, and agents can share their files.
    Hold it from reading the file until it is written, but not while waiting for a model or a
    user: read the file again after that. A task that has the lock already just goes on.

    It works by the path, so files of the same name in two containers share a lock. Agents in
    other event loops (threads) are not waited for.

    Args:
        fs: The filesystem of the file (None: the local one)
        path: The path of the file in it
    """
    key = (asyncio.get_running_loop(), *file_key(fs, path))
    task = asyncio.current_task()
    entry = _locks.setdefault(key, _FileLock())
    if entry.owner is not None and entry.owner is task:
        yield
        return
    entry.users += 1
    try:
        async with entry.lock:
            entry.owner = task
            try:
                yield
            finally:
                entry.owner = None
    finally:
        entry.users -= 1
        if not entry.users:
            del _locks[key]


def file_key(fs: AsyncFileSystem | None, path: str) -> tuple[str, str]:
    """What names a file, however its path is written: the kind of filesystem and the path."""
    if fs is not None:
        fs, path = innermost_fs(fs, path)
    if fs is None or isinstance(fs, LocalFileSystem):
        local = path if fs is None else fs._strip_protocol(path)
        return "file", os.path.normcase(os.path.realpath(local))
    protocol = fs.protocol if isinstance(fs.protocol, str) else fs.protocol[0]
    return protocol, posixpath.normpath(f"/{fs._strip_protocol(path)}".replace("//", "/"))


def innermost_fs(fs: AsyncFileSystem, path: str) -> tuple[AsyncFileSystem, str]:
    """The filesystem that has the file, and its path there, if ``fs`` is a view of others."""
    while True:
        match fs:
            case DirFileSystem():
                fs, path = fs.fs, fs._join(path)
            case UnionFileSystem():
                mounted, path = fs._get_fs_and_path(path)
                if mounted is fs:  # Its root, which lists the mounts
                    return fs, path
                fs = mounted
            case _:
                return fs, path
