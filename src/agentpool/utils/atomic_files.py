"""Writing small state files so that readers and crashes never see half a file."""

from contextlib import contextmanager
import os
import stat
import sys
from typing import TYPE_CHECKING
import uuid

from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import Generator

    from upath import UPath


logger = get_logger(__name__)

LOCAL_PROTOCOLS = frozenset({"", "file", "local"})


@contextmanager
def file_lock(path: UPath) -> Generator[None]:
    """Keep other processes that use this lock from changing ``path`` meanwhile.

    For reading a file, changing it and writing it back: waiting for the lock blocks, so
    hold it only that long. It is on a file next to ``path`` (``.<name>.lock``, which
    stays), as :func:`atomic_write_text` replaces ``path`` itself. Files that are not
    local are not locked, nor (with a warning) those where it isn't possible: the lock file
    can't be opened, or the file system has no locks.
    """
    if path.protocol not in LOCAL_PROTOCOLS:
        yield
        return
    path = path.resolve()  # The same lock for a link to the file
    fd = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = _open_lock_file(path.with_name(f".{path.name}.lock").path)
        _lock(fd)
    except OSError as e:
        logger.warning("Could not lock file", path=str(path), error=str(e))
    try:
        yield
    finally:
        if fd is not None:
            os.close(fd)  # Releases the lock


def _open_lock_file(path: str) -> int:
    try:
        return os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    except PermissionError:  # Another user's: reading is enough to lock it (not on Windows)
        return os.open(path, os.O_RDONLY)


def _lock(fd: int) -> None:
    """Wait for the lock on an open file."""
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(fd, msvcrt.LK_LOCK, 1)  # Fails after 10 seconds
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX)


def atomic_write_text(path: UPath, text: str) -> None:
    """Write ``text`` to ``path`` through a temporary file that replaces it.

    Readers see the old content or the new one, never a truncated file (local file
    systems; other file systems replace as atomically as they can). A local file keeps its
    permissions, and a link to it stays one.
    """
    is_local = path.protocol in LOCAL_PROTOCOLS
    if is_local:
        path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        if is_local and path.exists():
            temp.touch()
            temp.chmod(stat.S_IMODE(path.stat().st_mode))
        temp.write_text(text, encoding="utf-8")
        temp.replace(path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
