"""Writing small state files so that readers and crashes never see half a file."""

from contextlib import contextmanager
import errno
import os
from pathlib import Path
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
    local = Path(path.path).resolve()  # The same lock for a link to the file
    fd = None
    try:
        try:
            local.parent.mkdir(parents=True, exist_ok=True)
            fd = _open_lock_file(local.with_name(f".{local.name}.lock"))
            _lock(fd)
        except OSError as e:
            logger.warning("Could not lock file", path=str(path), error=str(e))
        yield
    finally:
        if fd is not None:
            os.close(fd)  # Releases the lock


def _open_lock_file(path: Path) -> int:
    try:
        return os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    except PermissionError:  # Another user's: reading is enough to lock it (not on Windows)
        return os.open(path, os.O_RDONLY)


def _lock(fd: int) -> None:
    """Wait for the lock on an open file."""
    if sys.platform == "win32":
        import msvcrt

        while True:
            try:
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            except OSError as e:
                if e.errno != errno.EDEADLK:  # It gives up after 10 seconds
                    raise
            else:
                return
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX)


def atomic_write_text(path: UPath, text: str) -> None:
    """Write ``text`` to ``path``, a local file through a temporary one that replaces it.

    Readers of a local file see the old content or the new one, never a truncated file, also
    after a crash. It keeps its permissions, and a link to it stays one. Other file systems
    write as atomically as they can.
    """
    if path.protocol not in LOCAL_PROTOCOLS:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return
    local = Path(path.path).resolve()
    local.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(local.stat().st_mode) if local.exists() else None
    temp = local.with_name(f".{local.name}.{uuid.uuid4().hex[:8]}.tmp")
    # Nobody else can open it before it has the permissions of the file
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666 if mode is None else 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            if mode is not None and sys.platform != "win32":
                os.fchmod(fd, mode)
            os.fsync(fd)
        temp.replace(local)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
