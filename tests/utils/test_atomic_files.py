"""Locking a state file while it is changed."""

import os
import threading
from typing import TYPE_CHECKING

from upathtools import to_upath

from agentpool.utils.atomic_files import file_lock


if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_file_lock_keeps_others_waiting(tmp_path: Path) -> None:
    path = to_upath(tmp_path / "new" / "state.json")
    entered = threading.Event()

    def other() -> None:
        with file_lock(path):
            entered.set()

    thread = threading.Thread(target=other)
    with file_lock(path):
        thread.start()
        assert not entered.wait(0.2)
    thread.join(10)
    assert entered.is_set()
    assert not path.exists()


def test_file_lock_with_the_lock_file_of_another_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One that can only be read is locked all the same (or not at all), never an error."""
    path = to_upath(tmp_path / "state.json")
    with file_lock(path):
        pass
    [lock_file] = tmp_path.iterdir()
    os_open = os.open
    opened: list[int] = []

    def read_only(name: str, flags: int, mode: int = 0o777) -> int:
        if name == lock_file.as_posix() and flags & os.O_RDWR:
            raise PermissionError(name)
        opened.append(flags)
        return os_open(name, flags, mode)

    monkeypatch.setattr(os, "open", read_only)
    with file_lock(path):
        assert opened


def test_file_lock_that_cannot_be_opened(tmp_path: Path) -> None:
    (tmp_path / ".state.json.lock").mkdir()
    (tmp_path / "file").touch()
    entered = 0
    for path in (tmp_path / "state.json", tmp_path / "file" / "state.json"):
        with file_lock(to_upath(path)):
            entered += 1
    assert entered == 2


def test_file_lock_without_a_local_file() -> None:
    path = to_upath("memory://agentpool-lock-test/state.json")
    with file_lock(path), file_lock(path):
        assert not path.exists()
