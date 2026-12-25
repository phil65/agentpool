"""Locking a state file while it is changed."""

import threading
from typing import TYPE_CHECKING

from upathtools import to_upath

from agentpool.utils.atomic_files import file_lock


if TYPE_CHECKING:
    from pathlib import Path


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


def test_file_lock_without_a_local_file() -> None:
    path = to_upath("memory://agentpool-lock-test/state.json")
    with file_lock(path), file_lock(path):
        assert not path.exists()
