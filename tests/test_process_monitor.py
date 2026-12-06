"""A subprocess exiting during an operation is reported as its exit (BACKLOG flake)."""

import asyncio
from typing import Any

import pytest

from agentpool.utils.subprocess_utils import SubprocessError, run_with_process_monitor


class _ExitingProcess:
    """Exits; ``wait()`` returns a moment after its pipes closed."""

    stderr = None

    def __init__(self, delay: float) -> None:
        self.returncode: int | None = None
        self._delay = delay

    async def wait(self) -> int:
        await asyncio.sleep(self._delay)
        self.returncode = 1
        return 1


async def _reads_eof() -> None:
    raise ConnectionError("Connection closed: remote end sent EOF")


async def test_an_exit_seen_first_as_eof_is_the_process_exit() -> None:
    process: Any = _ExitingProcess(delay=0.05)
    with pytest.raises(SubprocessError) as exc_info:
        await run_with_process_monitor(process, _reads_eof, context="initialization")
    assert exc_info.value.returncode == 1
    assert isinstance(exc_info.value.__cause__, ConnectionError)


async def test_an_operation_failing_while_the_process_runs_keeps_its_error() -> None:
    process: Any = _ExitingProcess(delay=60)
    with pytest.raises(ConnectionError):
        await run_with_process_monitor(process, _reads_eof, context="initialization")
