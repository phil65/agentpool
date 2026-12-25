"""Ending a shell command ends the processes its shell started, too."""

import asyncio
import os
import shutil
import signal
import sys
from typing import TYPE_CHECKING

import pytest

from agentpool_server.opencode_v2_server.shells import ShellManager

from .conftest import create_session, messages, wait_for


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from httpx2 import AsyncClient

    from agentpool_server.opencode_v2_server.shells import ShellProcess


pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell commands")

# The child holds the output pipe: the command only ends once the child is gone
FOREGROUND = "(echo ready; sleep 30); echo done"
BACKGROUND = "(echo ready; sleep 30) &"


@pytest.fixture(autouse=True)
def posix_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHELL", "/bin/sh")


@pytest.fixture
async def manager() -> AsyncIterator[ShellManager]:
    shells = ShellManager(publish=lambda event, kind, directory: None)
    yield shells
    await shells.shutdown()


async def _start(manager: ShellManager, command: str, directory: Path) -> ShellProcess:
    """Start ``command`` and wait until its child runs (and a background one's shell exited)."""
    entry = await manager.start(command, directory=str(directory))

    async def child_runs() -> bool:
        assert entry.process is not None
        shell_exited = entry.process.returncode is not None
        return b"ready" in entry.output and (command != BACKGROUND or shell_exited)

    await wait_for(child_runs)
    assert entry.info.status == "running"
    return entry


@pytest.mark.parametrize("command", [FOREGROUND, BACKGROUND])
async def test_kill_ends_the_children(manager: ShellManager, tmp_path: Path, command: str) -> None:
    entry = await _start(manager, command, tmp_path)
    assert await manager.kill(entry.info.id)
    assert entry.done.is_set()
    assert entry.info.status == "killed"
    assert not await manager.kill(entry.info.id)  # Not running anymore


@pytest.mark.parametrize("command", [FOREGROUND, BACKGROUND])
async def test_remove_ends_the_children(
    manager: ShellManager, tmp_path: Path, command: str
) -> None:
    entry = await _start(manager, command, tmp_path)
    assert await manager.remove(entry.info.id)
    assert entry.done.is_set()


@pytest.mark.parametrize("command", [FOREGROUND, BACKGROUND])
async def test_shutdown_ends_the_children(
    manager: ShellManager, tmp_path: Path, command: str
) -> None:
    entry = await _start(manager, command, tmp_path)
    await manager.shutdown()
    assert entry.done.is_set()


async def test_timeout_ends_the_children(manager: ShellManager, tmp_path: Path) -> None:
    entry = await manager.start(FOREGROUND, directory=str(tmp_path), timeout=500)
    await asyncio.wait_for(entry.done.wait(), 10)
    assert entry.info.status == "timeout"


@pytest.mark.skipif(shutil.which("setsid") is None, reason="needs setsid")
@pytest.mark.parametrize("how", ["kill", "remove", "timeout"])
async def test_a_child_that_gets_away_does_not_hold_up_the_end(tmp_path: Path, how: str) -> None:
    kinds: list[str] = []
    manager = ShellManager(publish=lambda event, kind, directory: kinds.append(kind))
    # In a session of its own the child survives, with the output still open
    command = "setsid sh -c 'echo $$; exec sleep 30' & sleep 30"
    timeout = 500 if how == "timeout" else None
    entry = await manager.start(command, directory=str(tmp_path), timeout=timeout)

    async def child_runs() -> bool:
        return entry.output.endswith(b"\n")

    await wait_for(child_runs)
    try:
        if how == "timeout":
            await asyncio.wait_for(entry.done.wait(), 10)
        else:
            await getattr(manager, how)(entry.info.id)
        assert entry.done.is_set()
        assert entry.info.status == ("timeout" if how == "timeout" else "killed")
        assert kinds.count("shell.exited") == 1
    finally:
        os.kill(int(entry.output), signal.SIGKILL)


async def test_cancelled_shell_job_with_a_child_is_reported_killed(client: AsyncClient) -> None:
    sid = await create_session(client)
    await client.post(f"/api/session/{sid}/shell", json={"command": FOREGROUND})
    response = await client.get("/api/experimental/job", params={"sessionID": sid})
    (job,) = response.json()["data"]

    async def child_runs() -> bool:
        output = await client.get(f"/api/shell/{job['id']}/output")
        return "ready" in output.json()["data"]["output"]

    await wait_for(child_runs)
    response = await client.post(f"/api/experimental/job/{job['id']}/cancel")
    assert response.status_code == 204
    (shell,) = await messages(client, sid)
    assert shell["status"] == "killed"
