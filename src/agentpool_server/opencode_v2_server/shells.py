"""Background shell commands (``/api/shell`` and ``session.shell``)."""

import asyncio
import contextlib
from dataclasses import dataclass, field
import os
import shutil
import signal
import sys
from typing import TYPE_CHECKING, Any, Literal

from agentpool.log import get_logger
from agentpool.utils import identifiers
from agentpool.utils.time_utils import now_ms
from agentpool_server.opencode_v2_server.events import build_event
from opencode_v2_sdk.models import (
    ExperimentalJobUpdated,
    ExperimentalJobUpdatedData,
    JobShell,
    JobTime,
    ShellCreated,
    ShellCreatedData,
    ShellDeleted,
    ShellDeletedData,
    ShellExited,
    ShellExitedData,
    ShellInfo,
    ShellInfoTime,
    ShellOutputResponseData,
)


if TYPE_CHECKING:
    from collections.abc import Callable

    from pydantic import BaseModel


logger = get_logger(__name__)

MAX_OUTPUT_BYTES = 1_000_000
"""Output kept per shell; older output is dropped (and reported as truncated)."""

END_GRACE_SECONDS = 2.0
"""How long to wait for the output of a killed shell to end."""

type ShellStatus = Literal["running", "exited", "timeout", "killed"]


def default_shell() -> str:
    """The user's shell (falls back to /bin/sh)."""
    return os.environ.get("SHELL") or shutil.which("bash") or "/bin/sh"


async def _kill_tree(process: asyncio.subprocess.Process) -> None:
    """Kill a shell and what it started (also when the shell itself exited already)."""
    if sys.platform != "win32":
        # macOS: PermissionError for a group that only has zombies left
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
        return
    try:
        killer = await asyncio.create_subprocess_exec(
            "taskkill",
            "/T",
            "/F",
            "/PID",
            str(process.pid),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await killer.wait()
    except OSError:  # No taskkill: at least the shell itself
        with contextlib.suppress(ProcessLookupError):
            process.kill()


async def _end(process: asyncio.subprocess.Process) -> None:
    """Kill a shell with what it started and wait for its exit.

    ``process.wait()`` returns once the output ended, too. A child that got away (it has its
    own session, or taskkill missed it) may hold the output open for as long as it runs.
    """
    await _kill_tree(process)
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(process.wait(), END_GRACE_SECONDS)


@dataclass
class ShellProcess:
    """A running or finished shell command."""

    info: ShellInfo
    directory: str
    output: bytearray = field(default_factory=bytearray)
    dropped: int = 0
    """Bytes dropped from the front of ``output`` (keeps cursors absolute)."""
    process: asyncio.subprocess.Process | None = None
    done: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None
    ending: bool = False
    """``task`` stopped waiting for the output. Cancelling it now would lose the end."""

    @property
    def size(self) -> int:
        """Total output size in bytes (including dropped output)."""
        return self.dropped + len(self.output)

    def append(self, chunk: bytes) -> None:
        """Append output, dropping old output beyond the size limit."""
        self.output.extend(chunk)
        overflow = len(self.output) - MAX_OUTPUT_BYTES
        if overflow > 0:
            del self.output[:overflow]
            self.dropped += overflow

    def read(self, cursor: int = 0, limit: int | None = None) -> ShellOutputResponseData:
        """Output from an absolute byte cursor."""
        start = max(cursor - self.dropped, 0)
        end = len(self.output) if limit is None else min(len(self.output), start + limit)
        chunk = bytes(self.output[start:end])
        return ShellOutputResponseData(
            output=chunk.decode(errors="replace"),
            cursor=self.dropped + end,
            size=self.size,
            truncated=cursor < self.dropped,
        )

    def job(self) -> JobShell | None:
        """The shell as an OpenCode job, if a session started it (``sessionID`` metadata)."""
        owner = self.info.metadata.get("sessionID")
        if not isinstance(owner, str):
            return None
        status: Literal["running", "completed", "error", "cancelled"]
        match self.info.status:
            case "running":
                status = "running"
            case "exited":
                status = "completed" if self.info.exit == 0 else "error"
            case "timeout":
                status = "error"
            case "killed":
                status = "cancelled"
        return JobShell(
            id=self.info.id,
            session_id=owner,
            status=status,
            title=self.info.command,
            time=JobTime(started=self.info.time.started, completed=self.info.time.completed),
            shell_id=self.info.id,
            command=self.info.command,
        )


@dataclass
class ShellManager:
    """Runs and tracks background shell commands."""

    publish: Callable[[BaseModel, str, str], None]
    """Publishes ``(event, event_type, directory)``."""
    shells: dict[str, ShellProcess] = field(default_factory=dict)

    async def start(
        self,
        command: str,
        *,
        directory: str,
        cwd: str | None = None,
        timeout: int | None = None,
        metadata: dict[str, Any] | None = None,
        shell_id: str | None = None,
        env: dict[str, str] | None = None,
        on_exit: Callable[[ShellProcess], None] | None = None,
    ) -> ShellProcess:
        """Start a shell command in the background.

        Args:
            command: Command line
            directory: Location directory (default working directory)
            cwd: Working directory override
            timeout: Timeout in milliseconds
            metadata: Client metadata stored on the shell
            shell_id: Optional explicit ID
            env: Extra environment variables
            on_exit: Callback once the process finished
        """
        shell = default_shell()
        sid = shell_id or identifiers.ascending("shell")
        workdir = cwd or directory
        process = await asyncio.create_subprocess_exec(
            shell,
            "-c",
            command,
            cwd=workdir,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            stdin=asyncio.subprocess.DEVNULL,
            env={**os.environ, **env} if env else None,
            start_new_session=True,  # Its own process group, for _kill_tree
        )
        info = ShellInfo(
            id=sid,
            status="running",
            command=command,
            cwd=workdir,
            shell=shell,
            file=shell,
            pid=process.pid,
            metadata=metadata or {},
            time=ShellInfoTime(started=now_ms()),
        )
        entry = ShellProcess(info=info, directory=directory, process=process)
        self.shells[sid] = entry
        self.publish(
            _event(ShellCreated, ShellCreatedData(info=info), directory), "shell.created", directory
        )
        self._publish_job(entry)
        entry.task = asyncio.create_task(self._run(entry, timeout, on_exit), name=f"shell-{sid}")
        return entry

    async def _run(
        self,
        entry: ShellProcess,
        timeout: int | None,
        on_exit: Callable[[ShellProcess], None] | None,
    ) -> None:
        process = entry.process
        assert process is not None
        assert process.stdout is not None
        status: ShellStatus = "exited"

        async def pump() -> None:
            assert process.stdout is not None
            while chunk := await process.stdout.read(65536):
                entry.append(chunk)

        try:
            await asyncio.wait_for(pump(), timeout=timeout / 1000 if timeout else None)
            await process.wait()
        except TimeoutError:
            status = "timeout"
            entry.ending = True
            await _end(process)
        except asyncio.CancelledError:
            status = "killed"
            entry.ending = True
            await _end(process)
        if entry.info.status == "killed":
            status = "killed"
        exit_code = process.returncode
        entry.info = entry.info.model_copy(
            update={
                "status": status,
                "exit": float(exit_code) if exit_code is not None else None,
                "time": entry.info.time.model_copy(update={"completed": now_ms()}),
            }
        )
        entry.done.set()
        data = ShellExitedData(id=entry.info.id, exit=entry.info.exit, status=status)
        self.publish(_event(ShellExited, data, entry.directory), "shell.exited", entry.directory)
        self._publish_job(entry)
        if on_exit is not None:
            on_exit(entry)

    def _publish_job(self, entry: ShellProcess) -> None:
        """Publish ``experimental.job.updated`` for a shell a session started."""
        if (job := entry.job()) is None:
            return
        data = ExperimentalJobUpdatedData(info=job)
        event = _event(ExperimentalJobUpdated, data, entry.directory)
        self.publish(event, "experimental.job.updated", entry.directory)

    def get(self, shell_id: str) -> ShellProcess | None:
        """A tracked shell."""
        return self.shells.get(shell_id)

    async def kill(self, shell_id: str) -> bool:
        """Kill a running shell, keeping it (status ``killed``). False if it isn't running."""
        entry = self.shells.get(shell_id)
        if entry is None or entry.process is None or entry.done.is_set():
            return False
        await self._stop(entry, entry.process)
        return True

    async def _stop(self, entry: ShellProcess, process: asyncio.subprocess.Process) -> None:
        """End a running shell with status ``killed`` and wait until that is published."""
        entry.info = entry.info.model_copy(update={"status": "killed"})
        await _kill_tree(process)
        if entry.task is None:
            return
        _, pending = await asyncio.wait({entry.task}, timeout=END_GRACE_SECONDS)
        if pending:  # The output is still open, see _end
            if not entry.ending:
                entry.ending = True
                entry.task.cancel()
            await asyncio.wait(pending, timeout=5)

    async def remove(self, shell_id: str) -> bool:
        """Kill (if running) and forget a shell."""
        entry = self.shells.pop(shell_id, None)
        if entry is None:
            return False
        if entry.process is not None and not entry.done.is_set():
            await self._stop(entry, entry.process)
        data = ShellDeletedData(id=shell_id)
        self.publish(_event(ShellDeleted, data, entry.directory), "shell.deleted", entry.directory)
        return True

    async def shutdown(self) -> None:
        """Kill all running shells."""
        for shell_id in list(self.shells):
            entry = self.shells[shell_id]
            if entry.process is not None and not entry.done.is_set():
                await _kill_tree(entry.process)
        tasks = [e.task for e in self.shells.values() if e.task is not None]
        if tasks:
            await asyncio.wait(tasks, timeout=5)


def _event[E: BaseModel](event_cls: type[E], data: BaseModel, directory: str) -> E:
    return build_event(event_cls, data, directory=directory)
