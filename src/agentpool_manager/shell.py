"""Shell management for embedded terminals."""

from __future__ import annotations

import asyncio
import codecs
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
import fcntl
import os
import platform
import pty
import struct
import termios
from typing import TYPE_CHECKING

from textual import log
from textual.message import Message

from agentpool_manager.shell_read import shell_read
from agentpool_manager.terminal import Terminal


if TYPE_CHECKING:
    from textual.widget import Widget


IS_MACOS = platform.system() == "Darwin"


def resize_pty(fd: int, cols: int, rows: int) -> None:
    """Resize the pseudo-terminal."""
    try:
        size = struct.pack("HHHH", rows, cols, 0, 0)
        fcntl.ioctl(fd, termios.TIOCSWINSZ, size)
    except OSError:
        pass


@dataclass
class CurrentWorkingDirectoryChanged(Message):
    """Current working directory has changed in shell."""

    path: str


@dataclass
class ShellFinished(Message):
    """The shell finished."""


class Shell:
    """Manages a shell process attached to a PTY."""

    def __init__(
        self,
        parent: Widget,
        working_directory: str,
        command: str = "",
        start: str = "",
        hide_start: bool = True,
        on_new_terminal: Callable[[], Awaitable[Terminal]] | None = None,
    ) -> None:
        self.parent = parent
        self.working_directory = working_directory
        self.command = command or os.environ.get("SHELL", "sh")
        self.shell_start = start
        self.hide_start = hide_start
        self._on_new_terminal = on_new_terminal

        self.terminal: Terminal | None = None
        self.master: int | None = None
        self._task: asyncio.Task | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._finished: bool = False
        self._ready_event: asyncio.Event = asyncio.Event()
        self._hide_echo: set[bytes] = set()
        self._hide_output = hide_start
        self._pid: int | None = None

    @property
    def is_finished(self) -> bool:
        return self._finished

    def _is_busy(self) -> bool:
        """Check if the shell is busy."""
        if self._pid is None:
            return False
        try:
            import psutil

            shell_process = psutil.Process(self._pid)
            children = shell_process.children(recursive=True)
        except Exception:
            return False
        return bool(children)

    async def is_busy(self) -> bool:
        """Is there a process running in the shell?"""
        return await asyncio.to_thread(self._is_busy)

    async def wait_for_ready(self) -> None:
        await self._ready_event.wait()

    async def send(self, command: str, width: int, height: int) -> None:
        """Send a command to the shell."""
        await self._ready_event.wait()
        if self.master is None:
            return

        if self.terminal is not None:
            self.terminal.finalize()
            self.terminal = None

        try:
            await asyncio.to_thread(resize_pty, self.master, width, max(height, 1))
        except OSError:
            pass

        get_pwd_command = f"{command};" + r'printf "\e]2025;$(pwd);\e\\"' + "\n"
        await self.write(get_pwd_command, hide_echo=True)

    async def send_input(self, text: str, paste: bool = False) -> None:
        """Send input text to the shell."""
        await self._ready_event.wait()
        if self.master is None:
            return
        if paste and self.terminal is not None and self.terminal.state.bracketed_paste:
            text = f"\x1b[200~{text}\x1b[201~"
        await self.write(f"{text}\n", hide_echo=True)

    def start(self) -> None:
        """Start the shell process."""
        assert self._task is None
        self._task = asyncio.create_task(self.run(), name=repr(self))
        log("shell starting")

    async def interrupt(self) -> None:
        """Interrupt the running command."""
        await self.write(b"\x03")

    def update_size(self, width: int, height: int) -> None:
        """Update the size of the shell PTY."""
        if self.master is None:
            return
        with suppress(OSError):
            resize_pty(self.master, width, max(height, 1))

    async def write(
        self, text: str | bytes, hide_echo: bool = False, hide_output: bool = False
    ) -> int:
        """Write to the shell stdin."""
        if self.master is None:
            return 0
        text_bytes = text.encode("utf-8", "ignore") if isinstance(text, str) else text

        if hide_echo:
            for line in text_bytes.split(b"\n"):
                if line:
                    self._hide_echo.add(line)
        try:
            result = await asyncio.to_thread(os.write, self.master, text_bytes)
        except OSError:
            return 0
        self._hide_output = hide_output
        return result

    async def _create_terminal(self) -> Terminal:
        """Create a new terminal widget."""
        if self._on_new_terminal:
            return await self._on_new_terminal()
        # Default: create a basic terminal
        terminal = Terminal()
        return terminal

    async def run(self) -> None:
        """Main shell run loop."""
        current_directory = self.working_directory

        master, slave = pty.openpty()
        self.master = master

        flags = fcntl.fcntl(master, fcntl.F_GETFL)
        fcntl.fcntl(master, fcntl.F_SETFL, flags | os.O_NONBLOCK)

        env = os.environ.copy()
        env["FORCE_COLOR"] = "1"
        env["TTY_COMPATIBLE"] = "1"
        env["TERM"] = "xterm-256color"
        env["COLORTERM"] = "truecolor"
        env["CLICOLOR"] = "1"

        command = self.command

        def setup_pty():
            os.setsid()
            fcntl.ioctl(slave, termios.TIOCSCTTY, 0)

        try:
            _process = await asyncio.create_subprocess_shell(
                command,
                stdin=slave,
                stdout=slave,
                stderr=slave,
                env=env,
                cwd=current_directory,
                preexec_fn=setup_pty,
            )
        except Exception as error:
            log.error(f"Unable to start shell: {error}")
            return
        self._pid = _process.pid

        os.close(slave)
        BUFFER_SIZE = 64 * 1024
        reader = asyncio.StreamReader(BUFFER_SIZE)
        protocol = asyncio.StreamReaderProtocol(reader)

        loop = asyncio.get_event_loop()
        await loop.connect_read_pipe(lambda: protocol, os.fdopen(master, "rb", 0))

        self._ready_event.set()

        if shell_start := self.shell_start.strip():
            if not shell_start.endswith("\n"):
                shell_start += "\n"
            await self.write(shell_start, hide_echo=False, hide_output=self.hide_start)

        unicode_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

        while True:
            data = await shell_read(reader, BUFFER_SIZE)

            for string_bytes in list(self._hide_echo):
                if string_bytes in data:
                    remove_start = data.index(string_bytes)
                    try:
                        next_line = data.index(b"\n", remove_start + len(string_bytes))
                    except ValueError:
                        data = data.replace(string_bytes, b"\x1b[2K")
                    else:
                        data = data[:remove_start] + b"\x1b[2K" + data[next_line + 1 :]
                    self._hide_echo.discard(string_bytes)

            if line := unicode_decoder.decode(data, final=not data):
                if self.terminal is None or self.terminal.is_finalized:
                    self.terminal = await self._create_terminal()
                    self.terminal.set_write_to_stdin(self.write)

                terminal_updated = await self.terminal.write(line, hide_output=self._hide_output)
                if terminal_updated and not self.terminal.display:
                    if (
                        self.terminal.alternate_screen
                        or not self.terminal.state.scrollback_buffer.is_blank
                    ):
                        self.terminal.display = True

                new_directory = self.terminal.current_directory
                if new_directory and new_directory != current_directory:
                    current_directory = new_directory
                    self.parent.post_message(CurrentWorkingDirectoryChanged(current_directory))

            if (
                self.terminal is not None
                and self.terminal.is_finalized
                and self.terminal.state.scrollback_buffer.is_blank
            ):
                self.terminal.finalize()
                self.terminal = None

            if not data:
                break

        self.master = None
        self._finished = True
        self.parent.post_message(ShellFinished())

    async def stop(self) -> None:
        """Stop the shell process."""
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

        if self._pid:
            try:
                os.kill(self._pid, 15)  # SIGTERM
            except OSError:
                pass

        if self.master is not None:
            try:
                os.close(self.master)
            except OSError:
                pass
            self.master = None
