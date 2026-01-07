"""Persistent REPL session using subprocess with JSON protocol."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Self

from agentpool.log import get_logger


logger = get_logger(__name__)

# Path to the subprocess worker script
_WORKER_SCRIPT = Path(__file__).parent / "_worker.py"


@dataclass
class REPLResult:
    """Result from executing code in the REPL."""

    success: bool
    """Whether execution succeeded without errors."""

    output: str = ""
    """Captured stdout/stderr output."""

    error: str | None = None
    """Error message if execution failed."""

    traceback: str | None = None
    """Full traceback if an exception occurred."""

    incomplete: bool = False
    """True if the input is incomplete (e.g., unclosed def/if)."""


@dataclass
class REPLSession:
    """Persistent Python REPL session running in a subprocess.

    Provides a killable, isolated REPL that maintains state between executions.
    Uses JSON protocol for communication.

    Example:
        ```python
        async with REPLSession() as repl:
            await repl.execute("x = 5")
            result = await repl.execute("x + 10")
            print(result.output)  # "15"
        ```
    """

    timeout: float = 30.0
    """Default timeout for code execution in seconds."""

    cwd: str | None = None
    """Working directory for the subprocess."""

    _proc: asyncio.subprocess.Process | None = field(default=None, init=False, repr=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)

    async def start(self) -> None:
        """Start the REPL subprocess."""
        if self._proc is not None and self._proc.returncode is None:
            return  # Already running

        self._proc = await asyncio.create_subprocess_exec(
            "python",
            str(_WORKER_SCRIPT),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.cwd,
        )
        logger.debug("Started REPL subprocess with PID %s", self._proc.pid)

    async def stop(self) -> None:
        """Stop the REPL subprocess."""
        if self._proc is None:
            return

        if self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=2.0)
            except TimeoutError:
                self._proc.kill()
                await self._proc.wait()

        logger.debug("Stopped REPL subprocess")
        self._proc = None

    async def restart(self) -> None:
        """Restart the REPL subprocess (clears all state)."""
        await self.stop()
        await self.start()

    async def execute(
        self,
        code: str,
        timeout: float | None = None,
    ) -> REPLResult:
        """Execute code in the REPL.

        Args:
            code: Python code to execute
            timeout: Timeout in seconds (uses default if not specified)

        Returns:
            REPLResult with output, errors, and status
        """
        if self._proc is None or self._proc.returncode is not None:
            await self.start()

        timeout = timeout if timeout is not None else self.timeout

        async with self._lock:
            return await self._execute_locked(code, timeout)

    async def _execute_locked(self, code: str, timeout: float) -> REPLResult:
        """Execute code while holding the lock."""
        assert self._proc is not None
        assert self._proc.stdin is not None
        assert self._proc.stdout is not None

        # Send request
        request = json.dumps({"code": code}) + "\n"
        self._proc.stdin.write(request.encode())
        await self._proc.stdin.drain()

        # Read response with timeout
        try:
            line = await asyncio.wait_for(
                self._proc.stdout.readline(),
                timeout=timeout,
            )
        except TimeoutError:
            logger.warning("REPL execution timed out after %ss, restarting", timeout)
            await self.restart()
            return REPLResult(
                success=False,
                error=f"Execution timed out after {timeout}s",
            )

        if not line:
            # Process died
            logger.warning("REPL subprocess died unexpectedly")
            await self.restart()
            return REPLResult(
                success=False,
                error="REPL subprocess died unexpectedly",
            )

        try:
            response = json.loads(line.decode())
        except json.JSONDecodeError as e:
            return REPLResult(
                success=False,
                error=f"Invalid response from REPL: {e}",
            )

        return REPLResult(
            success=response.get("ok", False),
            output=response.get("output", ""),
            error=response.get("error"),
            traceback=response.get("traceback"),
            incomplete=response.get("incomplete", False),
        )

    async def get_namespace_keys(self) -> list[str]:
        """Get list of variable names defined in the REPL namespace."""
        result = await self.execute(
            "__import__('json').dumps([k for k in dir() if not k.startswith('_')])"
        )
        if result.success and result.output:
            try:
                return json.loads(result.output.strip())
            except json.JSONDecodeError:
                pass
        return []

    async def __aenter__(self) -> Self:
        """Async context manager entry."""
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        await self.stop()
