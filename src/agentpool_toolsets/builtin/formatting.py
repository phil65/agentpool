"""Formats a file where it is, with the tools of an execution environment."""

from pathlib import Path, PurePath, PurePosixPath
import re
import shlex
import shutil
from typing import TYPE_CHECKING, Self
import uuid

import anyio
from exxec import ExecutionEnvironment, LocalExecutionEnvironment
from fsspec.implementations.dirfs import DirFileSystem  # type: ignore[import-untyped]

from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from types import TracebackType

    from anyenv.language_formatters import (
        FormatResult,
        FormatterRegistry,
        LanguageFormatter,
        LintResult,
    )
    from exxec.events import ExecutionEvent
    from exxec.models import ExecutionResult
    from fsspec.asyn import AsyncFileSystem  # type: ignore[import-untyped]

logger = get_logger(__name__)

# File extensions the tools know but the formatter registry doesn't
EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".mts": "typescript",
    ".cts": "typescript",
}

# The extension of languages whose name isn't one ("yaml", "tsx", "rb", ... are)
LANGUAGE_TO_EXTENSION: dict[str, str] = {
    "python": ".py",
    "python3": ".py",
    "javascript": ".js",
    "typescript": ".ts",
    "rust": ".rs",
    "golang": ".go",
    "c++": ".cpp",
    "ruby": ".rb",
    "kotlin": ".kt",
    "elixir": ".ex",
    "rhtml": ".erb",
    "rlang": ".r",
    "splus": ".r",
}

# Clippy only checks whole crates, and its fixes change other files than the given one.
PROJECT_LINTERS = {"rustfmt"}

# Biome ends with an error if the project's settings exclude the file (or turn a part off)
NOTHING_DONE = "No files were processed in the specified paths"

BOM = b"\xef\xbb\xbf"
ANSI_CODES = re.compile(r"\x1b\[[0-9;]*m")
MAX_OUTPUT = 5000


class FormattingError(Exception):
    """A tool failed: the file is as it was before."""


class NothingWrittenError(FormattingError):
    """The formatter refused the file, so it hasn't written anything."""


class ToolShell(ExecutionEnvironment):
    """The agent's environment, for the commands of anyenv's formatters.

    The formatters open and close their environment for every command. Closing the
    agent's own would end its processes, or the container.
    """

    def __init__(self, env: ExecutionEnvironment) -> None:
        super().__init__(cwd=env.cwd)
        self._env = env
        self.last_result: ExecutionResult | None = None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        pass

    async def execute_command(
        self, command: str, *, timeout: float | None = None
    ) -> ExecutionResult:
        """Run a command of a formatter, quoted for the shell it runs in."""
        # Fixes that may change what the code does are up to the project's settings.
        argv = [arg for arg in shlex.split(command) if arg != "--unsafe-fixes"]
        if argv[:3] == ["uv", "run", "ruff"]:  # Else it ignores "exclude" for a given file
            argv.insert(4, "--force-exclude")
        try:
            windows = self._env.os_type == "Windows"
        except RuntimeError:  # environment not entered yet
            windows = False
        # (list2cmdline only quotes spaces, but file names can also contain e.g. "&")
        command = " ".join(f'"{arg}"' for arg in argv) if windows else shlex.join(argv)
        self.last_result = await self._env.execute_command(command, timeout=timeout)
        return self.last_result

    async def execute(self, code: str) -> ExecutionResult:
        return await self._env.execute(code)

    def stream_code(self, code: str) -> AsyncIterator[ExecutionEvent]:
        return self._env.stream_code(code)

    def stream_command(
        self, command: str, *, timeout: float | None = None
    ) -> AsyncIterator[ExecutionEvent]:
        return self._env.stream_command(command, timeout=timeout)


def find_formatter(
    registry: FormatterRegistry, path: str, text: str, language: str | None
) -> tuple[LanguageFormatter, str | None] | None:
    """Find the formatter of a file.

    The tools choose the syntax by the file's name, so that comes before `language`.

    Returns:
        The formatter, and the extension a copy of the file needs for it if the file's
        own name doesn't tell the language. None if there is no formatter.
    """
    suffix = PurePath(path).suffix.lower()
    if formatter := registry.get_formatter(Path(path)):
        return formatter, None
    known = EXTENSION_TO_LANGUAGE.get(suffix)
    if known and (formatter := registry.get_formatter_by_language(known)):
        return formatter, None
    if not language and not suffix:  # e.g. a script with a shebang
        language = registry.detect_language_from_content(text)
    if not language or not (formatter := registry.get_formatter_by_language(language)):
        return None
    language = language.lower()
    extension = f".{language}"
    if extension not in formatter.extensions:
        if language not in LANGUAGE_TO_EXTENSION:
            return None
        extension = LANGUAGE_TO_EXTENSION[language]
    return formatter, extension


def _shell_path(env: ExecutionEnvironment, fs: AsyncFileSystem, path: str) -> Path:
    """The path by which a command in the environment reaches a file of its filesystem."""
    if isinstance(env, LocalExecutionEnvironment):
        local = Path(fs._join(path) if isinstance(fs, DirFileSystem) else path).absolute()
        return local.resolve() if local.is_symlink() else local  # Prettier refuses links
    if isinstance(fs, DirFileSystem):  # a directory shared with a container, its cwd
        return Path(path.lstrip("/"))
    return Path(path)


def _keep_encoding(original: bytes, result: bytes) -> bytes:
    """Give a result the byte order mark and the CRLF line ends the file had."""
    if original.startswith(BOM) and not result.startswith(BOM):
        result = BOM + result
    line_ends = original.count(b"\n")
    if line_ends and original.count(b"\r\n") == line_ends and b"\r\n" not in result:
        result = result.replace(b"\n", b"\r\n")
    return result


class FileFormatter:
    """Formats and lints a file in place, with the settings of its project."""

    def __init__(self, env: ExecutionEnvironment, fs: AsyncFileSystem) -> None:
        from anyenv.language_formatters import FormatterRegistry

        self._env = env
        self._fs = fs
        self._shell = ToolShell(env)
        self.registry = FormatterRegistry(self._shell)
        self.registry.register_default_formatters()

    async def format_file(
        self, path: str, original: bytes, formatter: LanguageFormatter, extension: str | None
    ) -> tuple[bool, str | None]:
        """Format and lint a file, and save the result with the linter's fixes.

        Args:
            path: The file, in the environment's filesystem
            original: Its content
            formatter: The formatter to use
            extension: If set, a copy with this extension beside the file is formatted

        Returns:
            Whether the file changed, and the issues the linter still finds (None: not linted)

        Raises:
            FormattingError: If a tool fails. The file is as it was before.
        """
        if extension is None:
            try:
                result, issues = await self._run(path, formatter)
                await self._save(path, _keep_encoding(original, result), result)
            except NothingWrittenError:  # what differs now is somebody else's work
                raise
            except BaseException:  # also if cancelled: a tool may have been writing
                with anyio.CancelScope(shield=True):
                    await self._restore(path, original)
                raise
        else:
            name = PurePosixPath(path.replace("\\", "/")).name
            copy_name = f"{name}_{uuid.uuid4().hex[:8]}{extension}"
            copy = path[: len(path) - len(name)] + copy_name
            try:
                await self._fs._pipe_file(copy, original)
                if isinstance(self._env, LocalExecutionEnvironment):  # ruff checks if executable
                    shutil.copymode(
                        _shell_path(self._env, self._fs, path),
                        _shell_path(self._env, self._fs, copy),
                    )
                result, issues = await self._run(copy, formatter)
            except FormattingError as e:
                raise FormattingError(str(e).replace(copy_name, name)) from None
            finally:
                with anyio.CancelScope(shield=True):
                    await self._remove(copy)
            issues = issues and issues.replace(copy_name, name)
            await self._save(path, _keep_encoding(original, result), original)
        return _keep_encoding(original, result) != original, issues

    async def _restore(self, path: str, original: bytes) -> None:
        try:
            await self._save(path, original, await self._read(path))
        except FileNotFoundError:  # somebody removed it meanwhile
            logger.debug("The file to restore is gone", path=path)

    async def _run(self, path: str, formatter: LanguageFormatter) -> tuple[bytes, str | None]:
        """Run the tools on a file. Returns its content and the issues that are left."""
        target = _shell_path(self._env, self._fs, path)
        try:
            await self._format(formatter, target)
        except FormattingError as e:
            run = self._shell.last_result
            if run and run.exit_code in range(1, 126) and run.error_type != "TimeoutError":
                raise NothingWrittenError(str(e)) from None  # e.g. a syntax error
            raise
        formatted = await self._read(path)
        if formatter.command in PROJECT_LINTERS:
            return formatted, None
        issues = await self._lint(formatter, target, fix=True)
        if await self._read(path) != formatted:
            await self._format(formatter, target)  # e.g. the blank lines after removed imports
            if issues:  # their line numbers can be others now
                issues = await self._lint(formatter, target, fix=False)
        return await self._read(path), issues

    async def _format(self, formatter: LanguageFormatter, target: Path) -> None:
        self._shell.last_result = None
        result = await formatter.format(target)
        if not result.success and not self._nothing_done():
            msg = f"format: {self._output(result)}"
            raise FormattingError(msg)

    def _nothing_done(self) -> bool:
        """Whether the project's settings kept the tool from working on the file."""
        run = self._shell.last_result
        return run is not None and NOTHING_DONE in f"{run.stdout}{run.stderr}"

    async def _lint(self, formatter: LanguageFormatter, target: Path, *, fix: bool) -> str | None:
        """Lint a file. Returns the issues that are left, an empty string if there are none.

        None if the project's settings exclude it from linting.
        """
        self._shell.last_result = None
        result = await formatter.lint(target, fix=fix)
        if result.success:
            return ""
        if self._nothing_done():
            return None
        run = self._shell.last_result
        if run is not None and run.exit_code != 1:  # 1: issues found. Others: didn't work
            msg = f"lint: {self._output(result)}"
            raise FormattingError(msg)
        return self._output(result)

    def _output(self, result: FormatResult | LintResult) -> str:
        """What a tool that wasn't successful printed."""
        run = self._shell.last_result
        # Released versions of anyenv drop the output of a command that failed.
        parts = [result.output, result.errors] if run is None else [run.stdout, run.stderr]
        text = "\n".join(part.strip() for part in parts if part and part.strip())
        if not text:
            text = (run.error if run else None) or result.error_type or "unknown error"
        text = ANSI_CODES.sub("", text)
        return text if len(text) <= MAX_OUTPUT else f"{text[:MAX_OUTPUT]}\n[... truncated]"

    async def _read(self, path: str) -> bytes:
        content: bytes | str = await self._fs._cat_file(path)
        return content.encode() if isinstance(content, str) else content

    async def _save(self, path: str, content: bytes, current: bytes) -> None:
        """Write a file if it doesn't have this content yet."""
        if content != current:
            await self._fs._pipe_file(path, content)

    async def _remove(self, path: str) -> None:
        try:
            await self._fs._rm_file(path)
        except FileNotFoundError:
            pass
        except Exception:
            logger.warning("Can't remove the temporary copy", path=path, exc_info=True)
