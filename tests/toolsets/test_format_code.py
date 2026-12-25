"""format_code: formats the file itself, and never leaves it worse than it was."""

import asyncio
import os
from pathlib import Path
import shlex
import shutil
from types import SimpleNamespace
from typing import TYPE_CHECKING, Self, cast

from anyenv.language_formatters import LanguageFormatter
import anyio
from exxec import ExecutionResult, LocalExecutionEnvironment
from fsspec.implementations.dirfs import DirFileSystem
import pytest
from upathtools.filesystems import AsyncLocalFileSystem

from agentpool_toolsets.builtin.code import CodeTools


if TYPE_CHECKING:
    from collections.abc import Callable

    from exxec.base import OSType

    from agentpool.agents.context import AgentContext

CLEAN = (0, "")


class ToolEnv(LocalExecutionEnvironment):
    """An environment in which `run` stands for the formatters: (arguments, file) -> result."""

    def __init__(self, root: Path, run: Callable[[list[str], Path], tuple[int, str]], **kwargs):
        super().__init__(cwd=str(root), **kwargs)
        self._os_type = "Linux"  # the quoting of the commands, for shlex
        self._root = root
        self._run = run
        self.commands: list[list[str]] = []
        self.opened = False

    async def __aenter__(self) -> Self:
        self.opened = True
        return self

    async def execute_command(self, command: str, *, timeout: float | None = None):
        *args, file = shlex.split(command)
        self.commands.append([*args, file])
        code, output = self._run(args, self._root / file)
        return ExecutionResult(
            result=output if code == 0 else None,
            duration=0.0,
            success=code == 0,
            error_type=None if code == 0 else "CommandError",
            stdout=output,
            exit_code=code,
        )


def is_formatting(args: list[str]) -> bool:
    return "lint" not in args and any(arg in args for arg in ("format", "--write", "-i"))


def squeeze(args: list[str], file: Path) -> tuple[int, str]:
    """A formatter that removes double spaces, CRLF and byte order marks, and a happy linter."""
    if is_formatting(args):
        content = file.read_bytes().removeprefix(b"\xef\xbb\xbf")
        file.write_bytes(content.replace(b"  ", b" ").replace(b"\r\n", b"\n"))
    return CLEAN


async def format_code(env: LocalExecutionEnvironment, path: str, language: str | None = None):
    context = cast("AgentContext", SimpleNamespace(agent=SimpleNamespace(env=env)))
    return await CodeTools().format_code(context, path, language)


@pytest.mark.parametrize("give_language", [True, False])
@pytest.mark.parametrize(
    ("name", "language", "tool"),
    [
        ("app.yaml", "yaml", "prettier"),
        ("a.css", "css", "prettier"),
        ("a.md", "markdown", "prettier"),
        ("a.json", "json", "biome"),
        ("a.mjs", "javascript", "biome"),
        ("a.cpp", "cpp", "clang-format"),
        ("a.py", "python", "uv"),
    ],
)
async def test_formats_the_file_itself(
    tmp_path: Path, name: str, language: str, tool: str, give_language: bool
):
    file = tmp_path / name
    file.write_bytes(b"a:  1\nb:  2\n")
    env = ToolEnv(tmp_path, squeeze)
    result = await format_code(env, name, language if give_language else None)
    assert result.startswith(f"✅ {name}: formatted and saved, clean")
    assert file.read_bytes() == b"a: 1\nb: 2\n"
    assert {(command[0], command[-1]) for command in env.commands} == {(tool, str(file))}
    assert not env.opened  # closing it afterwards would end the agent's processes


async def test_the_name_of_a_file_comes_before_the_language(tmp_path: Path):
    (tmp_path / "app.yaml").write_bytes(b"a:  1\n")
    env = ToolEnv(tmp_path, squeeze)
    await format_code(env, "app.yaml", "python")
    assert {command[0] for command in env.commands} == {"prettier"}


@pytest.mark.parametrize(
    ("name", "language", "extension"),
    [
        ("data.txt", "yaml", ".yaml"),
        ("settings", "JSON", ".json"),
        ("part.inc", "c++", ".cpp"),
        ("tool", "typescript", ".ts"),
        ("notes", "markdown", ".markdown"),
        ("script", None, ".py"),
    ],
)
async def test_a_name_without_the_language(
    tmp_path: Path, name: str, language: str | None, extension: str
):
    content = b"#!/usr/bin/env python\nx  = 1\n"
    (tmp_path / "sub").mkdir()
    file = tmp_path / "sub" / name
    file.write_bytes(content)

    def run(args: list[str], used: Path) -> tuple[int, str]:
        assert used.parent == file.parent  # where the project's settings are found
        assert used.suffix == extension
        squeeze(args, used)
        return CLEAN if is_formatting(args) else (1, f"{used}:1: an issue")

    result = await format_code(ToolEnv(tmp_path, run), f"sub/{name}", language)
    assert f"{file}:1: an issue" in result
    assert file.read_bytes() == content.replace(b"  ", b" ")
    assert list(file.parent.iterdir()) == [file]


@pytest.mark.parametrize("name", ["a.java", "a.unknown", "LICENSE"])
async def test_unsupported_language(tmp_path: Path, name: str):
    (tmp_path / name).write_text("<!DOCTYPE html>  text" if "." in name else "text")
    env = ToolEnv(tmp_path, squeeze)
    assert (await format_code(env, name)).startswith("❌ Unsupported language")
    assert not env.commands


@pytest.mark.parametrize("name", ["a.py", "a.txt"])
@pytest.mark.parametrize("failing", ["format", "lint"])
async def test_a_failing_tool_leaves_the_file_as_it_was(tmp_path: Path, name: str, failing: str):
    file = tmp_path / name
    file.write_bytes(b"x =  1\r\n")

    def run(args: list[str], used: Path) -> tuple[int, str]:
        used.write_bytes(b"x =")
        return (134, "panicked!") if is_formatting(args) == (failing == "format") else CLEAN

    result = await format_code(ToolEnv(tmp_path, run), name, "python")
    assert result == f"❌ Failed, {name} is unchanged: {failing}: panicked!"
    assert file.read_bytes() == b"x =  1\r\n"
    assert list(tmp_path.iterdir()) == [file]


@pytest.mark.parametrize("name", ["a.py", "a.txt"])
async def test_a_cancelled_run_leaves_the_file_as_it_was(tmp_path: Path, name: str):
    file = tmp_path / name
    file.write_bytes(b"x =  1\n")
    started = asyncio.Event()
    never = asyncio.Event()

    class HangingEnv(ToolEnv):
        async def execute_command(self, command: str, *, timeout: float | None = None):
            await super().execute_command(command)
            started.set()
            await never.wait()

    task = asyncio.create_task(format_code(HangingEnv(tmp_path, squeeze), name, "python"))
    waiting = asyncio.create_task(started.wait())
    await asyncio.wait({task, waiting}, return_when=asyncio.FIRST_COMPLETED)
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert file.read_bytes() == b"x =  1\n"
    assert list(tmp_path.iterdir()) == [file]


@pytest.mark.parametrize("name", ["a.py", "a.txt"])
@pytest.mark.parametrize("meanwhile", [b"x = 1\n", None])
async def test_what_others_do_while_a_tool_refuses_the_file_stays(
    tmp_path: Path, name: str, meanwhile: bytes | None
):
    file = tmp_path / name
    file.write_bytes(b"x =\n")

    def run(args: list[str], used: Path) -> tuple[int, str]:
        file.write_bytes(meanwhile) if meanwhile else file.unlink()
        return 2, "a.py:1:4: expected an expression"

    assert "expected an expression" in await format_code(ToolEnv(tmp_path, run), name, "python")
    assert [path.read_bytes() for path in tmp_path.iterdir()] == ([meanwhile] if meanwhile else [])


@pytest.mark.parametrize("name", ["a.py", "a.txt"])
async def test_a_cancelled_scope_leaves_the_file_as_it_was(tmp_path: Path, name: str):
    """Anyio (MCP servers, tool timeouts) also cancels what is awaited while cleaning up."""
    file = tmp_path / name
    file.write_bytes(b"x =  1\n")

    class HangingEnv(ToolEnv):
        async def execute_command(self, command: str, *, timeout: float | None = None):
            await super().execute_command(command)
            scope.cancel()
            await anyio.sleep_forever()

    with anyio.CancelScope() as scope:
        await format_code(HangingEnv(tmp_path, squeeze), name, "python")
    assert file.read_bytes() == b"x =  1\n"
    assert list(tmp_path.iterdir()) == [file]


@pytest.mark.parametrize("off", ["lint", "format"])
async def test_a_file_excluded_by_the_settings_of_biome(tmp_path: Path, off: str):
    def run(args: list[str], used: Path) -> tuple[int, str]:
        if off == "format" or not is_formatting(args):
            return 1, "No files were processed in the specified paths."
        return squeeze(args, used)

    (tmp_path / "a.ts").write_bytes(b"a  = 1\n")
    result = await format_code(ToolEnv(tmp_path, run), "a.ts")
    done = "formatted and saved" if off == "lint" else "no changes needed"
    assert result.startswith(f"✅ a.ts: {done}, not linted")


async def test_lint_fixes_are_saved_and_issues_reported(tmp_path: Path):
    file = tmp_path / "a.py"
    file.write_bytes(b"import os\n\nx  = foo\n")

    def run(args: list[str], used: Path) -> tuple[int, str]:
        content = used.read_bytes()
        if is_formatting(args):
            used.write_bytes(content.replace(b"  ", b" ").lstrip())
            return CLEAN
        if "--fix" in args:
            used.write_bytes(content.replace(b"import os\n", b""))
        line = used.read_bytes()[: content.index(b"x =")].count(b"\n") + 1
        return 1, f"\x1b[1ma.py:{line}\x1b[0m: undefined name foo"

    env = ToolEnv(tmp_path, run)
    result = await format_code(env, "a.py")
    assert file.read_bytes() == b"x = foo\n"
    assert result.startswith("✅ a.py: formatted and saved, has issues")
    assert result.endswith("\n\na.py:1: undefined name foo")
    # They can change what the code does: only if the project's settings allow them.
    assert not any("--unsafe-fixes" in command for command in env.commands)


async def test_line_ends_and_byte_order_mark_stay(tmp_path: Path):
    file = tmp_path / "a.yaml"
    file.write_bytes(b"\xef\xbb\xbfa:  1\r\nb: 2\r\n")
    env = ToolEnv(tmp_path, squeeze)
    assert "formatted and saved" in await format_code(env, "a.yaml")
    assert file.read_bytes() == b"\xef\xbb\xbfa: 1\r\nb: 2\r\n"
    assert "no changes needed" in await format_code(env, "a.yaml")
    assert file.read_bytes() == b"\xef\xbb\xbfa: 1\r\nb: 2\r\n"


async def test_text_that_is_not_utf8_is_left_alone(tmp_path: Path):
    (tmp_path / "a.yaml").write_bytes(b"a:  \xe9\n")
    env = ToolEnv(tmp_path, squeeze)
    assert await format_code(env, "a.yaml") == "❌ Failed: a.yaml isn't UTF-8 text"
    assert not env.commands


@pytest.mark.parametrize("name", ["my file & more.yaml", "$(x);'.yaml"])
@pytest.mark.parametrize("system", ["Linux", "Windows"])
async def test_file_names_are_quoted_for_the_shell(tmp_path: Path, name: str, system: OSType):
    commands: list[str] = []

    class Env(ToolEnv):
        async def execute_command(self, command: str, *, timeout: float | None = None):
            commands.append(command)
            return ExecutionResult(result="", duration=0.0, success=True, exit_code=0)

    (tmp_path / name).write_bytes(b"a: 1\n")
    env = Env(tmp_path, squeeze)
    env._os_type = system
    assert "no changes needed" in await format_code(env, name)
    path = str(tmp_path / name)
    expected = {
        "Linux": shlex.join(["prettier", "--write", path]),
        "Windows": f'"prettier" "--write" "{path}"',
    }
    assert commands[0] == expected[system]


async def test_a_missing_tool_is_named(tmp_path: Path):
    (tmp_path / "a.yaml").write_bytes(b"a:  1\n")
    env = ToolEnv(tmp_path, lambda args, _: (127, f"sh: {args[0]}: not found"))
    assert "prettier: not found" in await format_code(env, "a.yaml")


async def test_only_files_below_the_root_path(tmp_path: Path):
    """The filesystem of the environment has a root, its commands see the whole disk."""
    root = tmp_path / "root"
    root.mkdir()
    for folder in (tmp_path, root):
        (folder / "a.yaml").write_bytes(b"a:  1\n")
    env = ToolEnv(tmp_path, squeeze, root_path=str(root))
    env.cwd = None
    assert "formatted and saved" in await format_code(env, "/a.yaml")
    assert (root / "a.yaml").read_bytes() == b"a: 1\n"
    assert (await format_code(env, str(tmp_path / "a.yaml"))).startswith("❌")
    assert (tmp_path / "a.yaml").read_bytes() == b"a:  1\n"


async def test_container_with_a_shared_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Commands run in the shared directory, which has another path there."""
    from agentpool_toolsets.builtin import formatting

    class LocalEnv(LocalExecutionEnvironment):
        """The container isn't one."""

    monkeypatch.setattr(formatting, "LocalExecutionEnvironment", LocalEnv)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.yaml").write_bytes(b"a:  1\n")
    env = ToolEnv(tmp_path, squeeze)
    env.cwd = None
    fs = DirFileSystem(str(tmp_path), AsyncLocalFileSystem())
    monkeypatch.setattr(env, "get_fs", lambda: fs)
    assert "formatted and saved" in await format_code(env, "/src/a.yaml")
    assert (tmp_path / "src" / "a.yaml").read_bytes() == b"a: 1\n"
    assert {Path(command[-1]) for command in env.commands} == {Path("src/a.yaml")}


async def test_environment_without_files_or_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def fail(*args: object) -> tuple[int, str]:
        raise NotImplementedError("not supported here")

    (tmp_path / "a.yaml").write_bytes(b"a:  1\n")
    env = ToolEnv(tmp_path, fail)
    assert "not supported here" in await format_code(env, "a.yaml")
    monkeypatch.setattr(env, "get_fs", fail)
    assert "not supported here" in await format_code(env, "a.yaml")


async def test_needs_no_formatting_of_strings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The functions for strings guess the language, or don't take one without it."""

    async def fail(*args: object, **kwargs: object):
        raise ValueError("language must be given")

    for name in ("format_string", "lint_string", "format_and_lint_string"):
        monkeypatch.setattr(LanguageFormatter, name, fail)
    (tmp_path / "a.ts").write_bytes(b"a  = 1\n")
    assert "formatted and saved" in await format_code(ToolEnv(tmp_path, squeeze), "a.ts")


@pytest.mark.skipif(not (shutil.which("uv") and shutil.which("ruff")), reason="needs uv, ruff")
async def test_uses_the_settings_of_the_project(tmp_path: Path):
    settings = '[format]\nquote-style = "single"\n[lint.per-file-ignores]\n"api.py" = ["F401"]\n'
    (tmp_path / "ruff.toml").write_text(settings)
    (tmp_path / "api.py").write_bytes(b"import os\r\n\r\nx = ['a',1]\r\n")
    (tmp_path / "b.py").write_bytes(b"import os\n\nx = ['a',1]\nprint(foo)\n")
    env = LocalExecutionEnvironment(cwd=str(tmp_path), env_vars=dict(os.environ))
    async with env:
        assert "formatted and saved, clean" in await format_code(env, "api.py")
        assert "Undefined name `foo`" in await format_code(env, "b.py")
    assert (tmp_path / "api.py").read_bytes() == b"import os\r\n\r\nx = ['a', 1]\r\n"
    assert (tmp_path / "b.py").read_bytes() == b"x = ['a', 1]\nprint(foo)\n"
