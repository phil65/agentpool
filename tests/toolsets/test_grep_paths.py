"""grep searches the path it is given: a single file, or a usually excluded directory."""

import shutil
from typing import TYPE_CHECKING, Any

from exxec import LocalExecutionEnvironment
from fsspec.implementations.local import LocalFileSystem
import pytest
from upathtools import to_async_fs

from agentpool import Agent, AgentContext
from agentpool.tool_impls.grep import create_grep_tool
from agentpool_toolsets.fsspec_toolset.grep import grep_with_fsspec, grep_with_subprocess


if TYPE_CHECKING:
    from pathlib import Path


BACKENDS = [
    pytest.param(
        "ripgrep",
        marks=pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed"),
    ),
    pytest.param("grep", marks=pytest.mark.skipif(shutil.which("grep") is None, reason="no grep")),
]


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "app.py").write_text("before\nneedle = 1\nafter\n")
    (tmp_path / ".git").mkdir()  # ripgrep reads .gitignore files in repositories
    for name in ("dist", ".venv", "src"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "lib.py").write_text("needle = 2\n")
    (tmp_path / ".venv" / ".gitignore").write_text("*\n")  # As venv and uv write it
    return tmp_path


@pytest.mark.parametrize("backend", BACKENDS)
async def test_subprocess_grep_searches_a_single_file(project: Path, backend: Any):
    path = str(project / "app.py")
    async with LocalExecutionEnvironment() as env:
        result = await grep_with_subprocess(env, "needle", path, backend=backend, context_lines=1)
    assert result["match_count"] == 1
    assert f"| {path} | 2 | → needle = 1 |" in result["matches"]
    assert f"| {path} | 3 | after |" in result["matches"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("separator", ["\f", "\x85", "\u2028"])
async def test_subprocess_grep_shows_whole_lines(tmp_path: Path, backend: Any, separator: str):
    """Only a line feed ends a line, also in the output of ripgrep and grep."""
    file = tmp_path / "data.txt"
    file.write_bytes(f"first\nneedle{separator}end\n".encode())
    async with LocalExecutionEnvironment() as env:
        result = await grep_with_subprocess(env, "needle", str(file), backend=backend)
    assert result["match_count"] == 1
    assert f"needle{separator}end |" in result["matches"]


async def test_fsspec_grep_searches_a_single_file(project: Path):
    path = str(project / "app.py")
    result = await grep_with_fsspec(to_async_fs(LocalFileSystem()), "needle", path)
    assert result["match_count"] == 1
    assert f"| {path} | 2 | needle = 1 |" in result["matches"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", ["dist", ".venv"])
async def test_subprocess_grep_searches_a_named_excluded_directory(
    project: Path, backend: Any, name: str
):
    async with LocalExecutionEnvironment() as env:
        named = await grep_with_subprocess(env, "needle", str(project / name), backend=backend)
        above = await grep_with_subprocess(env, "needle", str(project), backend=backend)
    assert named["match_count"] == 1
    assert above["match_count"] == 2  # app.py, src/lib.py
    assert f"/{name}/" not in above["matches"]


@pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed")
async def test_grep_tool_falls_back_for_a_single_file(project: Path):
    """Ripgrep refuses look-around, the Python fallback has to search the same file."""
    agent = Agent[None](name="grep_agent", model="test")
    ctx = AgentContext(node=agent, tool_call_id="call_1", tool_name="grep", tool_input={})
    async with LocalExecutionEnvironment() as env:
        tool = create_grep_tool(env=env)
        text = await tool.execute_and_unwrap(
            ctx=ctx, pattern=r"needle(?= = 1)", path=str(project / "app.py")
        )
    assert "Found 1 matches" in str(text)


async def _search(backend: str, path: Path, cwd: Path | None, file_pattern: str = "**/*") -> str:
    """The matches of a search, by any backend."""
    if backend == "python":
        result = await grep_with_fsspec(
            to_async_fs(LocalFileSystem()),
            "needle",
            path.as_posix(),
            cwd=str(cwd) if cwd else None,
            file_pattern=file_pattern,
        )
    else:
        async with LocalExecutionEnvironment(cwd=str(cwd) if cwd else None) as env:
            result = await grep_with_subprocess(
                env, "needle", str(path), backend=backend, file_pattern=file_pattern
            )
    assert "error" not in result, result
    return result["matches"].replace("\\", "/")


ALL_BACKENDS = [*BACKENDS, "python"]


@pytest.mark.parametrize("backend", ALL_BACKENDS)
@pytest.mark.parametrize("pattern", ["dist/", "dist/*", "*.js"])
async def test_a_named_gitignored_build_directory_is_searched(
    project: Path, backend: Any, pattern: str
):
    (project / ".gitignore").write_text(f"{pattern}\n")
    (project / "dist" / "assets").mkdir()
    (project / "dist" / "assets" / "app.js").write_text("needle\n")
    assert "dist/assets/app.js" in await _search(backend, project / "dist", project)
    assert "dist/assets/app.js" in await _search(backend, project / "dist" / "assets", project)
    assert "app.js" not in await _search(backend, project, project)


@pytest.mark.parametrize("backend", ALL_BACKENDS)
async def test_build_directories_of_packages_are_searched(project: Path, backend: Any):
    (project / ".gitignore").write_text("node_modules\n")
    package = project / "node_modules" / "pkg"
    for name in ("dist", "build", "node_modules/dep/dist"):
        (package / name).mkdir(parents=True)
        (package / name / "index.js").write_text("needle\n")
    for path in (project / "node_modules", package):
        found = await _search(backend, path, project)
        for name in ("dist", "build", "node_modules/dep/dist"):
            assert f"pkg/{name}/index.js" in found
    assert "index.js" not in await _search(backend, project, project)


@pytest.mark.parametrize("backend", ALL_BACKENDS)
async def test_a_project_below_a_build_directory_keeps_its_excludes(tmp_path: Path, backend: Any):
    project = tmp_path / "build" / "app"
    for name in ("src", "node_modules", "build"):
        (project / name).mkdir(parents=True)
        (project / name / "lib.py").write_text("needle\n")
    (project / ".git").mkdir()
    (project / ".gitignore").write_text("node_modules\nbuild\n")
    assert "node_modules/lib.py" not in await _search(
        backend, project / "build" / ".." / "src" / "..", project
    )
    found = await _search(backend, project, project)
    assert "app/src/lib.py" in found
    assert "app/node_modules/lib.py" not in found
    assert "app/build/lib.py" not in found
    # Seen from a package of the project, or from a directory next to it
    (tmp_path / "build" / "other").mkdir()
    for cwd in (project / "src", tmp_path / "build" / "other", None):
        found = await _search(backend, project, cwd)
        assert "app/src/lib.py" in found
        assert "app/node_modules/lib.py" not in found


@pytest.mark.parametrize("backend", ALL_BACKENDS)
async def test_a_working_directory_named_build_is_searched(tmp_path: Path, backend: Any):
    project = tmp_path / "build"
    (project / "src").mkdir(parents=True)
    (project / "src" / "lib.py").write_text("needle\n")
    assert "src/lib.py" in await _search(backend, project, project)


async def test_grep_tool_uses_its_own_working_directory(tmp_path: Path):
    """The tool's ``cwd`` counts, the environment may have none."""
    project = tmp_path / "build" / "app"
    for name in ("src", "node_modules"):
        (project / name).mkdir(parents=True)
        (project / name / "lib.py").write_text("needle\n")
    agent = Agent[None](name="grep_agent", model="test")
    ctx = AgentContext(node=agent, tool_call_id="call_1", tool_name="grep", tool_input={})
    async with LocalExecutionEnvironment() as env:
        tool = create_grep_tool(env=env, cwd=str(project))
        text = str(await tool.execute_and_unwrap(ctx=ctx, pattern="needle", path="."))
    assert "src" in text
    assert "node_modules" not in text


@pytest.mark.parametrize("backend", ALL_BACKENDS)
async def test_filters_do_not_apply_to_a_named_file(project: Path, backend: Any):
    (project / "Thumbs.db").write_text("needle\n")  # Excluded by default
    assert "app.py" in await _search(backend, project / "app.py", project, "*.js")
    assert "app.py" in await _search(backend, project / "app.py", project, "src/**/*.js")
    assert "Thumbs.db" in await _search(backend, project / "Thumbs.db", project)
