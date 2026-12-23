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
