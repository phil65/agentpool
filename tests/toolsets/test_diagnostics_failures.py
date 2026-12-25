"""run_diagnostics must not report a clean result when a checker didn't work."""

import json
import os
import sys
from typing import TYPE_CHECKING

from exxec.local_provider import LocalExecutionEnvironment
import pytest

from agentpool import Agent
from agentpool.agents.context import AgentContext
from agentpool_toolsets.builtin.code import CodeTools
from agentpool_toolsets.fsspec_toolset.diagnostics import DiagnosticsConfig


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Fake checkers are sh scripts")

ISSUE = json.dumps([
    {
        "description": "Bad type",
        "check_name": "invalid-assignment",
        "severity": "major",
        "location": {"path": "a.py", "positions": {"begin": {"line": 1, "column": 1}}},
    }
])


async def _run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checkers: dict[str, str],
    *,
    timeout: float = 30.0,
    file: str = "a.py",
) -> str:
    """Run run_diagnostics with fake checkers, given as the body of a sh script."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, script in checkers.items():
        fake = bindir / name
        fake.write_text(f"#!/bin/sh\n{script}\n")
        fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    project = tmp_path / "project"
    project.mkdir()
    (project / file).write_text("x: int = 'a'\n")
    config = DiagnosticsConfig(preferred_servers=list(checkers), timeout=timeout)
    async with (
        LocalExecutionEnvironment(cwd=str(project)) as env,
        Agent(name="a", model="test") as agent,
    ):
        ctx = AgentContext(node=agent, tool_call_id="1", tool_name="run_diagnostics", tool_input={})
        return await CodeTools(env=env, diagnostics_config=config).run_diagnostics(ctx, file)


async def test_clean_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    output = await _run(tmp_path, monkeypatch, {"ty": "echo '[]'"})
    assert output.startswith("No issues found.")
    assert "failed" not in output


async def test_issues_with_exit_code_1_are_no_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    output = await _run(tmp_path, monkeypatch, {"ty": f"echo '{ISSUE}'; exit 1"})
    assert "Bad type" in output
    assert "failed" not in output


async def test_checker_error_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    script = "echo 'ty.toml is not valid' >&2; exit 2"
    output = await _run(tmp_path, monkeypatch, {"ty": script})
    assert "No issues found" not in output
    assert "ty failed: Exit code 2: ty.toml is not valid" in output


async def test_timeout_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    output = await _run(tmp_path, monkeypatch, {"ty": "exec sleep 5"}, timeout=0.2)
    assert "No issues found" not in output
    assert "ty failed: Timeout after 0.2s" in output


async def test_failure_is_reported_next_to_issues(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    checkers = {"ty": f"echo '{ISSUE}'; exit 1", "pyrefly": "echo 'bad config' >&2; exit 1"}
    output = await _run(tmp_path, monkeypatch, checkers)
    assert "Bad type" in output
    assert "pyrefly failed: Exit code 1: bad config" in output


async def test_failure_next_to_clean_checker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    checkers = {"ty": "echo '[]'", "pyrefly": "echo 'bad config' >&2; exit 1"}
    output = await _run(tmp_path, monkeypatch, checkers)
    assert "No issues found" not in output
    assert "pyrefly failed: Exit code 1: bad config" in output


async def test_no_checker_for_file_type(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    output = await _run(tmp_path, monkeypatch, {"ty": "echo '[]'"}, file="notes.txt")
    assert output == "Not checked: no diagnostic tool is available for notes.txt"
