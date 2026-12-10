"""Tests for the ACP session's local execution environment."""

import sys
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

from aclientp.schema import v2
from exxec.local_provider import LocalExecutionEnvironment
import pytest

from agentpool.sessions.environment import use_session_environment
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent


if TYPE_CHECKING:
    from pathlib import Path

    from agentpool import Agent
    from agentpool_server.acp_server.session import ACPSession


# `pwd` and `sh` are POSIX programs (the git-diff test covers Windows hosts)
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="runs POSIX programs")


async def _new_session(tmp_path: Path, agent: Agent) -> tuple[AgentPoolACPAgent, ACPSession]:
    acp_agent = AgentPoolACPAgent(conn=AsyncMock(), default_agent=agent)
    request = v2.InitializeRequest(
        protocol_version=2, info=v2.Implementation(name="test-client", version="1")
    )
    await acp_agent.initialize(request)
    response = await acp_agent.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))
    session = acp_agent.session_manager.get_session(response.session_id)
    assert session is not None
    await session.tasks.complete_tasks()  # Its setup runs in the background
    return acp_agent, session


async def test_session_uses_local_execution_environment(
    tmp_path: Path, default_test_agent: Agent
) -> None:
    (tmp_path / "AGENTS.md").write_text("Always answer in haiku.", encoding="utf-8")

    _, session = await _new_session(tmp_path, default_test_agent)

    assert isinstance(session.env, LocalExecutionEnvironment)
    assert session.env.cwd == str(tmp_path)
    with use_session_environment(session.environment):  # As in the session's turns
        assert default_test_agent.env is session.env
    assert default_test_agent.env is not session.env  # The shared agent keeps its own
    assert session.rules_loading is not None
    rules = await session.rules_loading
    assert rules is not None
    assert "Always answer in haiku." in rules


async def test_session_loads_local_skills(tmp_path: Path, default_test_agent: Agent) -> None:
    skill_dir = tmp_path / ".claude" / "skills" / "local-skill"
    skill_dir.mkdir(parents=True)
    content = "---\nname: local-skill\ndescription: A local skill\n---\n\nDo local things.\n"
    (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")

    _, session = await _new_session(tmp_path, default_test_agent)

    assert "local-skill" in {skill.name for skill in await session.workspace_skills.get_skills()}


@posix_only
async def test_commands_run_in_the_session_cwd(tmp_path: Path, default_test_agent: Agent) -> None:
    """Slash commands (/git-diff, ...) run in the session's working directory."""
    _, session = await _new_session(tmp_path, default_test_agent)

    output, exit_code = await session.run_command("pwd", [])

    assert exit_code == 0
    assert output.strip() == str(tmp_path)


@posix_only
async def test_run_command_takes_a_cwd_and_reports_failures(
    tmp_path: Path, default_test_agent: Agent
) -> None:
    sub = tmp_path / "with space"
    sub.mkdir()
    _, session = await _new_session(tmp_path, default_test_agent)

    output, exit_code = await session.run_command("pwd", [], cwd=str(sub))
    assert output.strip() == str(sub)

    output, exit_code = await session.run_command("sh", ["-c", "echo oops >&2; exit 3"])
    assert exit_code == 3
    assert "oops" in output


async def test_git_diff_command_runs_locally(
    tmp_path: Path, default_test_agent: Agent, monkeypatch: pytest.MonkeyPatch
) -> None:
    """/git-diff runs in the session's local execution environment."""
    import os
    import subprocess

    # Drop GIT_DIR & co. that git exports to hooks (pre-commit runs this test).
    for key in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(key)

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "f.txt").write_text("one\n", encoding="utf-8")
    git("add", "f.txt")
    git("commit", "-qm", "first")
    (tmp_path / "f.txt").write_text("one\ntwo\n", encoding="utf-8")
    git("commit", "-qam", "second")
    _, session = await _new_session(tmp_path, default_test_agent)

    await session.execute_slash_command("/git-diff HEAD")

    staged = await default_test_agent.staged_content.consume_as_text()
    assert staged is not None
    assert "+two" in staged
