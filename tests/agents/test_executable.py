"""``executable:`` of Codex and Claude Code nodes: the binary their SDK spawns (issue #82.10).

On Windows npm installs both CLIs as ``.cmd`` shims, which codexed (stdiorpc) and
clawd-code-sdk refuse to spawn; ``executable`` points the node at the real ``.exe``.
"""

import sys
from typing import TYPE_CHECKING, Any

from codexed.exceptions import CodexProcessError
import pytest

from agentpool.agents.claude_code_agent import ClaudeCodeAgent
from agentpool.agents.codex_agent import CodexAgent
from agentpool.models.claude_code_agents import ClaudeCodeAgentConfig
from agentpool.models.codex_agents import CodexAgentConfig


if TYPE_CHECKING:
    from pathlib import Path


EXE = "/opt/codex/bin/codex"


@pytest.fixture
def spawned(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Command lines codexed's stdio transport spawns (the spawn then fails: no binary)."""
    import codexed.transport

    commands: list[list[str]] = []

    def spawn(cmd: list[str], **kwargs: Any) -> Any:
        commands.append(cmd)
        raise FileNotFoundError(cmd[0])

    monkeypatch.setattr(codexed.transport.StdioChannel, "spawn", staticmethod(spawn))
    return commands


def test_codex_config_takes_executable() -> None:
    config = CodexAgentConfig.model_validate({"name": "cx", "executable": EXE})
    assert config.executable == EXE
    assert CodexAgentConfig(name="cx").executable is None


async def test_codex_executable_reaches_the_spawn(spawned: list[list[str]]) -> None:
    """The configured path is the program codexed's stdio transport spawns."""
    agent = CodexAgent.from_config(CodexAgentConfig(name="cx", executable=EXE))
    with pytest.raises(CodexProcessError, match="Codex binary not found"):
        async with agent:
            pass
    [cmd] = spawned
    assert cmd[:2] == [EXE, "app-server"]


async def test_codex_default_spawns_codex_from_path(spawned: list[list[str]]) -> None:
    with pytest.raises(CodexProcessError):
        async with CodexAgent(name="cx"):
            pass
    assert spawned[0][0] == "codex"


@pytest.mark.skipif(sys.platform != "win32", reason="CreateProcess and .cmd shims: Windows")
async def test_codex_executable_pointing_at_a_cmd_shim_is_refused(tmp_path: Path) -> None:
    """The batch-script refusal of codexed's transport (stdiorpc) applies to the field too."""
    shim = tmp_path / "codex.cmd"
    shim.write_text("@echo off\r\necho hi\r\n")
    with pytest.raises(CodexProcessError, match=r"(?i)batch script"):
        async with CodexAgent(name="cx", executable=str(shim)):
            pass


def test_claude_code_config_takes_executable() -> None:
    config = ClaudeCodeAgentConfig.model_validate({"name": "cc", "executable": EXE})
    assert config.executable == EXE
    assert ClaudeCodeAgentConfig(name="cc").executable is None


def test_claude_code_executable_reaches_the_sdk() -> None:
    """The path becomes the SDK's ``cli_path``, which its subprocess transport spawns."""
    config = ClaudeCodeAgentConfig(name="cc", executable="/opt/claude/claude")
    agent = ClaudeCodeAgent.from_config(config)
    assert agent._get_client().options.cli_path == "/opt/claude/claude"
    assert ClaudeCodeAgent(name="cc")._get_client().options.cli_path is None


def test_claude_code_cli_path_is_set_by_agentpool() -> None:
    with pytest.raises(ValueError, match="'cli_path' is set by agentpool"):
        ClaudeCodeAgent(name="cc", sdk_options={"cli_path": "/opt/claude/claude"})


async def test_codex_env_vars_reach_the_spawn(monkeypatch: pytest.MonkeyPatch) -> None:
    """`env_vars` from the node config are set for the Codex process (were dropped)."""
    import codexed.transport

    seen: list[dict[str, Any]] = []

    def spawn(cmd: list[str], **kwargs: Any) -> Any:
        seen.append(kwargs)
        raise FileNotFoundError(cmd[0])

    monkeypatch.setattr(codexed.transport.StdioChannel, "spawn", staticmethod(spawn))
    config = CodexAgentConfig.model_validate({"name": "cx", "env_vars": {"AP_TEST_VAR": "1"}})
    with pytest.raises(CodexProcessError):
        async with CodexAgent.from_config(config):
            pass
    [kwargs] = seen
    env = kwargs.get("env") or {}
    assert env.get("AP_TEST_VAR") == "1"
