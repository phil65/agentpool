"""The serve commands look for prompt files next to the config, not in the working directory."""

from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest
import typer
from typer.testing import CliRunner

from agentpool.agents.sys_prompts import resolve_system_prompt_configs
from agentpool.models.manifest import AgentsManifest
from agentpool_cli.serve_acp import acp_command
from agentpool_cli.serve_opencode import opencode_command
from agentpool_server.acp_server import ACPServer


if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("command", [acp_command, opencode_command])
def test_prompt_files_are_relative_to_the_config(
    command: Callable[..., None], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path / "config"
    project_dir = tmp_path / "project"
    for directory, prompt in [(config_dir, "You are SUPPORT"), (project_dir, "PROJECT FILE")]:
        (directory / "prompts").mkdir(parents=True)
        (directory / "prompts" / "me.md").write_text(prompt)
    config = config_dir / "agents.yml"
    config.write_text(
        "agents:\n"
        "  assistant:\n"
        "    model: test\n"
        "    system_prompt:\n"
        "      - type: file\n"
        "        path: prompts/me.md\n"
    )
    monkeypatch.chdir(project_dir)
    monkeypatch.setenv("AGENTPOOL_NO_GLOBAL_CONFIG", "1")
    monkeypatch.delenv("AGENTPOOL_CONFIG", raising=False)
    monkeypatch.delenv("AGENTPOOL_CONFIG_CONTENT", raising=False)
    # set by serve-acp; registered here so that they are restored afterwards
    monkeypatch.setenv("PYDANTIC_AI_NO_BANNER", "1")
    monkeypatch.setenv("LOGFIRE_IGNORE_NO_CONFIG", "1")
    monkeypatch.setattr("agentpool.log.configure_logging", lambda **kwargs: None)
    manifests: list[AgentsManifest] = []

    def capture(manifest: AgentsManifest, **kwargs: object) -> None:
        manifests.append(manifest)
        raise SystemExit(0)  # stop before anything is served

    monkeypatch.setattr(ACPServer, "from_config", capture)
    monkeypatch.setattr("agentpool.AgentPool", capture)
    app = typer.Typer()
    app.command()(command)

    result = CliRunner().invoke(app, [str(config)])

    assert result.exit_code == 0, result.output
    agent_config = manifests[0].agents["assistant"]
    prompts = resolve_system_prompt_configs(
        agent_config.system_prompt, config_file_path=agent_config.config_file_path
    )
    assert prompts == ["You are SUPPORT"]
