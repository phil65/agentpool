"""Regression tests for manifest and config handling (issues #57, #63.6c)."""

import asyncio
from typing import TYPE_CHECKING
from unittest import mock

import pytest
import yaml

from agentpool import AgentsManifest
from agentpool.models.agents import NativeAgentConfig
from agentpool_config.mcp_server import (
    SSEMCPServerConfig,
    StdioMCPServerConfig,
    StreamableHTTPMCPServerConfig,
)
from agentpool_config.resolution import resolve_config


if TYPE_CHECKING:
    from pathlib import Path


def _manifest() -> AgentsManifest:
    return AgentsManifest.model_validate({"agents": {"a": {"type": "native", "model": "test"}}})


def test_clone_agent_config_applies_overrides():
    manifest = _manifest()
    name = manifest.clone_agent_config("a", "b", description="cloned")
    assert name == "b"
    assert manifest.agents["b"].description == "cloned"
    assert manifest.agents["a"].description is None


def test_clone_agent_config_template_name():
    manifest = _manifest()
    manifest.clone_agent_config("a", "b", template_context={"name": "zzz"})
    assert manifest.agents["b"].name == "zzz"


def test_clone_agent_config_rejects_unknown_override():
    with pytest.raises(ValueError, match="Invalid override"):
        _manifest().clone_agent_config("a", "b", no_such_field=1)


def test_empty_agents_section():
    manifest = AgentsManifest.model_validate(yaml.safe_load("agents:\n"))
    assert manifest.agents == {}


def test_mcp_server_strings_with_urls():
    config = NativeAgentConfig(
        name="x",
        model="test",
        mcp_servers=["https://mcp.example.com/mcp", "http://h/sse", "uvx some-server --flag"],
    )
    http, sse, stdio = config.get_mcp_servers()
    assert isinstance(http, StreamableHTTPMCPServerConfig)
    assert isinstance(sse, SSEMCPServerConfig)
    assert isinstance(stdio, StdioMCPServerConfig)
    assert (stdio.command, stdio.args) == ("uvx", ["some-server", "--flag"])


def test_config_store_creates_config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import platformdirs

    from agentpool_cli.store import ConfigStore

    config_dir = tmp_path / "missing" / "agentpool"
    monkeypatch.setattr(platformdirs, "user_config_dir", lambda *_a, **_kw: str(config_dir))
    config = tmp_path / "pool.yml"
    config.write_text("agents: {}\n")
    store = ConfigStore()
    store.add_config("mine", config)
    assert store.config_file.exists()
    assert store.list_configs() == [("mine", str(config.resolve()))]


def test_empty_project_config(tmp_path: Path):
    (tmp_path / "agentpool.yml").write_text("")
    resolved = resolve_config(project_dir=tmp_path, include_global=False)
    assert resolved.data == {}


@pytest.fixture
def no_env_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """An environment without configs; returns the (empty) global config directory."""
    import platformdirs

    for name in ("AGENTPOOL_CONFIG", "AGENTPOOL_CONFIG_CONTENT"):
        monkeypatch.delenv(name, raising=False)
    for name in ("AGENTPOOL_NO_GLOBAL_CONFIG", "AGENTPOOL_NO_PROJECT_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    config_dir = tmp_path / "global"
    config_dir.mkdir()
    monkeypatch.setattr(platformdirs, "user_config_dir", lambda *_a, **_kw: str(config_dir))
    return config_dir


GOOD_CONFIG = "agents: {mine: {type: native, model: test}}\n"
BROKEN_CONFIG = "agents:\n  mine:\n    type: native\n   model: test\n"


def test_a_broken_project_config_is_not_replaced_by_the_fallback(
    tmp_path: Path, no_env_config: Path
):
    """#168: the user's agents were silently replaced by the built-in ones."""
    fallback = tmp_path / "fallback.yml"
    fallback.write_text(GOOD_CONFIG)
    project = tmp_path / "project"
    (project / ".git").mkdir(parents=True)
    (project / "agentpool.yml").write_text(BROKEN_CONFIG)
    with pytest.raises(ValueError, match=r"agentpool\.yml"):
        resolve_config(project_dir=project, fallback_config=fallback)


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("AGENTPOOL_CONFIG", "does/not/exist.yml"),
        ("AGENTPOOL_CONFIG_CONTENT", BROKEN_CONFIG),
        ("AGENTPOOL_CONFIG_CONTENT", "agentpool.yml"),
    ],
)
def test_a_broken_config_from_the_environment_is_an_error(
    tmp_path: Path,
    no_env_config: Path,
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    value: str,
):
    """#168: the error names the variable."""
    monkeypatch.setenv(variable, value)
    with pytest.raises(ValueError, match=variable):
        resolve_config(project_dir=tmp_path)


def test_empty_inline_config_is_no_error(
    tmp_path: Path, no_env_config: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("AGENTPOOL_CONFIG_CONTENT", "# nothing here\n")
    assert resolve_config(project_dir=tmp_path).data == {}


def test_a_broken_global_config_is_skipped_unless_its_agents_are_needed(
    tmp_path: Path, no_env_config: Path
):
    """#168: other agents still start, the built-in ones don't take the place of the user's."""
    (no_env_config / "agentpool.yml").write_text(BROKEN_CONFIG)
    config = tmp_path / "pool.yml"
    config.write_text(GOOD_CONFIG)
    resolved = resolve_config(config, fallback_config=config)
    assert list(resolved.data["agents"]) == ["mine"]
    assert len(resolved.warnings) == 1
    empty = tmp_path / "empty.yml"
    empty.write_text("")
    with pytest.raises(ValueError, match="global"):
        resolve_config(empty, fallback_config=config)


@pytest.mark.parametrize("command", ["serve-acp", "serve-opencode"])
def test_servers_refuse_a_broken_project_config(
    tmp_path: Path, no_env_config: Path, monkeypatch: pytest.MonkeyPatch, command: str
):
    """#168: a usage error naming the file instead of a server with another agent."""
    import typer
    from typer.testing import CliRunner

    from agentpool import log
    from agentpool_cli.__main__ import cli

    monkeypatch.setattr(log, "configure_logging", lambda *_a, **_kw: None)
    monkeypatch.setattr(asyncio, "run", mock.Mock(side_effect=AssertionError("server started")))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    (tmp_path / ".git").mkdir()
    (tmp_path / "agentpool.yml").write_text(BROKEN_CONFIG)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(cli, [command], standalone_mode=False)
    assert isinstance(result.exception, typer.BadParameter)
    assert "agentpool.yml" in result.exception.message


@pytest.mark.parametrize("output_format", ["text", "json"])
def test_config_show_reports_a_broken_project_config(
    tmp_path: Path, no_env_config: Path, monkeypatch: pytest.MonkeyPatch, output_format: str
):
    from typer.testing import CliRunner

    from agentpool_cli.config_info import config_cli

    (tmp_path / ".git").mkdir()
    (tmp_path / "agentpool.yml").write_text(BROKEN_CONFIG)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(config_cli, ["show", "--format", output_format])
    assert result.exit_code == 1
    assert "Error resolving config" in result.output


@pytest.mark.parametrize("command", ["serve-acp", "serve-opencode"])
def test_servers_find_prompt_files_next_to_the_config(
    tmp_path: Path, no_env_config: Path, monkeypatch: pytest.MonkeyPatch, command: str
):
    """The working directory of a server is the opened project."""
    from typer.testing import CliRunner

    from agentpool import AgentPool, log
    from agentpool_cli.__main__ import cli
    from agentpool_server.acp_server import ACPServer

    served: list[AgentsManifest] = []

    def serve(manifest: AgentsManifest, **kwargs: object) -> None:
        served.append(manifest)
        raise SystemExit

    monkeypatch.setattr(log, "configure_logging", lambda *_a, **_kw: None)
    monkeypatch.setattr(ACPServer, "from_config", serve)
    monkeypatch.setattr(AgentPool, "__init__", lambda _self, manifest, **kw: serve(manifest, **kw))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    for folder in ("config", "project"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "prompt.md").write_text(f"of the {folder}")
    config = tmp_path / "config" / "pool.yml"
    prompt = "[{type: file, path: prompt.md}]"
    config.write_text(f"agents: {{a: {{model: test, system_prompt: {prompt}}}}}\n")
    monkeypatch.chdir(tmp_path / "project")
    CliRunner().invoke(cli, [command, str(config)])
    [manifest] = served
    assert manifest.config_file_path == str(config)
    agent = manifest.agents["a"]
    assert isinstance(agent, NativeAgentConfig)
    assert agent.render_system_prompts() == ["of the config"]


def _agents(*names: str, extra: str = "") -> str:
    agents = [f"  {name}: {{model: test}}\n" for name in names]
    return "".join(["agents:\n", *agents, extra])


@pytest.mark.parametrize(
    ("global_config", "config", "expected"),
    [
        (_agents("personal"), _agents("support", "other"), "support"),
        (_agents("personal", "support"), _agents("support"), "support"),
        (_agents("personal"), "file_agents: {support: support.md}", "support"),
        (_agents("personal"), "mcp_servers: []", None),  # The first one, as before
        (_agents("personal", extra="default_agent: personal"), _agents("support"), "personal"),
        (_agents("personal"), _agents("a", "b", extra="default_agent: b"), "b"),
        ("mcp_servers: []", _agents("support"), None),
    ],
)
def test_the_default_agent_of_merged_configs(
    tmp_path: Path, no_env_config: Path, global_config: str, config: str, expected: str | None
):
    """The global config has its agents first in the merged one."""
    (no_env_config / "agentpool.yml").write_text(global_config)
    path = tmp_path / "pool.yml"
    path.write_text(config)
    assert resolve_config(path).data.get("default_agent") == expected


def test_each_agent_has_the_path_of_its_config(
    tmp_path: Path, no_env_config: Path, monkeypatch: pytest.MonkeyPatch
):
    """Prompt files are next to the config that names them."""
    prompt = "system_prompt: [{type: file, path: me.md}]"
    global_config = no_env_config / "agentpool.yml"
    global_config.write_text(
        f"agents:\n  mine: {{model: test, {prompt}}}\n  changed: {{model: test, {prompt}}}\n"
        f"  replaced: {{model: test, {prompt}}}\n"
    )
    (tmp_path / "pool.yml").write_text(
        f"agents:\n  changed: {{model: 'test:x'}}\n  replaced: {{model: test, {prompt}}}\n"
        f"  new: {{model: test, {prompt}}}\n"
    )
    for folder in (no_env_config, tmp_path):
        (folder / "me.md").write_text(folder.name)
    monkeypatch.setenv("AGENTPOOL_CONFIG_CONTENT", "agents: {inline: {model: test}}")
    manifest = AgentsManifest.from_resolved(tmp_path / "pool.yml")
    prompts = {
        name: agent.render_system_prompts() for name, agent in manifest.native_agents.items()
    }
    assert prompts == {
        "mine": ["global"],
        "changed": ["global"],
        "replaced": [tmp_path.name],
        "inline": [],
        "new": [tmp_path.name],
    }
    assert manifest.agents["inline"].config_file_path == str(tmp_path / "pool.yml")
