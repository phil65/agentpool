"""The environment an ACP agent subprocess is started with."""

from typing import Any

import anyio
import pytest

from agentpool import AgentsManifest
from agentpool.agents.acp_agent import ACPAgent


async def _spawned_env(monkeypatch: pytest.MonkeyPatch, agent: ACPAgent[Any]) -> dict[str, str]:
    """The ``env`` the agent passes to ``anyio.open_process`` (nothing is spawned)."""
    seen: list[dict[str, str]] = []

    async def open_process(_cmd: list[str], **kwargs: Any) -> Any:
        seen.append(kwargs["env"])
        raise OSError("not spawned in this test")

    monkeypatch.setattr(anyio, "open_process", open_process)
    with pytest.raises(OSError, match="not spawned"):
        await agent._start_process()
    return seen[0]


async def test_empty_api_key_is_not_passed(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty key would beat the agent's subscription login."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("SOME_SETTING", "kept")
    agent = ACPAgent(command="claude-agent-acp", name="node", env_vars={"MY_FLAG": "1"})
    env = await _spawned_env(monkeypatch, agent)
    assert "ANTHROPIC_API_KEY" not in env
    assert env["SOME_SETTING"] == "kept"
    assert env["MY_FLAG"] == "1"


async def test_api_key_is_passed_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    env = await _spawned_env(monkeypatch, ACPAgent(command="claude-agent-acp", name="node"))
    assert env["ANTHROPIC_API_KEY"] == "sk-test"


async def test_use_login_and_drop_env_vars_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gateway.test")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "login")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.test")
    manifest = AgentsManifest.from_yaml("""
agents:
  claude:
    type: acp
    provider: custom
    command: claude-agent-acp
    use_login: true
    drop_env_vars: [HTTPS_PROXY]
    env_vars:
      OPENAI_API_KEY: sk-other
      MY_FLAG: "1"
""")
    config = manifest.agents["claude"]
    agent = ACPAgent.from_config(config)  # type: ignore[arg-type]
    env = await _spawned_env(monkeypatch, agent)
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "OPENAI_API_KEY", "HTTPS_PROXY"):
        assert name not in env
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "login"
    assert env["MY_FLAG"] == "1"


async def test_registry_env_is_passed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The distribution's variables come from ``prepare_launch``; ``env_vars`` win."""
    from aclientp import registry
    from aclientp.registry import AgentLaunch

    class FakeAgent:
        async def prepare_launch(self, extra_args: list[str]) -> AgentLaunch:
            return AgentLaunch(
                command=["fake-agent", *extra_args], env={"DIST_VAR": "dist", "OVERRIDE": "dist"}
            )

    async def fetch_agent(_agent_id: str) -> FakeAgent:
        return FakeAgent()

    monkeypatch.setattr(registry, "fetch_agent", fetch_agent)
    agent = ACPAgent(registry_id="fake", args=["--x"], env_vars={"OVERRIDE": "mine"}, name="r")
    env = await _spawned_env(monkeypatch, agent)
    assert env["DIST_VAR"] == "dist"
    assert env["OVERRIDE"] == "mine"
