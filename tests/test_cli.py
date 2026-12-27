import asyncio
import atexit
import gc
import logging
from typing import TYPE_CHECKING, Any
from unittest import mock

import pytest
from typer.testing import CliRunner

from agentpool_cli.__main__ import cli
from agentpool_cli.agent import agent_cli


if TYPE_CHECKING:
    from collections.abc import Coroutine
    from pathlib import Path

TEST_CONFIG = """\
responses:
  BasicResult:
    response_schema:
        description: Simple test result
        type: inline
        fields:
            success:
                type: bool
            message:
                type: str

agents:
  test_agent:
    type: native
    name: test_agent
    model: test
    output_type: BasicResult
    system_prompt: You are a test agent.
"""


@pytest.fixture(autouse=True)
def setup_environment():
    """Disable logging and mock config store for all tests."""
    # Disable logging
    logging.getLogger("agentpool").setLevel(logging.CRITICAL)
    logging.getLogger("yamling").setLevel(logging.CRITICAL)

    # Mock ConfigStore
    with mock.patch("agentpool_cli.agent.agent_store") as mock_store:
        # Setup basic mock behavior
        mock_store.get_active.return_value = None
        mock_store.get_config.side_effect = KeyError("Not found")
        mock_store.list_configs.return_value = []
        yield


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    """Create a minimal test config file."""
    config_path = tmp_path / "test_config.yml"
    config_path.write_text(TEST_CONFIG)
    return config_path


def test_list_agents_command(config_file: Path):
    """Test that list command runs and returns expected format."""
    result = runner.invoke(cli, ["list-agents", "--config", str(config_file)])
    assert result.exit_code == 0
    assert "test_agent" in result.stdout


@mock.patch("agentpool_cli.agent.agent_store")
def test_add_agent_command(mock_store: mock.MagicMock, tmp_path: Path, config_file: Path):
    """Test that add command runs successfully."""
    result = runner.invoke(agent_cli, ["add", "test", str(config_file)])
    assert result.exit_code == 0
    assert "Added agent configuration" in result.stdout
    mock_store.add_config.assert_called_once_with("test", str(config_file))


@mock.patch("agentpool_cli.agent.agent_store")
def test_set_agent_command(mock_store: mock.MagicMock, config_file: Path):
    """Test that set command runs."""
    # Configure mock to simulate existing config
    mock_store.get_config.return_value = str(config_file)
    result = runner.invoke(agent_cli, ["set", "test"])
    assert result.exit_code == 0
    assert "Set 'test' as active" in result.stdout
    mock_store.set_active.assert_called_once_with("test")


def test_config_show_rejects_unknown_format():
    """It printed nothing and exited with 0."""
    result = runner.invoke(cli, ["config", "show", "--format", "jsno"])
    assert result.exit_code == 2
    assert "'jsno'" in result.output


@pytest.mark.parametrize("output_format", ["text", "json", "yaml"])
def test_config_show_formats(output_format: str):
    result = runner.invoke(cli, ["config", "show", "--format", output_format])
    assert result.exit_code == 0, result.output
    assert result.stdout.strip()


# Create runner once
runner = CliRunner()
if __name__ == "__main__":
    pytest.main([__file__])


@pytest.mark.parametrize("fails", [False, True])
def test_serve_acp_skips_the_last_garbage_collection(
    config_file: Path, monkeypatch: pytest.MonkeyPatch, fails: bool
) -> None:
    """With everything imported it took seconds; the process has to end soon after its client.

    Only once the server has closed what it had open.
    """
    at_exit: list[object] = []

    def run(coro: Coroutine[Any, Any, None]) -> None:
        coro.close()
        assert gc.freeze not in at_exit
        if fails:
            raise RuntimeError

    monkeypatch.setattr(atexit, "register", at_exit.append)
    monkeypatch.setattr(asyncio, "run", run)
    result = CliRunner().invoke(cli, ["serve-acp", str(config_file)])
    assert result.exit_code == (1 if fails else 0), result.output
    assert (gc.freeze in at_exit) is not fails
