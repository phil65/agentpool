"""The OpenCode server refuses to expose the agents on the network without a password."""

from typing import TYPE_CHECKING

import pytest
import typer
from typer.testing import CliRunner

from agentpool import AgentPool
from agentpool_cli.serve_opencode import opencode_command
from agentpool_server.opencode_v2_server.server import OpenCodeV2Server


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def no_password_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENCODE_PASSWORD", raising=False)
    monkeypatch.delenv("OPENCODE_SERVER_PASSWORD", raising=False)


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_a_loopback_host_needs_no_password(host: str) -> None:
    server = OpenCodeV2Server(AgentPool(), host=host)
    assert server.host == host


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.10", "example.com"])
def test_a_network_host_without_a_password_is_refused(host: str) -> None:
    with pytest.raises(ValueError, match="requires a password"):
        OpenCodeV2Server(AgentPool(), host=host)


def test_a_network_host_with_a_password_is_served() -> None:
    server = OpenCodeV2Server(AgentPool(), host="0.0.0.0", password="secret")
    assert server.password == "secret"


def test_the_password_can_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENCODE_PASSWORD", "secret")
    OpenCodeV2Server(AgentPool(), host="0.0.0.0")


def test_unauthenticated_network_serving_is_an_explicit_choice() -> None:
    server = OpenCodeV2Server(AgentPool(), host="0.0.0.0", allow_unauthenticated=True)
    assert server.password is None


def test_the_cli_refuses_before_starting(tmp_path: Path) -> None:
    config = tmp_path / "agentpool.yml"
    config.write_text('agents:\n  assistant:\n    type: native\n    model: "test:hi"\n')
    app = typer.Typer()
    app.command()(opencode_command)
    result = CliRunner().invoke(app, [str(config), "--host", "0.0.0.0"])
    assert result.exit_code == 2  # click: usage error
    assert "OPENCODE_PASSWORD" in result.output
