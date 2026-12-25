"""`agentpool ui desktop` and the OpenCode config file it edits."""

import json
from pathlib import Path
import socket
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from agentpool_cli import ui


if TYPE_CHECKING:
    from collections.abc import Iterator


COMMENTED_CONFIG = """{
  // my model
  "model": "anthropic/claude-sonnet-4-5",
}
"""


@pytest.fixture
def config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    path = tmp_path / ".config" / "opencode" / "config.json"
    path.parent.mkdir(parents=True)
    return path


@pytest.fixture
def launched(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the commands started instead of starting them."""
    commands: list[str] = []

    def popen(command: list[str], **kwargs: object) -> SimpleNamespace:
        commands.append(command[0])
        return SimpleNamespace(
            wait=lambda *a, **k: 0,
            send_signal=lambda s: None,
            kill=lambda: None,
        )

    monkeypatch.setattr(ui.subprocess, "Popen", popen)
    monkeypatch.setattr(ui.platform, "system", lambda: "Linux")
    return commands


@pytest.fixture
def port() -> Iterator[int]:
    """A listening socket in place of the OpenCode server."""
    with socket.create_server(("127.0.0.1", 0)) as listener:
        yield listener.getsockname()[1]


@pytest.mark.parametrize("args", [["--attach"], [], ["--attach", "--port", "0"]])
def test_unparsable_config_is_left_alone(
    config_file: Path,
    launched: list[str],
    port: int,
    args: list[str],
) -> None:
    config_file.write_text(COMMENTED_CONFIG)
    if "--port" not in args:
        args = [*args, "--port", str(port)]

    result = CliRunner().invoke(ui.ui_app, ["desktop", *args])

    assert result.exit_code == 1
    assert str(config_file) in result.stderr
    assert config_file.read_text() == COMMENTED_CONFIG
    assert not launched


@pytest.mark.parametrize("args", [["--attach"], []])
def test_server_entry_is_added_to_existing_config(
    config_file: Path,
    launched: list[str],
    port: int,
    args: list[str],
) -> None:
    config_file.write_text('{"model": "m"}')
    config_file.chmod(0o640)

    result = CliRunner().invoke(ui.ui_app, ["desktop", *args, "--port", str(port)])

    assert result.exit_code == 0, result.output
    assert json.loads(config_file.read_text()) == {
        "model": "m",
        "server": {"hostname": "127.0.0.1", "port": port},
    }
    if sys.platform != "win32":  # Windows has no group or other permission bits
        assert config_file.stat().st_mode & 0o777 == 0o640
    assert list(config_file.parent.iterdir()) == [config_file]


def test_symlinked_config_stays_a_symlink(
    config_file: Path,
    launched: list[str],
    tmp_path: Path,
) -> None:
    target = tmp_path / "dotfiles.json"
    target.write_text('{"model": "m"}')
    config_file.symlink_to(target)

    result = CliRunner().invoke(ui.ui_app, ["desktop", "--attach", "--port", "1234"])

    assert result.exit_code == 0, result.output
    assert config_file.is_symlink()
    assert json.loads(target.read_text())["server"]["port"] == 1234
