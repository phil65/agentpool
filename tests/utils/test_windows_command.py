"""Spawning npm's ``.cmd`` shims on Windows: bare names resolve to a full path (#82)."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import pytest

from agentpool.utils.subprocess_utils import resolve_windows_command


def _fake_which(found: dict[str, str]) -> Any:
    """A ``shutil.which`` that finds the full paths in ``found`` (keyed by the looked-up path)."""

    def which(cmd: str | os.PathLike[str], *_args: Any, **_kwargs: Any) -> str | None:
        return found.get(os.fspath(cmd))

    return which


def test_bare_name_resolves_on_windows(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    shim = str(tmp_path / "npx.cmd")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("PATH", os.pathsep.join(["relative", str(tmp_path)]))
    monkeypatch.setattr(shutil, "which", _fake_which({str(tmp_path / "npx"): shim}))
    assert resolve_windows_command("npx") == shim


def test_relative_path_entries_are_not_searched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Only absolute PATH entries: a relative one would resolve against the working dir."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("PATH", "relative")
    found = {str(Path("relative/npx")): str(Path("relative/npx.cmd"))}
    monkeypatch.setattr(shutil, "which", _fake_which(found))
    assert resolve_windows_command("npx") == "npx"


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_other_platforms_keep_the_command(monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(shutil, "which", _fake_which({"npx": "/usr/bin/npx"}))
    assert resolve_windows_command("npx") == "npx"


def test_a_command_with_a_directory_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(shutil, "which", _fake_which({}))
    command = str(Path("tools/agent.exe"))
    assert resolve_windows_command(command) == command


async def test_acp_node_spawns_the_resolved_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import anyio

    from agentpool.agents.acp_agent import ACPAgent

    shim = str(tmp_path / "codex-acp.cmd")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("PATH", str(tmp_path))
    found = {str(tmp_path / "codex-acp"): shim}
    monkeypatch.setattr(shutil, "which", _fake_which(found))
    spawned: list[list[str]] = []

    async def open_process(cmd: list[str], **_kwargs: Any) -> Any:
        spawned.append(cmd)
        raise OSError("not spawned in this test")

    monkeypatch.setattr(anyio, "open_process", open_process)
    agent = ACPAgent(command="codex-acp", args=["--flag"], name="node")
    with pytest.raises(OSError, match="not spawned"):
        await agent._start_process()
    assert spawned == [[shim, "--flag"]]


async def test_opencode_spawns_the_resolved_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import asyncio

    from agentpool.agents.opencode_v2_agent import OpenCodeV2Agent

    shim = str(tmp_path / "opencode.cmd")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("PATH", str(tmp_path))
    found = {str(tmp_path / "opencode"): shim}
    monkeypatch.setattr(shutil, "which", _fake_which(found))
    spawned: list[str] = []

    async def create_subprocess_exec(program: str, *_args: Any, **_kwargs: Any) -> Any:
        spawned.append(program)
        raise OSError("not spawned in this test")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_subprocess_exec)
    agent = OpenCodeV2Agent(name="oc", env=tmp_path)
    with pytest.raises(OSError, match="not spawned"):
        await agent._spawn_server()
    assert spawned == [shim]


@pytest.mark.skipif(sys.platform != "win32", reason="CreateProcess and .cmd shims: Windows")
def test_a_cmd_shim_on_path_spawns(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """For real: the bare name fails to spawn, the resolved one runs the shim."""
    (tmp_path / "shimmed.cmd").write_text("@echo shim ran\r\n")
    monkeypatch.setenv("PATH", os.pathsep.join([str(tmp_path), os.environ.get("PATH", "")]))
    with pytest.raises(FileNotFoundError):
        subprocess.run(["shimmed"], check=False)
    resolved = resolve_windows_command("shimmed")
    assert Path(resolved).name.lower() == "shimmed.cmd"
    result = subprocess.run([resolved], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "shim ran"
