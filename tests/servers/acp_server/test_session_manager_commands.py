"""ACPSessionManager: background command-list updates."""

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

from agentpool_server.acp_server.session_manager import ACPSessionManager


if TYPE_CHECKING:
    import pytest


async def test_command_updates_are_superseded_and_finished_on_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = SimpleNamespace(metadata_generated=Mock())
    manager = ACPSessionManager(pool=SimpleNamespace(storage=storage))  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]

    async def slow_update(*_args: Any) -> None:
        await asyncio.sleep(10)

    monkeypatch.setattr(manager, "_update_all_sessions_commands", slow_update)
    async with manager:
        manager._on_commands_updated()
        first = manager._command_update_task
        manager._on_commands_updated()
        second = manager._command_update_task
        assert first is not None
        assert second is not None
        assert first is not second
        await asyncio.sleep(0)
        assert first.cancelled(), "a newer update supersedes the running one"
    assert second.done(), "leaving the manager does not leave the update running"
