"""Live ACP integration test for Google Antigravity CLI (`agy acp`).

Skipped unless `agy` is on PATH and `AGENTPOOL_LIVE_AGY=1` is set (never runs in CI).

Run manually with:
    AGENTPOOL_LIVE_AGY=1 uv run pytest tests/agents/acp_agent/test_agy_live.py -m integration -v
"""

import os
import shutil
from typing import TYPE_CHECKING

import pytest

from agentpool import AgentPool, AgentsManifest
from agentpool.models.acp_agents import ACPAgentConfig
from agentpool.tools.decisions import Approve
from agentpool.ui.mock_provider import MockInputProvider


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = [
    pytest.mark.integration,
    pytest.mark.live_model,
    pytest.mark.skipif(
        os.environ.get("AGENTPOOL_LIVE_AGY") != "1" or shutil.which("agy") is None,
        reason="Set AGENTPOOL_LIVE_AGY=1 with `agy` on PATH to run live Antigravity ACP tests",
    ),
]


async def test_agy_acp_read_memory_and_shell_confirmation(tmp_path: Path) -> None:
    """Verify file reading, session memory, and shell permission confirmation via `agy acp`."""
    notes = tmp_path / "notes.txt"
    notes.write_text("zephyr harbor lantern\n", encoding="utf-8")

    provider = MockInputProvider(tool_confirmation=Approve())
    manifest = AgentsManifest(
        agents={
            "gemini": ACPAgentConfig(
                command="agy",
                args=["acp"],
                cwd=str(tmp_path),
            ),
        }
    )

    async with AgentPool(manifest, input_provider=provider) as pool:
        agent = pool.get_agent("gemini")

        # (a) Read notes.txt and answer with its first word
        first = await agent.run(
            "Read notes.txt in the current directory and reply with ONLY its first word. "
            "Also remember the code 7419 for my next message."
        )
        assert "zephyr" in first.content.lower(), f"Expected 'zephyr' in {first.content!r}"

        # (b) Second run in the same session remembers something from the first
        second = await agent.run(
            "What 4-digit code did I ask you to remember? Reply with ONLY the digits, no tools."
        )
        assert "7419" in second.content, f"Expected '7419' in {second.content!r}"

        # (c) A shell command raises a tool confirmation through the input provider
        confirmations_before = sum(
            1 for call in provider.calls if call.method == "get_tool_confirmation"
        )
        third = await agent.run(
            "Run the shell command `echo agy-confirm-ok` and reply with its output."
        )
        confirmations = [call for call in provider.calls if call.method == "get_tool_confirmation"]
        assert len(confirmations) > confirmations_before, (
            f"Expected shell command to trigger get_tool_confirmation; calls={provider.calls!r}"
        )
        assert "agy-confirm-ok" in third.content, f"Expected 'agy-confirm-ok' in {third.content!r}"
