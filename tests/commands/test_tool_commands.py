"""Tool slash commands answer unknown tool names (#78.3)."""

import pytest
from slashed import CommandContext, CommandError

from agentpool import Agent


class _Output:
    def __init__(self) -> None:
        self.lines: list[str] = []

    async def print(self, message: str) -> None:
        self.lines.append(message)


async def _command(agent: Agent[None], line: str) -> str:
    output = _Output()
    ctx = CommandContext(output=output, data=agent.get_context(), command_store=agent.command_store)
    await agent.command_store.execute_command(line, ctx)
    return "\n".join(output.lines)


async def test_showing_an_unknown_tool_says_it_is_not_found() -> None:
    async with Agent[None](name="a", model="test") as agent:
        assert "not found" in await _command(agent, "show-tool missing")


@pytest.mark.parametrize("command", ["enable-tool", "disable-tool"])
async def test_switching_an_unknown_tool_is_a_command_error(command: str) -> None:
    async with Agent[None](name="a", model="test") as agent:
        with pytest.raises(
            CommandError, match=f"Failed to {command.split('-', maxsplit=1)[0]} tool"
        ):
            await _command(agent, f"{command} missing")
