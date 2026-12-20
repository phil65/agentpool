"""Every agent type attaches its toolset providers to itself and enters them once."""

from typing import TYPE_CHECKING, Any, Self
from unittest.mock import AsyncMock

import pytest

from agentpool import Agent
from agentpool.agents.acp_agent import ACPAgent
from agentpool.resource_providers import ResourceProvider


if TYPE_CHECKING:
    from types import TracebackType

    from agentpool.agents.base_agent import BaseAgent


class RecordingProvider(ResourceProvider):
    """Records how the agent treats it."""

    def __init__(self) -> None:
        super().__init__(name="recording")
        self.events: list[str] = []
        self.agent: BaseAgent[Any, Any] | None = None

    def attach_agent(self, agent: BaseAgent[Any, Any]) -> None:
        self.agent = agent
        self.events.append("attach")

    async def __aenter__(self) -> Self:
        self.events.append("enter")
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.events.append("exit")


async def test_native_agent_enters_its_toolsets() -> None:
    provider = RecordingProvider()
    agent = Agent("a", model="test", toolsets=[provider])
    async with agent:
        assert provider.events == ["attach", "enter"]
        assert provider.agent is agent
    assert provider.events == ["attach", "enter", "exit"]
    async with agent:  # Entered again after exiting
        pass
    assert provider.events == ["attach", "enter", "exit"] * 2


async def test_bridged_agent_enters_its_toolsets_once() -> None:
    provider = RecordingProvider()
    agent = ACPAgent(command="true", name="external", tool_providers=[provider])
    agent._tool_bridge.start = AsyncMock()  # type: ignore[method-assign]
    await agent._setup_toolsets()
    await agent._setup_toolsets()  # A backend reconnecting sets its toolsets up again
    assert provider.events == ["attach", "enter"]
    assert provider.agent is agent
    await agent._exit_toolsets()
    assert provider.events == ["attach", "enter", "exit"]


class BrokenProvider(RecordingProvider):
    """Fails to open."""

    async def __aenter__(self) -> Self:
        raise RuntimeError("cannot open")


async def test_entered_toolsets_are_closed_when_a_later_one_fails() -> None:
    good, broken = RecordingProvider(), BrokenProvider()
    agent = ACPAgent(command="true", name="external", tool_providers=[good, broken])
    agent._tool_bridge.start = AsyncMock()  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="cannot open"):
        await agent._setup_toolsets()
    assert good.events == ["attach", "enter", "exit"]  # Nothing keeps running
    assert agent._entered_toolsets == []


async def test_bridged_agent_closes_toolsets_before_its_backend() -> None:
    provider = RecordingProvider()
    agent = ACPAgent(command="true", name="external", tool_providers=[provider])
    agent._tool_bridge.start = AsyncMock()  # type: ignore[method-assign]
    await agent._setup_toolsets()

    async def cleanup() -> None:
        provider.events.append("backend closed")

    agent._cleanup = cleanup  # type: ignore[method-assign]
    await agent.__aexit__(None, None, None)
    assert provider.events == ["attach", "enter", "exit", "backend closed"]


async def test_a_toolset_failing_to_close_does_not_stop_the_teardown() -> None:
    class Stuck(RecordingProvider):
        async def __aexit__(self, *args: object) -> None:
            raise RuntimeError("cannot close")

    provider = Stuck()
    agent = Agent("a", model="test", toolsets=[provider])
    await agent.__aenter__()
    await agent.__aexit__(None, None, None)  # Logged, not raised
    assert agent._entered_toolsets == []
