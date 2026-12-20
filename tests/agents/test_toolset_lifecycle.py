"""Every agent type attaches its toolset providers to itself and enters them once."""

from typing import TYPE_CHECKING, Any, Self
from unittest.mock import AsyncMock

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
