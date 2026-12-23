from pydantic_ai.models.test import TestModel
import pytest

from agentpool import Agent, AgentPool
from agentpool.messaging import ChatMessage
from agentpool.talk import ConnectionRegistry, Talk
from agentpool.talk.registry import ConnectionRegistryError


@pytest.fixture
async def pool():
    """Create agent pool with test agents."""
    pool = AgentPool()

    async with pool:
        agent = Agent("agent1", model=TestModel())
        await pool.add_agent(agent)
        agent = Agent("agent2", model=TestModel())
        await pool.add_agent(agent)
        agent = Agent("agent3", model=TestModel())
        await pool.add_agent(agent)

        yield pool


async def test_registry_captures_agent_interaction(pool: AgentPool):
    """Test that registry captures real agent interactions."""
    messages: list[Talk.ConnectionProcessed] = []
    pool.connection_registry.message_flow.connect(messages.append)

    # Get agents and set up connection
    agent1 = pool.get_agent("agent1")
    agent2 = pool.get_agent("agent2")
    agent1.connect_to(agent2, name="test_talk")
    await agent1.run("Test message")

    # Verify flow was captured
    assert len(messages) == 1
    assert messages[0].source == agent1
    assert messages[0].targets == [agent2]


async def test_chained_communication(pool: AgentPool):
    """Test message flow through chain of agents."""
    messages: list[Talk.ConnectionProcessed] = []
    pool.connection_registry.message_flow.connect(messages.append)

    # Set up chain: agent1 -> agent2 -> agent3
    agent1 = pool.get_agent("agent1")
    agent2 = pool.get_agent("agent2")
    agent3 = pool.get_agent("agent3")

    # Create chain with named connections
    agent1.connect_to(agent2, name="chain1")
    agent2.connect_to(agent3, name="chain2")

    # Trigger chain
    await agent1.run("Start chain")

    # Should capture both flows
    assert len(messages) == 2
    assert messages[0].source == agent1
    assert messages[0].targets == [agent2]
    assert messages[1].source == agent2
    assert messages[1].targets == [agent3]


async def test_broadcast_communication(pool: AgentPool):
    """Test broadcasting to multiple agents."""
    messages: list[Talk.ConnectionProcessed] = []
    pool.connection_registry.message_flow.connect(messages.append)

    # Set up broadcast: agent1 -> [agent2, agent3]
    agent1 = pool.get_agent("agent1")
    agent2 = pool.get_agent("agent2")
    agent3 = pool.get_agent("agent3")

    # Create individual connections for broadcast
    agent1.connect_to(agent2, name="broadcast1")
    agent1.connect_to(agent3, name="broadcast2")

    # Send broadcast
    await agent1.run("Broadcast message")

    # Should capture two events, one for each target
    assert len(messages) == 2
    targets = {t for m in messages for t in m.targets}
    assert targets == {agent2, agent3}
    assert all(m.source == agent1 for m in messages)


async def test_registry_follows_only_registered_talks():
    """Replaced and removed talks no longer reach the registry's message flow."""
    registry = ConnectionRegistry()
    flow: list[Talk.ConnectionProcessed] = []
    registry.message_flow.connect(flow.append)
    agents = [Agent(name, model=TestModel()) for name in ("a", "b")]
    talks = [Talk(agents[0], [agents[1]], name="talk") for _ in range(4)]
    events = [
        Talk.ConnectionProcessed(
            message=ChatMessage(content=str(i), role="user"),
            source=agents[0],
            targets=[agents[1]],
            queued=False,
            connection_type="run",
        )
        for i in range(4)
    ]

    async def emit_all() -> list[str]:
        flow.clear()
        for talk, event in zip(talks, events, strict=True):
            await talk.connection_processed.emit(event)
        return [event.message.content for event in flow]

    registry.register("x", talks[0])
    registry.register("x", talks[1], replace=True)
    registry["y"] = talks[2]
    registry["z"] = talks[3]
    with pytest.raises(ConnectionRegistryError):
        registry.register("y", talks[0])
    assert await emit_all() == ["1", "2", "3"]
    del registry["y"]
    assert await emit_all() == ["1", "3"]
    assert registry.pop("x") is talks[1]
    assert await emit_all() == ["3"]
    registry.reset()
    assert await emit_all() == []


if __name__ == "__main__":
    pytest.main([__file__, "-vv"])
