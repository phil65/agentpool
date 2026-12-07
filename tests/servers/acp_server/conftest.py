"""Test fixtures for ACP tests."""

from unittest.mock import AsyncMock

from aclientp.schema import v2
import pytest

from agentpool import Agent
from agentpool.delegation import AgentPool
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent


@pytest.fixture
def mock_connection() -> AsyncMock:
    """Create a mock ACP v2 connection."""
    return AsyncMock()


@pytest.fixture
def mock_agent_pool_with_agent() -> tuple[AgentPool, Agent]:
    """Create a mock agent pool with a test agent, returning both."""

    def simple_callback(message: str) -> str:
        return f"Test response: {message}"

    pool = AgentPool()
    agent = Agent.from_callback(name="test_agent", callback=simple_callback, agent_pool=pool)
    pool.register("test_agent", agent)
    return pool, agent


@pytest.fixture
def mock_agent_pool(mock_agent_pool_with_agent: tuple[AgentPool, Agent]) -> AgentPool:
    """Create a mock agent pool with a test agent."""
    return mock_agent_pool_with_agent[0]


@pytest.fixture
def default_test_agent(mock_agent_pool_with_agent: tuple[AgentPool, Agent]) -> Agent:
    """Get the default test agent from the mock pool."""
    return mock_agent_pool_with_agent[1]


@pytest.fixture
def client_capabilities() -> v2.ClientCapabilities:
    """Create v2 client capabilities for testing."""
    return v2.ClientCapabilities()


@pytest.fixture
def mock_acp_agent(mock_connection: AsyncMock, default_test_agent: Agent) -> AgentPoolACPAgent:
    """Create a mock ACP agent for testing."""
    return AgentPoolACPAgent(conn=mock_connection, default_agent=default_test_agent)


@pytest.fixture
def acp_agent(mock_connection: AsyncMock, default_test_agent: Agent) -> AgentPoolACPAgent:
    """Alias for mock_acp_agent - used by some tests."""
    return AgentPoolACPAgent(conn=mock_connection, default_agent=default_test_agent)
