"""Session operations and permissions of the OpenCode V2 server (#70)."""

from typing import TYPE_CHECKING, Any

from pydantic_ai.models.function import AgentInfo, FunctionModel

from agentpool import Agent

from .conftest import create_session, prompt_and_wait


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from httpx2 import AsyncClient
    from pydantic_ai import ModelMessage

    from agentpool_server.opencode_v2_server.state import ServerState


async def test_generate_sees_the_sessions_history(
    client: AsyncClient, state: ServerState, pool: Any
) -> None:
    """#70.1: generate runs on the session's pool session, not the agent's own."""
    seen: list[int] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(len(messages))
        yield f"saw {len(messages)} msgs"

    agent = pool.all_agents["helper"]
    assert isinstance(agent, Agent)
    agent._model = FunctionModel(stream_function=stream)
    sid = await create_session(client, agent="helper")
    await prompt_and_wait(client, sid, "first")
    agent_session_before = agent.session_id

    response = await client.post(f"/api/session/{sid}/generate", json={"prompt": "summarize"})

    assert response.status_code == 200, response.text
    assert seen == [1, 3]  # The first turn (prompt and answer), then the generate prompt
    assert response.json()["data"]["text"] == "saw 3 msgs"
    assert agent.session_id == agent_session_before  # The agent's own session untouched
    session = pool.sessions.get(sid)
    assert session is not None
    assert len(session.history.get_history()) == 2  # Generating doesn't change the history
