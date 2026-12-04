"""Session operations and permissions of the OpenCode V2 server (#70)."""

from typing import TYPE_CHECKING, Any

from pydantic_ai.models.function import AgentInfo, FunctionModel

from agentpool import Agent

from .conftest import create_session, messages, prompt_and_wait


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


def _user_texts(items: list[dict[str, Any]]) -> list[str]:
    return [m["text"] for m in items if m["type"] == "user"]


async def test_a_fork_before_a_prompt_leaves_that_prompt_behind(
    client: AsyncClient, state: ServerState
) -> None:
    """#70.2: the excluded prompt neither waits in the fork's inbox nor keeps it busy."""
    sid = await create_session(client)
    await prompt_and_wait(client, sid, "first")
    await prompt_and_wait(client, sid, "second")
    second = [m for m in await messages(client, sid) if m["type"] == "user"][1]
    response = await client.post(f"/api/session/{sid}/fork", json={"before": second["id"]})
    fork = response.json()["data"]
    child = state.sessions[fork["id"]]
    assert not child.projection.inbox
    assert (child.info.time.busy or 0) <= (child.info.time.idle or 0)

    await prompt_and_wait(client, fork["id"], "third")

    assert _user_texts(await messages(client, fork["id"])) == ["first", "third"]


async def test_a_fork_of_a_reverted_session_keeps_the_revert(client: AsyncClient) -> None:
    """#70.3: the turns a revert dropped don't come back in a fork."""
    sid = await create_session(client)
    await prompt_and_wait(client, sid, "first")
    await prompt_and_wait(client, sid, "second")
    target = [m for m in await messages(client, sid) if m["type"] == "user"][1]
    await client.post(f"/api/session/{sid}/revert/stage", json={"messageID": target["id"]})
    assert (await client.post(f"/api/session/{sid}/revert/commit")).status_code == 204

    response = await client.post(f"/api/session/{sid}/fork", json={})

    fork = response.json()["data"]
    source_types = [m["type"] for m in await messages(client, sid)]
    assert [m["type"] for m in await messages(client, fork["id"])] == source_types
    assert _user_texts(await messages(client, fork["id"])) == ["first"]
