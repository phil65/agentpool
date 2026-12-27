"""The OpenCode session behind a served one, for agents that run on an OpenCode server."""

from typing import TYPE_CHECKING, Any

from agentpool.agents.opencode_v2_agent import OpenCodeV2Agent


if TYPE_CHECKING:
    from agentpool_server.opencode_v2_server.session import V2Session
    from agentpool_server.opencode_v2_server.state import ServerState


async def backend_session(
    state: ServerState, session: V2Session
) -> tuple[OpenCodeV2Agent[Any], str] | None:
    """The agent of ``session`` and its session on the agent's server.

    None for other agents, and before the first turn on this one.
    """
    node = state.catalog.get_node(session.info.agent or state.catalog.default_agent_name())
    if not isinstance(node, OpenCodeV2Agent):
        return None
    if (live := state.pool.sessions.get(session.id)) is not None:
        data = live.data
    else:  # Not opened since the server started
        data = await state.storage.load_session(session.id)
    if data is None or data.agent_name != node.name or data.sdk_session_id is None:
        return None
    return node, data.sdk_session_id
