"""ACP server fixes (#60): v2 prompt race, requires_action, swap_pool, command tool names."""

import asyncio
from typing import TYPE_CHECKING, Any

from aclientp.schema import v2
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agentpool import Agent, AgentPool
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent
from tests.servers.acp_server.test_v2_agent import TIMEOUT, _new_session, _prompt, _serve


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from pydantic_ai import ModelMessage


async def test_back_to_back_prompts_serialize_cleanly(tmp_path: Any) -> None:
    """#60.1: a second prompt accepted before turn 1 starts never races a second turn.

    With RFD #1261 prompt delivery, when turn 1 finishes without a mid-turn safe point,
    the waiting second prompt starts turn 2 after turn 1's ``idle`` (strictly serialized).
    """
    seen: list[str] = []

    async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(str(messages[-1].parts[-1].content))  # type: ignore[union-attr]
        yield "ok"

    async with _serve(FunctionModel(stream_function=reply)) as (conn, recorder, _):
        session_id = await _new_session(conn, str(tmp_path))
        p1, p2 = await asyncio.gather(
            conn.prompt(_prompt(session_id, "first")), conn.prompt(_prompt(session_id, "second"))
        )
        while len(recorder.of(v2.IdleStateSessionUpdate)) < 2:
            await recorder.wait_idle()
    states = [
        u.state
        for u in recorder.updates
        if isinstance(u, v2.RunningStateSessionUpdate | v2.IdleStateSessionUpdate)
    ]
    assert states == ["running", "idle", "running", "idle"]
    assert p1.message_id != p2.message_id
    assert any("first" in text for text in seen)
    assert any("second" in text for text in seen)


class _FailingConnection:
    def __init__(self) -> None:
        self.fail = True

    async def session_update(self, params: v2.UpdateSessionNotification) -> None:
        if self.fail:
            self.fail = False
            raise ConnectionError("lost")

    async def request_permission(self, params: Any) -> v2.RequestPermissionResponse:
        return v2.RequestPermissionResponse(outcome=v2.CancelledPermissionOutcome())


async def test_a_failed_requires_action_update_does_not_wedge_the_count() -> None:
    """#60.3: the waiting count goes down when sending requires_action fails.

    A failed send no longer raises at all: the session outlives its connection.
    """
    from agentpool_server.acp_server.session import ACPSession

    async with AgentPool() as pool:
        agent = Agent(name="a", model="test", agent_pool=pool)
        pool.register("a", agent)
        handler = AgentPoolACPAgent(_FailingConnection(), default_agent=agent)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        session = ACPSession(session_id="s", agent=agent, cwd="/tmp", acp_agent=handler)
        async with session._awaiting_user("s"):
            assert session.requires_action
        assert session._waiting == {}
        await session.close()
        await handler.aclose()


async def test_swap_pool_rebinds_the_title_signal_and_new_connections_get_the_new_agent(
    tmp_path: Any,
) -> None:
    """#60.4a/b: titles of the new pool reach the connection; new connections use its agent."""
    from agentpool_server.acp_server import server as server_module
    from agentpool_server.acp_server.server import ACPServer

    async with AgentPool() as old_pool, AgentPool() as new_pool:
        old_agent = Agent(name="old", model="test")
        new_agent = Agent(name="new", model="test")
        await old_pool.add_agent(old_agent)
        await new_pool.add_agent(new_agent)
        server = ACPServer(old_pool)

        async def swap_pool(config_path: str, agent_name: str | None = None) -> Any:
            server.pool = new_pool
            return new_agent

        server.swap_pool = swap_pool  # type: ignore[method-assign]
        factories: dict[str, Any] = {}

        async def fake_serve(*, v2_agent: Any = None, **kwargs: Any) -> None:
            factories.update(v2=v2_agent)

        handler = AgentPoolACPAgent(conn=object(), default_agent=old_agent, server=server)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        callback = server.session_manager._on_metadata_generated
        assert callback in old_pool.storage.metadata_generated._async_callbacks
        other = AgentPoolACPAgent(conn=object(), default_agent=old_agent, server=server)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        await handler.swap_pool("unused.yml")
        # Every open connection follows: the old pool's agent is closed
        assert handler.default_agent is new_agent
        assert other.default_agent is new_agent
        await other.aclose()
        assert callback not in old_pool.storage.metadata_generated._async_callbacks
        assert callback in new_pool.storage.metadata_generated._async_callbacks
        await handler.aclose()  # The server's sessions (and their titles) outlive it
        assert callback in new_pool.storage.metadata_generated._async_callbacks

        original = server_module.serve
        server_module.serve = fake_serve  # type: ignore[assignment]
        try:
            await server._start_async()
        finally:
            server_module.serve = original  # type: ignore[assignment]
        connection = factories["v2"](object())
        assert connection.default_agent is new_agent
        await asyncio.wait_for(connection.aclose(), TIMEOUT)
        # The server stopped: its sessions closed, titles no longer followed
        assert callback not in new_pool.storage.metadata_generated._async_callbacks


async def test_command_tool_calls_carry_the_command_name() -> None:
    """A slash command's tool call names the command, so clients learn the tool name."""
    from types import SimpleNamespace

    from agentpool_server.acp_server.v2_output import V2SessionOutput

    updates: list[v2.SessionUpdate] = []

    async def send_update(update: v2.SessionUpdate) -> None:
        updates.append(update)

    session = SimpleNamespace(cwd="/tmp", send_update=send_update)
    output = V2SessionOutput(session)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
    await output.command_started("c1", "Fetching repository: x", "fetch", name="fetch-repo")
    [start] = updates
    assert isinstance(start, v2.ToolCallSessionUpdate)
    assert (start.name, start.title, start.kind) == (
        "fetch-repo",
        "Fetching repository: x",
        "fetch",
    )
