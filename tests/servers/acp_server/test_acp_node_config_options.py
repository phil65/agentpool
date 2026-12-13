"""An ACP node behind the ACP server: config options before its session's first prompt.

Issue #82 #3: ``session/new`` reported no options for a session of an ACP node, a picker
change before the first prompt failed with an internal error, and options sent with
``session/new`` were dropped. Wire: client -> serve-acp -> ACPAgent -> serve-acp -> native.
"""

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from aclientp.schema import v2
from aclientp.v2.agent import AgentSideConnection
from aclientp.v2.client import Client, ClientSideConnection
from pydantic_ai.models.test import TestModel
import pytest

from agentpool import Agent, AgentPool, AgentsManifest
from agentpool.agents.acp_agent import ACPAgent
from agentpool_config.storage import SQLStorageConfig, StorageConfig
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent
from tests.agents.acp_agent.test_native_steer import _pipe_pair


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator


pytestmark = pytest.mark.timeout(60)
TIMEOUT = 10.0


class _Client(Client):
    def __init__(self) -> None:
        self.idle: asyncio.Queue[v2.IdleStateSessionUpdate] = asyncio.Queue()

    async def session_update(self, params: v2.UpdateSessionNotification) -> None:
        if isinstance(params.update, v2.IdleStateSessionUpdate):
            self.idle.put_nowait(params.update)


@asynccontextmanager
async def _stack() -> AsyncGenerator[tuple[ClientSideConnection, _Client, ACPAgent[None]]]:
    """A client of serve-acp whose default agent is an ACP node (``mode`` default ``never``)."""
    storage = StorageConfig(providers=[SQLStorageConfig(url="sqlite+aiosqlite:///:memory:")])
    outer_storage = StorageConfig(providers=[SQLStorageConfig(url="sqlite+aiosqlite:///:memory:")])
    async with (
        AgentPool(AgentsManifest(storage=storage)) as inner_pool,
        AgentPool(AgentsManifest(storage=outer_storage)) as outer_pool,
    ):
        native = Agent(name="native", model=TestModel(custom_output_text="ok"))
        inner_pool.register("native", native)
        native.agent_pool = inner_pool
        (node_reader, node_writer), (inner_reader, inner_writer) = _pipe_pair()
        inner = AgentSideConnection(
            lambda conn: AgentPoolACPAgent(conn, default_agent=native, load_skills=False),
            inner_writer,
            inner_reader,
        )
        node = ACPAgent(
            command="true",
            name="node",
            cwd="/tmp",
            agent_pool=outer_pool,
            enable_logging=False,
            config_defaults={"mode": "never"},
        )
        await node._initialize(node_reader, node_writer)
        await node._create_session()  # What connecting does
        outer_pool.register("node", node)
        (client_reader, client_writer), (outer_reader, outer_writer) = _pipe_pair()
        outer = AgentSideConnection(
            lambda conn: AgentPoolACPAgent(conn, default_agent=node, load_skills=False),
            outer_writer,
            outer_reader,
        )
        client = _Client()
        conn = ClientSideConnection(client, client_writer, client_reader)
        try:
            await conn.initialize(
                v2.InitializeRequest(
                    protocol_version=2, info=v2.Implementation(name="test", version="0.1")
                )
            )
            yield conn, client, node
        finally:
            await conn.close()
            await outer.close()
            await node._cleanup()
            await inner.close()


def _values(options: object) -> dict[str, str | bool]:
    assert isinstance(options, list)
    return {
        o.config_id: o.current_value
        for o in options
        if isinstance(o, v2.SelectSessionConfigOption | v2.BooleanSessionConfigOption)
    }


async def _child_options(conn: ClientSideConnection, session_id: str) -> dict[str, str | bool]:
    request = v2.SessionOptionsRequest(session_id=session_id, cwd="/tmp")
    response = await conn.session_options(request)
    return _values(response.config_options)


async def test_session_new_reports_options_and_picker_works_before_first_prompt() -> None:
    async with _stack() as (conn, client, node):
        new = await conn.new_session(v2.NewSessionRequest(cwd="/tmp"))
        options = _values(new.config_options)
        assert options["mode"] == "never"  # The node's default, before the child exists
        assert "model" in options

        await conn.set_session_config_option(
            v2.SetConfigOptionIdRequest(
                session_id=new.session_id, config_id="mode", value="per_tool"
            )
        )
        assert (await _child_options(conn, new.session_id))["mode"] == "per_tool"
        assert len(node._states) == 1  # Still only the node's own ACP session

        await conn.prompt(
            v2.PromptRequest(session_id=new.session_id, prompt=[v2.TextContent(text="hi")])
        )
        await asyncio.wait_for(client.idle.get(), TIMEOUT)
        [child] = [s for s in node._states.values() if s.pool_session_id == new.session_id]
        assert _values(child.config_options)["mode"] == "per_tool"  # The child got it
        assert (await _child_options(conn, new.session_id))["mode"] == "per_tool"


async def test_options_sent_with_session_new_are_kept() -> None:
    async with _stack() as (conn, client, node):
        initial = [v2.InitialConfigOptionId(config_id="mode", value="always")]
        new = await conn.new_session(v2.NewSessionRequest(cwd="/tmp", config_options=initial))
        assert _values(new.config_options)["mode"] == "always"
        await conn.prompt(
            v2.PromptRequest(session_id=new.session_id, prompt=[v2.TextContent(text="hi")])
        )
        await asyncio.wait_for(client.idle.get(), TIMEOUT)
        [child] = [s for s in node._states.values() if s.pool_session_id == new.session_id]
        assert _values(child.config_options)["mode"] == "always"
