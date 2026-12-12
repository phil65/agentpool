"""Regressions of phil65/agentpool#82: model display, listed sessions, idle streaming, SSE."""

from unittest.mock import AsyncMock

from aclientp.schema import v2
import httpx2

from agentpool.agents.opencode_v2_agent import OpenCodeV2Agent
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent
from opencode_v2_sdk.client import OpenCodeV2Client
from tests.agents.opencode_v2_agent.test_opencode_v2_agent import _FakeV2Server


def _client(server: _FakeV2Server) -> tuple[httpx2.AsyncClient, OpenCodeV2Client]:
    transport = httpx2.MockTransport(server.handle)
    http = httpx2.AsyncClient(base_url="http://v2.test", transport=transport)
    return http, OpenCodeV2Client("http://v2.test", http_client=http)


async def _acp(agent: OpenCodeV2Agent) -> tuple[AgentPoolACPAgent, AsyncMock]:
    conn = AsyncMock()
    acp = AgentPoolACPAgent(conn=conn, default_agent=agent)
    info = v2.Implementation(name="t", version="1")
    await acp.initialize(v2.InitializeRequest(protocol_version=2, info=info))
    return acp, conn


def _push_external_turn(server: _FakeV2Server) -> None:
    """A turn another OpenCode client drives on ``ses_1``."""
    text = {"sessionID": "ses_1", "assistantMessageID": "msg_x", "ordinal": 0}
    for i, (kind, data) in enumerate([
        ("session.execution.started", {"sessionID": "ses_1"}),
        ("session.text.delta", {**text, "delta": "external"}),
        ("session.execution.succeeded", {"sessionID": "ses_1"}),
    ]):
        # Deltas aren't durable (no sequence number)
        durable = kind != "session.text.delta"
        server.push_event({
            "id": f"evt_{i}",
            "created": 1000 + i,
            "type": kind,
            "data": data,
            **(
                {"durable": {"aggregateID": "ses_1", "seq": 10 + i}}
                if durable
                else {"location": {"directory": "/work"}}
            ),
        })


async def test_model_switch_before_first_prompt_shows_the_chosen_model() -> None:
    """#4: the picker shows the model chosen before a server session exists."""
    server = _FakeV2Server()
    http, client = _client(server)
    agent = OpenCodeV2Agent(
        name="oc", client=client, model="anthropic/claude-sonnet-4-5", enable_logging=False
    )
    async with http, agent:
        await agent.set_model("openai/gpt-5")
        assert agent.model_name == "openai/gpt-5"
        option = next(o for o in agent.config_options if o.id == "model")
        assert option.current(agent) == "openai/gpt-5"
        await agent._ensure_session(client)
        [body] = [b for m, p, b in server.calls if (m, p) == ("POST", "/api/session")]
        assert body["model"] == {"id": "gpt-5", "providerID": "openai"}


async def test_new_session_shows_the_configured_model() -> None:
    """#4: after ``/clear`` the display follows the model the next session is created with."""
    server = _FakeV2Server()
    http, client = _client(server)
    agent = OpenCodeV2Agent(name="oc", client=client, model="openai/gpt-5", enable_logging=False)
    async with http, agent:
        assert await agent.load_session("ses_1") is not None  # Runs anthropic/claude-sonnet-4-5
        assert agent.model_name == "anthropic/claude-sonnet-4-5"
        await agent.start_new_session()
        assert agent.model_name == "openai/gpt-5"
        await agent.set_model("anthropic/claude-sonnet-4-5")
        assert agent.model_name == "anthropic/claude-sonnet-4-5"
