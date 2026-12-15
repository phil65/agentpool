"""ACP quota over a real v2 connection.

The ``quota`` capability, ``quota/status``, ``quota/status_update`` and the ``-32003``
(Quota exceeded) error of a turn.
"""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar

from aclientp import RequestError
from aclientp.schema import v2
from aclientp.v2.agent import AgentSideConnection
from aclientp.v2.client import ClientSideConnection
import anyio
from pydantic_ai.models.function import AgentInfo, FunctionModel
import pytest

from agentpool import Agent, AgentPool, AgentsManifest
from agentpool.agents.events import RunErrorEvent, RunStartedEvent, StreamCompleteEvent
from agentpool.agents.quota import QuotaExceeded, QuotaMeter, QuotaPool, QuotaStatus
from agentpool.messaging import ChatMessage
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent
from agentpool_server.acp_server.converters import to_quota_pools

from .test_v2_agent import RecordingClient, _Reader, _Writer


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator

    from pydantic_ai import ModelMessage

    from agentpool.agents.capabilities import AgentCapabilities


TIMEOUT = 5
RESET = datetime(2026, 10, 6, 18, tzinfo=UTC)
SNAPSHOT = QuotaStatus(
    pools=[
        QuotaPool(
            id="plan",
            label="Plan usage",
            state="available",
            meters=[
                QuotaMeter(
                    id="five_hour",
                    label="5-hour limit",
                    used_percent=42,
                    window="PT5H",
                    resets_at=RESET,
                    status="ok",
                )
            ],
        ),
        QuotaPool(id="extra_usage", label="Extra usage", state="unavailable"),
    ],
    plan="max",  # Not part of ACP's snapshot
)


class QuotaAgent(Agent[None, str]):
    """A native agent with an account quota (as Claude Code or Codex have)."""

    CAPABILITIES: ClassVar[AgentCapabilities] = replace(Agent.CAPABILITIES, quota=True)
    snapshot: QuotaStatus = SNAPSHOT

    async def get_quota_status(self) -> QuotaStatus:
        await self._set_quota(self.snapshot)
        return self.snapshot


class QuotaClient(RecordingClient):
    """Also records the quota updates."""

    def __init__(self) -> None:
        super().__init__()
        self.quota_updates: list[v2.QuotaStatusUpdateNotification] = []
        self.quota_update = asyncio.Event()

    async def quota_status_update(self, params: v2.QuotaStatusUpdateNotification) -> None:
        self.quota_updates.append(params)
        self.quota_update.set()


async def _reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield "Hello"


@asynccontextmanager
async def _serve(
    agent_type: type[Agent[None, str]] = QuotaAgent,
) -> AsyncGenerator[tuple[ClientSideConnection, QuotaClient, Agent[None, str]]]:
    async with AgentPool(AgentsManifest()) as pool:
        agent = agent_type(name="a", model=FunctionModel(stream_function=_reply), agent_pool=pool)
        pool.register("a", agent)
        to_agent_send, to_agent_recv = anyio.create_memory_object_stream[bytes](100)
        to_client_send, to_client_recv = anyio.create_memory_object_stream[bytes](100)
        agent_conn = AgentSideConnection(
            lambda conn: AgentPoolACPAgent(conn, default_agent=agent),
            _Writer(to_client_send),
            _Reader(to_agent_recv),
        )
        client = QuotaClient()
        client_conn = ClientSideConnection(client, _Writer(to_agent_send), _Reader(to_client_recv))
        yield client_conn, client, agent
        await client_conn.close()
        await agent_conn.close()


async def _initialize(conn: ClientSideConnection) -> v2.InitializeResponse:
    request = v2.InitializeRequest(
        protocol_version=2, info=v2.Implementation(name="t", version="1")
    )
    return await conn.initialize(request)


async def _settle() -> None:
    """Let notifications in flight arrive."""
    for _ in range(20):
        await asyncio.sleep(0)


async def test_quota_status_answers_with_the_agents_snapshot() -> None:
    async with _serve() as (conn, client, _):
        response = await _initialize(conn)
        assert isinstance(response.capabilities, v2.AgentCapabilities)
        assert v2.supports(response.capabilities, "quota")

        result = await conn.quota_status(v2.QuotaStatusRequest())
        assert v2.to_wire(result) == {
            "pools": [
                {
                    "poolId": "plan",
                    "label": "Plan usage",
                    "state": "available",
                    "meters": [
                        {
                            "meterId": "five_hour",
                            "label": "5-hour limit",
                            "usedPercent": 42,
                            "window": "PT5H",
                            "resetsAt": "2026-10-06T18:00:00Z",
                            "status": "ok",
                        }
                    ],
                },
                {
                    "poolId": "extra_usage",
                    "label": "Extra usage",
                    "state": "unavailable",
                    "meters": [],
                },
            ]
        }
        await _settle()
        # The poll's snapshot was announced by the agent, but the client has it: no update
        assert client.quota_updates == []


def test_pools_carry_the_usage_page() -> None:
    """ACP has a usage page per pool: the snapshot's, unless a pool has its own."""
    plan, extra = SNAPSHOT.pools
    status = replace(
        SNAPSHOT,
        usage_url="https://example.com/usage",
        pools=[plan, replace(extra, url="https://example.com/extra")],
    )
    assert [v2.to_wire(p).get("url") for p in to_quota_pools(status)] == [
        "https://example.com/usage",
        "https://example.com/extra",
    ]
    assert all("url" not in v2.to_wire(p) for p in to_quota_pools(SNAPSHOT))


async def test_changes_are_sent_once_as_full_snapshots() -> None:
    async with _serve() as (conn, client, agent):
        await _initialize(conn)
        await conn.quota_status(v2.QuotaStatusRequest())

        exhausted_meter = replace(SNAPSHOT.pools[0].meters[0], used_percent=100, status="exceeded")
        plan = replace(SNAPSHOT.pools[0], state="exhausted", meters=[exhausted_meter])
        changed = replace(SNAPSHOT, pools=[plan, SNAPSHOT.pools[1]])
        await agent._set_quota(changed)
        await asyncio.wait_for(client.quota_update.wait(), TIMEOUT)
        [update] = client.quota_updates
        assert [p.pool_id for p in update.pools] == ["plan", "extra_usage"]  # Full snapshot
        assert update.pools[0].state == "exhausted"

        await agent._set_quota(changed)  # Unchanged: the agent does not announce it
        await agent._set_quota(replace(changed, plan="pro"))  # Same ACP snapshot: not sent
        await _settle()
        assert len(client.quota_updates) == 1


async def test_agents_without_quota_do_not_advertise_it() -> None:
    async with _serve(Agent) as (conn, _, _):
        response = await _initialize(conn)
        assert isinstance(response.capabilities, v2.AgentCapabilities)
        assert not v2.supports(response.capabilities, "quota")
        with pytest.raises(RequestError) as info:
            await conn.quota_status(v2.QuotaStatusRequest())
        assert info.value.code == -32601  # Method not found


async def test_a_turn_stopped_by_a_limit_ends_with_quota_exceeded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    async with _serve() as (conn, client, agent):
        await _initialize(conn)
        session_id = (await conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))).session_id
        exceeded = QuotaExceeded(
            message="5-hour limit reached", pool_id="plan", meter_id="five_hour", resets_at=RESET
        )

        async def run_stream(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            yield RunStartedEvent(session_id=session_id, run_id="r")
            yield RunErrorEvent(message=exceeded.message, quota_exceeded=exceeded)
            message = ChatMessage(content="", role="assistant", finish_reason="error")
            yield StreamCompleteEvent(message=message)

        monkeypatch.setattr(agent, "run_stream", run_stream)
        prompt = v2.PromptRequest(session_id=session_id, prompt=[v2.TextContent(text="hi")])
        await conn.prompt(prompt)
        idle = await client.wait_idle()
        assert idle.stop_reason == "error"
        assert isinstance(idle.error, v2.Error)
        assert v2.to_wire(idle.error) == {
            "code": -32003,
            "message": "5-hour limit reached",
            "data": {"poolId": "plan", "meterId": "five_hour", "resetsAt": "2026-10-06T18:00:00Z"},
        }

        # The next turn starts without it
        monkeypatch.undo()
        await conn.prompt(prompt)
        assert (await client.wait_idle()).stop_reason == "end_turn"
