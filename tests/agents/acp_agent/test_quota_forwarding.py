"""ACPAgent forwards the quota of a nested ACP v2 agent (``quota/status``, updates, -32003)."""

import asyncio
from datetime import UTC, datetime
from typing import Any

from aclientp.schema.v2 import (
    QUOTA_EXCEEDED,
    AgentCapabilities,
    Error,
    IdleStateSessionUpdate,
    Implementation,
    InitializeRequest,
    InitializeResponse,
    NewSessionRequest,
    NewSessionResponse,
    PromptRequest,
    PromptResponse,
    QuotaCapabilities,
    QuotaExceededErrorData,
    QuotaMeter,
    QuotaPool,
    QuotaStatusRequest,
    QuotaStatusResponse,
    QuotaStatusUpdateNotification,
    RunningStateSessionUpdate,
    UpdateSessionNotification,
)
from aclientp.v2.agent import Agent as V2Agent, AgentSideConnection as V2AgentSideConnection

from agentpool.agents.acp_agent import ACPAgent
from agentpool.agents.events import RunErrorEvent
from agentpool.agents.quota import QuotaExceeded, QuotaMeter as NativeMeter, QuotaStatus

from .test_v2_and_v1_compat import _pipe_pair


RESET = datetime(2026, 10, 6, 18, tzinfo=UTC)


def _pools(percent: float, state: str = "available") -> list[QuotaPool]:
    meter = QuotaMeter(
        meter_id="five_hour",
        label="5-hour limit",
        used_percent=percent,
        window="PT5H",
        resets_at="2026-10-06T18:00:00Z",
        status="exceeded" if percent >= 100 else "ok",
    )
    return [
        QuotaPool(pool_id="plan", label="Plan usage", state=state, meters=[meter]),
        QuotaPool(pool_id="x", state="_vendor_state", meters=[]),  # Unknown: unavailable
    ]


class _QuotaV2Agent(V2Agent):
    """An ACP v2 agent that advertises ``quota``."""

    def __init__(self, conn: V2AgentSideConnection) -> None:
        self.conn = conn
        self._tasks: set[asyncio.Task[Any]] = set()

    async def initialize(self, params: InitializeRequest) -> InitializeResponse:
        return InitializeResponse(
            protocol_version=2,
            info=Implementation(name="quota-agent", version="1"),
            capabilities=AgentCapabilities(quota=QuotaCapabilities()),
        )

    async def quota_status(self, params: QuotaStatusRequest) -> QuotaStatusResponse:
        return QuotaStatusResponse(pools=_pools(42))

    async def new_session(self, params: NewSessionRequest) -> NewSessionResponse:
        return NewSessionResponse(session_id="s1")

    async def prompt(self, params: PromptRequest) -> PromptResponse:
        task = asyncio.create_task(self._limited_turn(params.session_id))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return PromptResponse(message_id="u1")

    async def _limited_turn(self, session_id: str) -> None:
        """The RFD's order: the exhausted snapshot first, then the failure."""
        await self.conn.session_update(
            UpdateSessionNotification(session_id=session_id, update=RunningStateSessionUpdate())
        )
        await self.conn.quota_status_update(
            QuotaStatusUpdateNotification(pools=_pools(100, state="exhausted"))
        )
        data = QuotaExceededErrorData(
            pool_id="plan", meter_id="five_hour", resets_at="2026-10-06T18:00:00Z"
        )
        error = Error(code=QUOTA_EXCEEDED, message="5-hour limit reached", data=data)
        await self.conn.session_update(
            UpdateSessionNotification(
                session_id=session_id,
                update=IdleStateSessionUpdate(stop_reason="error", error=error),
            )
        )


async def test_acp_agent_forwards_the_nested_agents_quota() -> None:
    (c_reader, c_writer), (s_reader, s_writer) = _pipe_pair()
    server_conn = V2AgentSideConnection(_QuotaV2Agent, s_writer, s_reader)
    agent = ACPAgent(command="true", name="nested", cwd="/tmp")
    seen: list[QuotaStatus] = []
    agent.quota_changed.connect(seen.append)
    try:
        await agent._initialize(c_reader, c_writer)
        assert agent.capabilities.quota

        status = await agent.get_quota_status()
        assert status is not None
        plan, other = status.pools
        assert plan.meters == [
            NativeMeter(
                id="five_hour",
                label="5-hour limit",
                used_percent=42,
                window="PT5H",
                resets_at=RESET,
                status="ok",
            )
        ]
        assert other.state == "unavailable"
        assert seen == [status]

        await agent._create_session()
        events = [e async for e in agent.run_stream("hi")]
        [failure] = [e for e in events if isinstance(e, RunErrorEvent)]
        assert failure.code == str(QUOTA_EXCEEDED)
        assert failure.quota_exceeded == QuotaExceeded(
            message="5-hour limit reached", pool_id="plan", meter_id="five_hour", resets_at=RESET
        )
        # The update came before the failure, as a full snapshot replacing the first
        assert len(seen) == 2
        exhausted = seen[-1].pool("plan")
        assert exhausted is not None
        assert exhausted.state == "exhausted"
    finally:
        await agent._cleanup()
        await server_conn.close()


async def test_agents_without_quota_report_none() -> None:
    class _Plain(_QuotaV2Agent):
        async def initialize(self, params: InitializeRequest) -> InitializeResponse:
            return InitializeResponse(
                protocol_version=2, info=Implementation(name="plain", version="1")
            )

    (c_reader, c_writer), (s_reader, s_writer) = _pipe_pair()
    server_conn = V2AgentSideConnection(_Plain, s_writer, s_reader)
    agent = ACPAgent(command="true", name="nested", cwd="/tmp")
    try:
        await agent._initialize(c_reader, c_writer)
        assert not agent.capabilities.quota
        assert await agent.get_quota_status() is None
    finally:
        await agent._cleanup()
        await server_conn.close()
