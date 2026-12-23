"""Custom events (``pool.event``): published by agents and by event sources, served over MCP."""

import asyncio
from typing import TYPE_CHECKING, Any, cast

from fastmcp import Client
from fastmcp_events import EventsClientExtension, list_events, subscribe_events
from pydantic import ValidationError
from pydantic_ai import ModelRetry
from pydantic_ai.models.test import TestModel
import pytest

from agentpool import Agent, AgentPool
from agentpool.talk.event_sources import FunctionEventData
from agentpool_config.pool_server import MCPPoolServerConfig
from agentpool_server.mcp_server.server import MCPServer, published_payload
from agentpool_toolsets.builtin.events import MAX_DATA_BYTES, EventsTools, publish_event


if TYPE_CHECKING:
    from pathlib import Path

    from agentpool.sessions.activity import ActivityFeed


def _events(feed: ActivityFeed) -> list[tuple[str | None, str | None, dict[str, Any]]]:
    return [(e.agent, e.session_id, e.data) for e in feed.since(0).entries if e.kind == "event"]


async def test_an_agent_publishes_an_event_with_its_session() -> None:
    model = TestModel(call_tools=["publish_event"], custom_output_text="done")
    agent = Agent("a", model=model, toolsets=[EventsTools()])
    async with AgentPool() as pool:
        await pool.add_agent(agent)
        answer = await agent.run("publish")
        ((name, session_id, data),) = _events(pool.activity)
    assert (name, session_id) == ("a", answer.session_id)
    assert set(data) == {"topic", "data"}
    assert isinstance(data["topic"], str)


class _Ctx:
    def __init__(self, pool: AgentPool[Any] | None) -> None:
        self.pool = pool
        self.agent = type("A", (), {"name": "a"})()
        self.turn_session_id = "s1"


async def test_publish_event_rejects_what_does_not_fit() -> None:
    with pytest.raises(ModelRetry, match="pool"):
        await publish_event(cast(Any, _Ctx(None)), "x")
    async with AgentPool() as pool:
        ctx: Any = _Ctx(pool)
        with pytest.raises(ModelRetry, match="empty"):
            await publish_event(ctx, "  ")
        with pytest.raises(ModelRetry, match="IDs, not content"):
            await publish_event(ctx, "big", {"text": "x" * MAX_DATA_BYTES})
        assert (
            await publish_event(ctx, "review.done", {"pr": 7}) == "Published event 'review.done'."
        )
        assert _events(pool.activity) == [("a", "s1", {"topic": "review.done", "data": {"pr": 7}})]


async def _collect(client: Client[Any], arguments: dict[str, Any], into: list[Any]) -> None:
    subscription = subscribe_events(
        client, "pool.event", arguments, delivery="poll", min_poll_interval=0.05
    )
    async for occurrence in subscription:
        into.append(occurrence.data)  # noqa: PERF401


async def test_serve_mcp_serves_custom_events_filtered_by_topic() -> None:
    async with AgentPool() as pool:
        server = MCPServer(pool, MCPPoolServerConfig(serve_events=True))
        received: list[dict[str, Any]] = []
        async with Client(server.fastmcp, extensions=[EventsClientExtension()]) as client:
            listed = {e.name: e for e in await list_events(client)}
            watch = asyncio.create_task(_collect(client, {"topic": "review.*"}, received))
            await asyncio.sleep(0.2)  # Subscribed: from now on
            pool.activity.event("deploy.requested", {"env": "prod"}, agent="ops", session_id="s")
            pool.activity.event("review.done", {"pr": 7}, agent="reviewer", session_id="s")
            for _ in range(100):
                if received:
                    break
                await asyncio.sleep(0.05)
            watch.cancel()
    assert set(listed["pool.event"].input_schema["properties"]) == {"topic", "agent", "session_id"}
    assert [(d["topic"], d["data"], d["agent"]) for d in received] == [
        ("review.done", {"pr": 7}, "reviewer")
    ]


async def test_published_sources_fire_while_the_server_runs(tmp_path: Path) -> None:
    config = MCPPoolServerConfig.model_validate({
        "serve_events": True,
        "publish_sources": [
            {"type": "file", "name": "inbox", "paths": [str(tmp_path)], "debounce": 50}
        ],
    })
    async with AgentPool() as pool:
        server = MCPServer(pool, config)
        async with Client(server.fastmcp):  # The server runs: its sources too
            await asyncio.sleep(0.5)  # The watch is set up
            (tmp_path / "new.txt").write_text("hi")
            for _ in range(100):
                if _events(pool.activity):
                    break
                await asyncio.sleep(0.05)
        events = _events(pool.activity)
        await asyncio.sleep(0.3)
        (tmp_path / "after.txt").write_text("stopped")
        await asyncio.sleep(0.5)
        after = _events(pool.activity)
    assert events, "the file change was published"
    agent, session_id, data = events[0]
    assert (agent, session_id, data["topic"]) == (None, None, "inbox")
    assert data["data"]["path"].endswith("new.txt")
    assert after == events, "the source stopped with the server"


def test_published_payload_is_the_events_own_data() -> None:
    class Custom:
        def __str__(self) -> str:
            return "custom"

    event = FunctionEventData(source="f", data={"x": Custom(), "n": 1}, prompt_template="p")
    assert published_payload(event) == {"data": {"x": "custom", "n": 1}}


def test_publish_sources_need_serve_events_and_distinct_names() -> None:
    source = {"type": "time", "name": "nightly", "schedule": "0 3 * * *", "prompt": "x"}
    with pytest.raises(ValidationError, match="needs serve_events"):
        MCPPoolServerConfig.model_validate({"publish_sources": [source]})
    with pytest.raises(ValidationError, match="distinct names"):
        MCPPoolServerConfig.model_validate({"serve_events": True, "publish_sources": [source] * 2})
