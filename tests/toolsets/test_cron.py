"""The cron toolset: per-agent jobs, standing sessions, chat delivery, every agent type."""

import asyncio
from datetime import UTC, datetime, timedelta
import json
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

from pydantic_ai.models.test import TestModel
import pytest
from upathtools import to_upath

from agentpool import Agent, AgentPool, AgentsManifest
from agentpool.agents.acp_agent import ACPAgent
from agentpool.messaging.chat_routes import (
    ChatAddress,
    ChatScope,
    register_chat_channel,
    unregister_chat_channel,
)
from agentpool.sessions.environment import SessionEnvironment, use_session_environment
from agentpool_toolsets.cron import (
    CronJob,
    CronSchedule,
    CronService,
    CronTools,
    default_store_path,
    job_session_id,
)
from agentpool_toolsets.cron.toolset import parse_schedule


if TYPE_CHECKING:
    from pathlib import Path

    from upath import UPath


class FakeChat:
    """A chat channel that records what it is sent."""

    def __init__(self) -> None:
        self.texts: list[tuple[str, str]] = []
        self.sent = asyncio.Event()

    async def send_text(self, chat_id: str, text: str) -> None:
        self.texts.append((chat_id, text))
        self.sent.set()

    async def send_file(self, chat_id: str, path: UPath, caption: str | None = None) -> None:
        self.texts.append((chat_id, f"file:{path.name}"))


def _soon() -> CronSchedule:
    return CronSchedule(kind="at", at=datetime.now(UTC) + timedelta(milliseconds=30))


async def _wait_for(predicate: Any, timeout: float = 5.0) -> None:
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.01)


async def test_a_job_adding_a_job_is_not_cancelled(tmp_path: Path):
    """A job that adds a job while it runs keeps running; the new job is scheduled."""
    events: list[tuple[str, str]] = []
    service: CronService | None = None

    async def on_job(job: CronJob) -> None:
        assert service is not None
        events.append(("start", job.name))
        if job.name == "a":
            every = CronSchedule(kind="every", every=timedelta(hours=1))
            service.add_job("b", every, "later")
        await asyncio.sleep(0.05)
        events.append(("done", job.name))

    service = CronService(to_upath(tmp_path / "store.json"), "agent", on_job=on_job)
    await service.start()
    try:
        service.add_job("a", _soon(), "now")
        await _wait_for(lambda: ("done", "a") in events)
        await asyncio.sleep(0.1)  # A runaway loop would add more events here
        assert service.running
    finally:
        await service.stop()
    assert events == [("start", "a"), ("done", "a")]
    jobs = service.list_jobs(include_disabled=True)
    assert sorted(j.name for j in jobs) == ["a", "b"]
    job_a = next(j for j in jobs if j.name == "a")
    assert job_a.state.last_status == "ok"
    assert not job_a.enabled
    assert job_a.state.last_run_at is not None
    assert job_a.state.last_run_at.tzinfo is not None


async def test_a_failing_job_records_its_error(tmp_path: Path):
    async def on_job(job: CronJob) -> None:
        raise ValueError("boom")

    service = CronService(to_upath(tmp_path / "store.json"), "agent", on_job=on_job)
    await service.start()
    try:
        job = service.add_job("j", CronSchedule(kind="every", every=timedelta(hours=1)), "x")
        assert await service.run_job(job.id)
    finally:
        await service.stop()
    assert job.state.last_status == "error"
    assert job.state.last_error == "ValueError: boom"


def test_default_store_is_per_agent():
    assert default_store_path("a") != default_store_path("b")
    assert default_store_path("a").name == "a.json"
    assert default_store_path("../x y").name == ".._x_y.json"


async def test_agents_sharing_a_store_run_only_their_own_jobs(tmp_path: Path):
    """Two agents with one store file: each runs its own jobs, neither drops the other's."""
    store = tmp_path / "shared.json"
    runs: dict[str, list[str]] = {"a": [], "b": []}
    services = {}
    for name in ("a", "b"):

        async def on_job(job: CronJob, name: str = name) -> None:
            runs[name].append(job.prompt)

        services[name] = CronService(to_upath(store), name, on_job=on_job)
        await services[name].start()
    try:
        services["a"].add_job("ja", _soon(), "for a")
        services["b"].add_job("jb", _soon(), "for b")
        await _wait_for(lambda: runs["a"] and runs["b"])
    finally:
        for service in services.values():
            await service.stop()
    assert runs == {"a": ["for a"], "b": ["for b"]}
    stored = json.loads(store.read_text())["jobs"]
    assert sorted((j["agent"], j["name"]) for j in stored) == [("a", "ja"), ("b", "jb")]


async def test_version_1_jobs_are_read_and_claimed_once(tmp_path: Path):
    store = tmp_path / "old.json"
    at_ms = int((datetime.now(UTC) + timedelta(hours=1)).timestamp() * 1000)
    old_job = {
        "id": "abc",
        "name": "old",
        "schedule": {"kind": "at", "at_ms": at_ms},
        "payload": {"message": "hi", "deliver": True, "channel": "tg", "to": "42"},
        "state": {"next_run_at_ms": at_ms, "last_status": "skipped"},
        "created_at_ms": 0,
    }
    store.write_text(json.dumps({"version": 1, "jobs": [old_job]}))
    a = CronService(to_upath(store), "a", on_job=AsyncMock())
    b = CronService(to_upath(store), "b", on_job=AsyncMock())
    await a.start()
    await b.start()
    await a.stop()
    await b.stop()
    [job] = a.list_jobs()
    assert job.prompt == "hi"
    assert job.deliver_to == ChatAddress("tg", "42")
    assert job.schedule.at == datetime.fromtimestamp(at_ms / 1000, tz=UTC)
    assert b.list_jobs() == []


async def test_a_missed_one_shot_job_runs_at_start(tmp_path: Path):
    ran = asyncio.Event()
    service = CronService(to_upath(tmp_path / "s.json"), "a", on_job=AsyncMock())
    await service.start()
    job = service.add_job(
        "late", CronSchedule(kind="at", at=datetime.now(UTC) + timedelta(hours=1)), "x"
    )
    await service.stop()
    job.schedule.at = datetime.now(UTC) - timedelta(hours=1)  # Passed while nothing ran
    service._save()

    async def on_job(job: CronJob) -> None:
        ran.set()

    restarted = CronService(to_upath(tmp_path / "s.json"), "a", on_job=on_job)
    await restarted.start()
    try:
        await asyncio.wait_for(ran.wait(), 5)
    finally:
        await restarted.stop()


def test_schedule_times_are_utc():
    berlin = parse_schedule(at="2026-03-01T10:30:00", tz="Europe/Berlin")
    assert berlin.at == datetime(2026, 3, 1, 9, 30, tzinfo=UTC)
    assert parse_schedule(at="2026-03-01T10:30:00").at == datetime(2026, 3, 1, 10, 30, tzinfo=UTC)
    daily = parse_schedule(cron_expr="0 9 * * *", tz="Europe/Berlin")
    after = datetime(2026, 1, 10, 12, tzinfo=UTC)
    assert daily.next_run(after) == datetime(2026, 1, 11, 8, tzinfo=UTC)
    with pytest.raises(ValueError, match="exactly one"):
        parse_schedule(every_seconds=5, at="2026-03-01T10:30:00")
    with pytest.raises(ValueError, match="time zone"):
        parse_schedule(cron_expr="0 9 * * *", tz="Mars/Olympus")


async def test_entering_without_an_agent_fails():
    with pytest.raises(RuntimeError, match="no agent attached"):
        async with CronTools(store_path="/nonexistent/x.json"):
            pass


async def test_jobs_run_in_a_standing_session_of_their_own(tmp_path: Path):
    manifest = AgentsManifest.from_yaml(
        "agents:\n  a:\n    type: native\n    model: test\n    tools:\n"
        f"      - type: cron\n        store_path: {(tmp_path / '{agent}.json').as_posix()}\n"
    )
    async with AgentPool(manifest=manifest) as pool:
        agent = pool.get_agent("a")
        [cron] = [p for p in agent.tools.external_providers if isinstance(p, CronTools)]
        assert cron._agent is agent
        assert cron.service is not None
        assert cron.service.store_path.name == "a.json"
        every = CronSchedule(kind="every", every=timedelta(hours=1))
        job = cron.service.add_job("j", every, "ping")
        assert await cron.service.run_job(job.id)
        assert await cron.service.run_job(job.id)
        session_id = job_session_id("a", job.id)
        assert job.state.session_id == session_id
        session = pool.sessions.get(session_id)
        assert session is not None
        assert len(session.history.chat_messages) == 4  # Both runs, one history
        assert len(agent.conversation.chat_messages) == 0  # Not the agent's own session
        assert job.state.last_status == "ok"
    assert not cron.service.running  # Stopped with the agent


async def test_a_job_created_in_a_chat_delivers_to_that_chat(tmp_path: Path):
    chat = FakeChat()
    address = ChatAddress("tg", "42")
    agent = Agent("a", model=TestModel(call_tools=[], custom_output_text="reminder!"))
    cron = CronTools(store_path=str(tmp_path / "jobs.json"))
    register_chat_channel("tg", chat)
    try:
        async with AgentPool() as pool:
            await pool.add_agent(agent)
            agent.tools.add_provider(cron)
            await agent._enter_toolsets([cron])
            scope = ChatScope(address, chat, max_file_bytes=1000)
            with use_session_environment(SessionEnvironment(env=agent.env, providers=(scope,))):
                result = await cron.cron_add("remind me", every_seconds=3600)
            assert "results go to tg:42" in result
            assert cron.service is not None
            [job] = cron.service.list_jobs()
            assert job.deliver_to == address
            assert await cron.service.run_job(job.id)
            assert chat.texts == [("42", "reminder!")]
            assert job.state.last_delivery_error is None
    finally:
        unregister_chat_channel("tg", chat)


async def test_a_result_for_a_chat_that_is_not_running_stays_in_the_session(tmp_path: Path):
    agent = Agent("a", model=TestModel(call_tools=[], custom_output_text="done"))
    cron = CronTools(store_path=str(tmp_path / "jobs.json"))
    async with AgentPool() as pool:
        await pool.add_agent(agent)
        await agent._enter_toolsets([cron])
        assert cron.service is not None
        every = CronSchedule(kind="every", every=timedelta(hours=1))
        job = cron.service.add_job("j", every, "x", deliver_to=ChatAddress("gone", "1"))
        assert await cron.service.run_job(job.id)
        assert job.state.last_status == "ok"
        assert job.state.last_delivery_error == "No chat channel 'gone' runs in this process"
        session = pool.sessions.get(job_session_id("a", job.id))
        assert session is not None
        assert session.history.chat_messages[-1].content == "done"


async def test_a_non_native_agent_attaches_and_starts_its_toolsets(tmp_path: Path):
    """Agents with a tool bridge enter their toolsets too, so cron runs on them."""
    cron = CronTools(store_path=str(tmp_path / "jobs.json"))
    agent = ACPAgent(command="true", name="external", tool_providers=[cron])
    agent._tool_bridge.start = AsyncMock()  # type: ignore[method-assign]
    await agent._setup_toolsets()
    await agent._setup_toolsets()  # A reconnect: entered once
    try:
        assert cron._agent is agent
        assert cron.service is not None
        assert cron.service.running
        assert cron.service.store_path.name == "jobs.json"
    finally:
        await agent._exit_toolsets()
    assert not cron.service.running
