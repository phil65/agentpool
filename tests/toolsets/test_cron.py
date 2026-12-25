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
    CronStore,
    CronTools,
    default_store_path,
    job_session_id,
)
from agentpool_toolsets.cron.toolset import parse_schedule


if TYPE_CHECKING:
    from pathlib import Path


class FakeChat:
    """A chat channel that records what it is sent."""

    def __init__(self) -> None:
        self.texts: list[tuple[str, str]] = []
        self.sent = asyncio.Event()

    async def send_text(self, chat_id: str, text: str) -> None:
        self.texts.append((chat_id, text))
        self.sent.set()

    async def send_file(
        self, chat_id: str, filename: str, data: bytes, caption: str | None = None
    ) -> None:
        self.texts.append((chat_id, f"file:{filename}"))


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
    unsafe = default_store_path("../x y").name
    assert unsafe.startswith("x_y-")
    assert "/" not in unsafe
    assert job_session_id("a/b", "j") != job_session_id("a", "b/j")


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


async def test_processes_sharing_a_store_keep_each_others_jobs(tmp_path: Path):
    """Two processes with an agent of the same name, e.g. of two editor windows (#167)."""
    store = tmp_path / "agent.json"
    every = CronSchedule(kind="every", every=timedelta(hours=1))

    def names() -> list[str]:
        return [j["name"] for j in json.loads(store.read_text())["jobs"]]

    first, second = (CronService(to_upath(store), "agent", on_job=AsyncMock()) for _ in range(2))
    await first.start()
    one = first.add_job("one", every, "x")
    await second.start()
    first.add_job("two", every, "x")
    three = second.add_job("three", every, "x")
    assert names() == ["one", "two", "three"]
    assert await second.run_job(one.id)
    assert names() == ["one", "two", "three"]
    # Removed in one process: the other one neither writes it back nor runs it
    assert second.remove_job(one.id)
    first.add_job("four", every, "x")
    assert names() == ["two", "three", "four"]
    assert first.get_job(one.id) is None
    assert first.enable_job(three.id) is None  # The other process's
    await first.stop()
    await second.stop()
    assert names() == ["two", "three", "four"]


async def test_a_job_removed_by_another_process_does_not_run(tmp_path: Path):
    ran: list[str] = []

    async def on_job(job: CronJob) -> None:
        ran.append(job.name)

    path = to_upath(tmp_path / "agent.json")
    first = CronService(path, "agent", on_job=on_job)
    second = CronService(path, "agent", on_job=on_job)
    await first.start()
    at = CronSchedule(kind="at", at=datetime.now(UTC) + timedelta(milliseconds=300))
    removed = first.add_job("removed", at, "x")
    await second.start()
    assert second.remove_job(removed.id)
    first.add_job("kept", at.model_copy(), "x")
    try:
        await _wait_for(lambda: "kept" in ran)
    finally:
        await first.stop()
        await second.stop()
    assert ran == ["kept"]


@pytest.mark.parametrize("kind", ["at", "every"])
async def test_a_job_runs_in_one_of_the_processes_sharing_it(tmp_path: Path, kind: str):
    ran: list[str] = []

    async def on_job(job: CronJob) -> None:
        ran.append(job.name)
        await asyncio.sleep(0.05)

    path = to_upath(tmp_path / "agent.json")
    services = [CronService(path, "agent", on_job=on_job) for _ in range(3)]
    schedule = CronSchedule(kind="every", every=timedelta(hours=1))
    await services[0].start()
    shared = services[0].add_job("shared", schedule, "x")
    await services[0].stop()
    due = datetime.now(UTC) + timedelta(milliseconds=500)
    if kind == "at":
        shared.schedule = CronSchedule(kind="at", at=due)
    shared.state.next_run_at = due
    path.write_text(CronStore(jobs=[shared]).model_dump_json())
    try:
        for service in services:
            await service.start()
        assert [s.next_wake() for s in services] == [due] * 3  # Starting put nothing off
        await _wait_for(lambda: ran)
        await _wait_for(lambda: due not in [s.next_wake() for s in services])
        await asyncio.sleep(0.1)
    finally:
        for service in services:
            await service.stop()
    assert ran == ["shared"]
    [stored] = CronStore.model_validate_json(path.read_text()).jobs
    assert stored.state.last_status == "ok"


async def test_an_interrupted_one_shot_job_runs_at_the_next_start(tmp_path: Path):
    started = asyncio.Event()

    async def on_job(job: CronJob) -> None:
        started.set()
        await asyncio.sleep(10)

    path = to_upath(tmp_path / "agent.json")
    for _ in range(2):
        service = CronService(path, "agent", on_job=on_job)
        await service.start()
        if not service.list_jobs():
            service.add_job("once", _soon(), "x", delete_after_run=True)
        await asyncio.wait_for(started.wait(), 5)
        started.clear()
        await service.stop()


async def test_jobs_survive_when_the_store_file_is_deleted(tmp_path: Path):
    store = tmp_path / "agent.json"
    every = CronSchedule(kind="every", every=timedelta(hours=1))
    service = CronService(to_upath(store), "agent", on_job=AsyncMock())
    await service.start()
    service.add_job("one", every, "x")
    store.unlink()
    service.add_job("two", every, "x")
    await service.stop()
    assert [j["name"] for j in json.loads(store.read_text())["jobs"]] == ["one", "two"]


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
    store = CronStore(jobs=[job])
    (tmp_path / "s.json").write_text(store.model_dump_json())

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


async def test_a_job_is_saved_before_the_next_one_runs(tmp_path: Path):
    """Stopped during the second due job: the first one's run is on disk (it won't rerun)."""
    store = tmp_path / "s.json"
    second_started = asyncio.Event()

    async def on_job(job: CronJob) -> None:
        if job.name == "second":
            second_started.set()
            await asyncio.sleep(10)

    service = CronService(to_upath(store), "a", on_job=on_job)
    await service.start()
    first = service.add_job("first", _soon(), "x", delete_after_run=True)
    second = service.add_job("second", _soon(), "y")
    second.state.next_run_at = first.state.next_run_at  # Due in the same batch
    await asyncio.wait_for(second_started.wait(), 5)
    await service.stop()
    stored = json.loads(store.read_text())["jobs"]
    assert [j["name"] for j in stored] == ["second"]  # "first" ran and was removed


async def test_a_job_removed_by_an_earlier_job_of_the_batch_does_not_run(tmp_path: Path):
    ran: list[str] = []
    service: CronService | None = None

    async def on_job(job: CronJob) -> None:
        assert service is not None
        ran.append(job.name)
        if job.name == "first":
            service.remove_job(second.id)

    service = CronService(to_upath(tmp_path / "s.json"), "a", on_job=on_job)
    await service.start()
    try:
        first = service.add_job("first", _soon(), "x")
        second = service.add_job("second", _soon(), "y")
        second.state.next_run_at = first.state.next_run_at
        await _wait_for(lambda: ran)
        await asyncio.sleep(0.1)
    finally:
        await service.stop()
    assert ran == ["first"]


async def test_an_unreadable_store_is_kept_not_overwritten(tmp_path: Path):
    store = tmp_path / "s.json"
    store.write_text("{not json")
    service = CronService(to_upath(store), "a", on_job=AsyncMock())
    await service.start()
    await service.stop()
    [aside] = tmp_path.glob("s.json.unreadable-*")
    assert aside.read_text() == "{not json"  # Moved aside at load, not wiped
    other = {
        "id": "o1",
        "name": "theirs",
        "agent": "b",
        "prompt": "p",
        "schedule": {"kind": "every", "every": 3600},
    }
    store.write_text("{broken")  # Unreadable when saving: nothing is written
    service._jobs = []
    service.add_job("mine", CronSchedule(kind="every", every=timedelta(hours=1)), "x")
    assert store.read_text() == "{broken"
    store.write_text(json.dumps({"version": 2, "jobs": [other]}))
    service._save()
    names = [j["name"] for j in json.loads(store.read_text())["jobs"]]
    assert names == ["theirs", "mine"]
    assert not list(tmp_path.glob(".s.json.*.tmp"))  # Written through a temporary file
