"""The chat server: a standing session per chat, turns in order, approvals in the chat."""

import asyncio
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from pydantic_ai.models.test import TestModel
import pytest

from agentpool import Agent, AgentPool, FunctionTool
from agentpool.llm import function_to_model
from agentpool.messaging.chat_routes import ChatAddress, ChatRouteError, chat_delivery
from agentpool_config.chat_channels import ChatServerConfig
from agentpool_server.chat_server import ChatServer
from agentpool_server.chat_server.server import parse_command
from agentpool_server.chat_server.sessions import ChatSessionIds, chat_session_id, safe_segment
from agentpool_toolsets.cron import CronSchedule, CronTools
from tests.servers.chat_server.fakes import FakeChannel, wait_for


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable
    from pathlib import Path


def _model(text: str) -> TestModel:
    return TestModel(call_tools=[], custom_output_text=text)


def _config(tmp_path: Path, **kwargs: Any) -> ChatServerConfig:
    return ChatServerConfig(state_path=str(tmp_path / "chat.json"), **kwargs)


def _registered(name: str) -> bool:
    try:
        chat_delivery(ChatAddress(name, "x"))
    except ChatRouteError:
        return False
    return True


@asynccontextmanager
async def _serve(
    pool: AgentPool,
    tmp_path: Path,
    make_channels: Callable[[ChatServer], list[FakeChannel]],
    **kwargs: Any,
) -> AsyncGenerator[ChatServer]:
    server = ChatServer(pool, _config(tmp_path, **kwargs), channels=[], raise_exceptions=True)
    server.channels = list(make_channels(server))
    async with server.run_context():
        await wait_for(lambda: _registered(server.channels[0].name))
        yield server


@pytest.fixture
async def pool() -> AsyncIterator[AgentPool]:
    async with AgentPool() as pool:
        await pool.add_agent(
            Agent("bot", model=TestModel(call_tools=[], custom_output_text="pong"))
        )
        yield pool


def test_commands_are_parsed():
    assert parse_command("/new") == "new"
    assert parse_command("/new@my_bot") == "new"
    assert parse_command("!HELP") == "help"
    assert parse_command("/new\n\nBest regards\nJohn") == "new"
    assert parse_command("/new please") is None
    assert parse_command("hello") is None
    assert parse_command("/") is None


def test_session_ids_are_safe_and_distinct():
    assert chat_session_id(ChatAddress("tg", "-1001234")) == "chat/tg/-1001234"
    assert chat_session_id(ChatAddress("tg", "42"), 2) == "chat/tg/42/2"
    email = safe_segment("alice@example.com")
    assert email.startswith("alice_example.com-")
    assert email != safe_segment("alice_example.com")
    assert all(c.isalnum() or c in "._-" for c in email)
    assert safe_segment("../etc") != "../etc"


async def test_each_chat_continues_its_own_session(pool: AgentPool, tmp_path: Path):
    async with _serve(pool, tmp_path, lambda s: [FakeChannel(s)]) as server:
        [channel] = server.channels
        assert isinstance(channel, FakeChannel)
        await channel.say("1", "hi")
        await wait_for(lambda: channel.texts("1") == ["pong"])
        await channel.say("1", "again")
        await channel.say("2", "hello")
        await wait_for(lambda: len(channel.texts("1")) == 2 and channel.texts("2") == ["pong"])
        first = pool.sessions.get("chat/fake/1")
        second = pool.sessions.get("chat/fake/2")
        assert first is not None
        assert second is not None
        assert len(first.history.chat_messages) == 4
        assert len(second.history.chat_messages) == 2
        assert set(channel.working_chats) == {"1", "2"}
        assert len(pool.get_agent("bot").conversation.chat_messages) == 0


async def test_a_chats_messages_run_in_order_and_chats_concurrently(tmp_path: Path):
    running: list[str] = []
    overlaps: list[tuple[str, str]] = []
    order: list[str] = []

    async def answer(prompt: str) -> str:
        overlaps.extend((other, prompt) for other in running)
        running.append(prompt)
        order.append(prompt)
        await asyncio.sleep(0.1)
        running.remove(prompt)
        return f"re {prompt}"

    async with AgentPool() as pool:
        await pool.add_agent(Agent("bot", model=function_to_model(answer)))
        async with _serve(pool, tmp_path, lambda s: [FakeChannel(s)]) as server:
            [channel] = server.channels
            assert isinstance(channel, FakeChannel)
            await channel.say("1", "a1")
            await channel.say("1", "a2")
            await channel.say("2", "b1")
            await wait_for(lambda: len(channel.sent) == 3)
    assert channel.texts("1") == ["re a1", "re a2"]
    assert order.index("a1") < order.index("a2")
    assert not any({x, y} == {"a1", "a2"} for x, y in overlaps)  # One chat: one at a time
    assert any("b1" in pair for pair in overlaps)  # Two chats: at the same time


async def test_new_starts_a_fresh_session_that_survives_a_restart(pool: AgentPool, tmp_path: Path):
    async with _serve(pool, tmp_path, lambda s: [FakeChannel(s)]) as server:
        [channel] = server.channels
        assert isinstance(channel, FakeChannel)
        await channel.say("1", "hi")
        await channel.say("1", "/new")
        await channel.say("1", "after")
        await wait_for(lambda: len(channel.texts("1")) == 3)
        assert channel.texts("1")[1] == "Started a new conversation."
        old, new = pool.sessions.get("chat/fake/1"), pool.sessions.get("chat/fake/1/1")
        assert old is not None
        assert new is not None
        assert len(old.history.chat_messages) == 2
        assert len(new.history.chat_messages) == 2
    restarted = ChatSessionIds(server.session_ids.path)
    assert restarted.current(ChatAddress("fake", "1")) == "chat/fake/1/1"
    assert restarted.current(ChatAddress("fake", "2")) == "chat/fake/2"


async def test_help_is_answered_without_the_agent(pool: AgentPool, tmp_path: Path):
    async with _serve(pool, tmp_path, lambda s: [FakeChannel(s)]) as server:
        [channel] = server.channels
        assert isinstance(channel, FakeChannel)
        await channel.say("1", "/help")
        assert "/new" in channel.texts("1")[0]
        assert pool.sessions.get("chat/fake/1") is None


async def test_channels_answer_with_their_own_agents(tmp_path: Path):
    async with AgentPool() as pool:
        await pool.add_agent(
            Agent("one", model=TestModel(call_tools=[], custom_output_text="from one"))
        )
        await pool.add_agent(
            Agent("two", model=TestModel(call_tools=[], custom_output_text="from two"))
        )

        def channels(server: ChatServer) -> list[FakeChannel]:
            return [FakeChannel(server, name="a"), FakeChannel(server, name="b", agent="two")]

        async with _serve(pool, tmp_path, channels, agent="one") as server:
            a, b = server.channels
            assert isinstance(a, FakeChannel)
            assert isinstance(b, FakeChannel)
            await a.say("1", "hi")
            await b.say("1", "hi")
            await wait_for(lambda: a.texts("1") == ["from one"] and b.texts("1") == ["from two"])


def _deleting_agent(calls: list[str]) -> Agent[None, str]:
    def delete_files(pattern: str) -> str:
        """Delete the files matching a pattern."""
        calls.append(pattern)
        return f"deleted {pattern}"

    tool = FunctionTool.from_callable(delete_files, requires_confirmation=True)
    agent = Agent("bot", model=TestModel(call_tools=["delete_files"], custom_output_text="done"))
    agent.tools.register_tool(tool)
    return agent


async def test_a_tool_approval_is_asked_and_answered_in_the_chat(tmp_path: Path):
    calls: list[str] = []
    async with AgentPool() as pool:
        await pool.add_agent(_deleting_agent(calls))
        async with _serve(pool, tmp_path, lambda s: [FakeChannel(s)]) as server:
            [channel] = server.channels
            assert isinstance(channel, FakeChannel)
            await channel.say("1", "clean up")
            await wait_for(lambda: len(channel.texts("1")) == 1)
            assert "`delete_files`" in channel.texts("1")[0]
            assert calls == []
            await channel.say("1", "yes")  # Answers the question: no new turn
            await wait_for(lambda: len(channel.texts("1")) == 2)
            assert channel.texts("1")[1] == "done"
            assert calls == ["a"]


async def test_an_unanswered_approval_denies_the_call(tmp_path: Path):
    calls: list[str] = []
    async with AgentPool() as pool:
        await pool.add_agent(_deleting_agent(calls))
        make = lambda s: [FakeChannel(s)]  # noqa: E731
        async with _serve(pool, tmp_path, make, approval_timeout=0.1) as server:
            [channel] = server.channels
            assert isinstance(channel, FakeChannel)
            await channel.say("1", "clean up")
            await wait_for(lambda: len(channel.texts("1")) == 3)
            assert channel.texts("1")[1] == "No answer in time: treated as no."
            assert channel.texts("1")[2] == "done"
            assert calls == []


async def test_the_send_message_tool_writes_to_the_turns_chat(tmp_path: Path):
    async with AgentPool() as pool:
        model = TestModel(call_tools=["send_message"], custom_output_text="final")
        await pool.add_agent(Agent("bot", model=model))
        async with _serve(pool, tmp_path, lambda s: [FakeChannel(s)]) as server:
            [channel] = server.channels
            assert isinstance(channel, FakeChannel)
            await channel.say("7", "go")
            await wait_for(lambda: "final" in channel.texts("7"))
            assert len(channel.texts("7")) == 2  # The tool's message, then the answer
            assert {chat for chat, _ in channel.sent} == {"7"}


async def test_a_cron_job_from_a_chat_delivers_there(tmp_path: Path):
    async with AgentPool() as pool:
        cron = CronTools(store_path=str(tmp_path / "jobs.json"))
        agent = Agent(
            "bot", model=TestModel(call_tools=[], custom_output_text="reminder"), toolsets=[cron]
        )
        await pool.add_agent(agent)
        async with _serve(pool, tmp_path, lambda s: [FakeChannel(s)]) as server:
            [channel] = server.channels
            assert isinstance(channel, FakeChannel)
            assert cron.service is not None
            every = CronSchedule(kind="every", every=timedelta(hours=1))
            job = cron.service.add_job("j", every, "remind", deliver_to=ChatAddress("fake", "9"))
            assert await cron.service.run_job(job.id)
            assert channel.texts("9") == ["reminder"]


async def test_a_failing_channel_does_not_stop_the_others(pool: AgentPool, tmp_path: Path):
    class Broken(FakeChannel):
        async def run(self) -> None:
            raise RuntimeError("bad token")

    def channels(server: ChatServer) -> list[FakeChannel]:
        return [FakeChannel(server, name="ok"), Broken(server, name="broken")]

    async with _serve(pool, tmp_path, channels) as server:
        ok = server.channels[0]
        assert isinstance(ok, FakeChannel)
        await asyncio.sleep(0.05)
        await ok.say("1", "hi")
        await wait_for(lambda: ok.texts("1") == ["pong"])


async def test_a_missing_agent_fails_at_start(pool: AgentPool, tmp_path: Path):
    server = ChatServer(pool, _config(tmp_path), channels=[], raise_exceptions=True)
    server.channels = [FakeChannel(server, agent="nobody")]
    with pytest.raises(ValueError, match="no agent 'nobody'"):
        await server.start()
