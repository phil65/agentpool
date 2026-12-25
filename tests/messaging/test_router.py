"""The router owns the connections between nodes."""

import asyncio
from datetime import timedelta
import gc
from typing import TYPE_CHECKING, Any

from pydantic_ai.models.test import TestModel
import pytest

from agentpool import Agent, AgentPool
from agentpool_config.events import ConnectionTriggerConfig


if TYPE_CHECKING:
    from collections.abc import Awaitable

    from agentpool.messaging import ChatMessage


DELAY = timedelta(milliseconds=20)


async def _ends(pool: AgentPool, awaitable: Awaitable[object]) -> None:
    """Wait for ``awaitable``; fail if it hangs (without leaving the pool hang, too)."""
    try:
        await asyncio.wait_for(awaitable, 20)
    except TimeoutError:
        for node in pool.nodes.values():
            await node.task_manager.cancel_tasks()
        pytest.fail("waits forever")


def _agent(name: str) -> Agent[None, str]:
    return Agent(name, model=TestModel(custom_output_text=f"from {name}"))


async def test_disconnected_talk_leaves_router_and_registry() -> None:
    async with AgentPool() as pool:
        a, b = _agent("a"), _agent("b")
        await pool.add_agent(a)
        await pool.add_agent(b)
        talk = a.connect_to(b, name="a_to_b")
        assert "a_to_b" in pool.connection_registry
        talk.disconnect()
        assert a.connections.get_connections() == []
        assert "a_to_b" not in pool.connection_registry


async def test_disconnect_removes_every_connection_to_the_node() -> None:
    a, b = _agent("a"), _agent("b")
    a.connect_to(b)
    a.connect_to(b)
    a.connections.disconnect(b)
    assert a.connections.get_connections() == []


async def test_pool_less_connections_route() -> None:
    a, b = _agent("a"), _agent("b")
    talk = a >> b
    async with a, b:
        await a.run("hi")
    assert [m.content for m in talk.stats.messages] == ["from a"]


async def test_joining_a_pool_moves_connections_to_its_router() -> None:
    a, b = _agent("a"), _agent("b")
    talk = a.connect_to(b, name="early")
    async with AgentPool() as pool:
        await pool.add_agent(a)
        await pool.add_agent(b)
        assert pool.router.outgoing(a) == [talk]
        assert pool.connection_registry["early"] is talk
        await a.run("hi")
    assert [m.content for m in talk.stats.messages] == ["from a"]


async def test_routing_follows_message_sent() -> None:
    a, b = _agent("a"), _agent("b")
    talk = a.connect_to(b)
    async with a, b:
        message = await a.run("hi")
        await a.message_sent.emit(message)  # Announcing it again routes it again
        assert len(talk.stats.messages) == 2
        talk.disconnect()
        await a.message_sent.emit(message)  # No connection left: nothing routes it
    assert len(talk.stats.messages) == 2


async def test_targets_run_after_the_source_stored_its_response() -> None:
    a = _agent("a")
    seen: list[int] = []

    def record(text: str) -> str:
        seen.append(len(a.conversation.chat_messages))
        return text

    a.connect_to(record)
    async with a:
        await a.run("hi")
    assert seen == [2]  # The prompt and the response


async def test_paused_routing_holds_messages_back() -> None:
    a, b = _agent("a"), _agent("b")
    talk = a.connect_to(b)
    async with a, b:
        async with a.connections.paused_routing():
            await a.run("held")
        await a.run("routed")
    assert [m.content for m in talk.stats.messages] == ["from a"]
    assert talk.active


async def test_waiting_connection_finishes_before_the_source_returns() -> None:
    a, b = _agent("a"), _agent("b")
    a.connect_to(b, delay=timedelta(milliseconds=50))
    a.connections.set_wait_state(b)
    async with a, b:
        await a.run("hi")
        assert len(b.conversation.chat_messages) == 2  # b ran before a's run returned


@pytest.mark.parametrize("wait", [True, False])
async def test_a_delayed_connection_leads_to_a_node_with_a_connection(wait: bool) -> None:
    """The delivery to the middle node must not wait for itself (#159)."""
    async with AgentPool() as pool:
        nodes = [_agent(name) for name in "cab"]
        for node in nodes:
            await pool.add_agent(node)
        c, a, b = nodes
        c.connect_to(a, delay=DELAY).wait_for_connections = wait
        last = a.connect_to(b)
        last.wait_for_connections = True
        await _ends(pool, c.run("hi"))
        if not wait:
            await _ends(pool, c.connections.wait_for_connections())
        assert len(last.stats.messages) == 1


async def test_deliveries_to_one_node_do_not_wait_for_each_other() -> None:
    """Two at once each wait for what they started, not for the other (#159)."""
    async with AgentPool() as pool:
        nodes = [_agent(name) for name in ("c1", "c2", "a", "b")]
        for node in nodes:
            await pool.add_agent(node)
        c1, c2, a, b = nodes
        c1.connect_to(a, delay=DELAY).wait_for_connections = True
        c2.connect_to(a, delay=DELAY).wait_for_connections = True
        last = a.connect_to(b)
        last.wait_for_connections = True
        await _ends(pool, asyncio.gather(c1.run("one"), c2.run("two")))
        assert len(last.stats.messages) == 2


async def test_a_run_waits_for_delayed_connections_further_down() -> None:
    async with AgentPool() as pool:
        nodes = [_agent(name) for name in "abcd"]
        for node in nodes:
            await pool.add_agent(node)
        a, b, c, d = nodes
        a.connect_to(b).wait_for_connections = True
        b.connect_to(c, delay=DELAY)
        last = c.connect_to(d, delay=DELAY)
        await _ends(pool, a.run("hi"))
        assert len(d.conversation.get_history()) == 2
        assert len(last.stats.messages) == 1


async def test_a_triggered_node_with_a_connection_ends_its_run() -> None:
    """The run of a connection trigger must not wait for itself (#159)."""
    async with AgentPool() as pool:
        nodes = [_agent(name) for name in ("source", "target", "watcher", "sink")]
        for node in nodes:
            await pool.add_agent(node)
        source, target, watcher, sink = nodes
        source.connect_to(target)
        watcher.connect_to(sink).wait_for_connections = True
        trigger = ConnectionTriggerConfig(name="t", source="source", event="message_processed")
        pool.router.triggers.add(watcher, trigger)
        await source.run("hi")
        await _ends(pool, watcher.connections.wait_for_connections())
        assert len(sink.conversation.get_history()) == 2


@pytest.mark.parametrize("waits", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("delays", [(DELAY, DELAY), (None, DELAY), (DELAY, None)])
async def test_a_run_waits_for_one_round_of_a_ring(
    waits: tuple[bool, bool], delays: tuple[timedelta | None, timedelta | None]
) -> None:
    """Two agents that keep each other going never end: the run must."""
    async with AgentPool() as pool:
        a, b = nodes = _agent("a"), _agent("b")
        for node in nodes:
            await pool.add_agent(node)
        there, back = a.connect_to(b, delay=delays[0]), b.connect_to(a, delay=delays[1])
        there.wait_for_connections, back.wait_for_connections = waits
        try:
            await _ends(pool, a.run("hi"))
            if waits[0]:
                assert len(b.conversation.get_history()) >= 2  # b ran before a's run returned
        finally:
            there.active = back.active = False
            for node in nodes:
                await node.task_manager.cancel_tasks()


async def test_a_ring_forgets_its_past_deliveries() -> None:
    async with AgentPool() as pool:
        a, b = nodes = _agent("a"), _agent("b")
        for node in nodes:
            await pool.add_agent(node)
        now = timedelta(0)
        there = a.connect_to(b, connection_type="forward", delay=now)
        back = b.connect_to(a, connection_type="forward", delay=now)
        rounds = 0
        done = asyncio.Event()

        async def count(message: ChatMessage[Any]) -> None:
            nonlocal rounds
            rounds += 1
            if rounds == 200:
                there.active = False
                done.set()

        there.message_forwarded.connect(count)
        await a.run("hi")
        await _ends(pool, done.wait())
        back.active = False
        for node in nodes:
            await node.task_manager.cancel_tasks()
        gc.collect()
        assert sum(isinstance(obj, asyncio.Task) for obj in gc.get_objects()) < 50
