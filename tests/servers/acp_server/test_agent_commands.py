"""The ACP session offers the commands of its agent, not only its own."""

import asyncio
from typing import Any
from unittest.mock import AsyncMock

from aclientp.schema import v2
from slashed import Command

from agentpool import Agent, AgentPool
from agentpool_server.acp_server.session import ACPSession, split_commands


def _command(name: str, output: str) -> Command:
    async def run(ctx: Any, args: list[str], kwargs: dict[str, str]) -> None:
        await ctx.print(output)

    return Command.from_raw(run, name=name, description=f"{name} command")


def _session(
    *agent_names: str,
) -> tuple[ACPSession, dict[str, Agent[Any]], list[list[str]], list[str]]:
    """A session on the first of ``agent_names``, plus captured command lists and text output."""
    pool = AgentPool()
    agents: dict[str, Agent[Any]] = {}
    for name in agent_names:
        agents[name] = Agent.from_callback(name=name, callback=lambda m: m, agent_pool=pool)
        pool.register(name, agents[name])

    sent_commands: list[list[str]] = []
    sent_texts: list[str] = []

    async def capture_update(session_id: str, update: v2.SessionUpdate) -> None:
        match update:
            case v2.AvailableCommandsUpdate(available_commands=cmds):
                sent_commands.append([c.name for c in cmds if isinstance(c, v2.Command)])
            case v2.AgentMessageChunk(content=v2.TextContent(text=text)):
                sent_texts.append(text)

    mock_acp_agent = AsyncMock()
    mock_acp_agent.debug_commands = False
    mock_acp_agent.send_update = AsyncMock(side_effect=capture_update)

    session = ACPSession(
        session_id="s",
        agent=agents[agent_names[0]],
        cwd="/tmp",
        acp_agent=mock_acp_agent,
        client_capabilities=v2.ClientCapabilities(),
    )
    return session, agents, sent_commands, sent_texts


async def _updated(session: ACPSession) -> None:
    """Wait until the commands update the agent's changes started has been sent."""
    await asyncio.sleep(0)  # The change's update task starts
    if (update := session._commands_update) is not None:
        await asyncio.wait_for(update, 5)


async def test_agent_commands_are_listed_and_followed() -> None:
    session, agents, sent, _ = _session("main")
    agent = agents["main"]
    assert session.agent is agent
    # A burst of changes (e.g. all CLI commands at connect) sends one update
    agent.command_store.register_command(_command("deploy", "deployed"))
    agent.command_store.register_command(_command("rollback", "rolled back"))
    await _updated(session)
    assert len(sent) == 1
    assert {"deploy", "rollback"} <= set(sent[0])
    # The session's own commands are listed once, also when the agent has them too
    assert len(sent[0]) == len(set(sent[0]))


async def test_agent_command_runs_through_the_agent() -> None:
    session, agents, _, output = _session("main")
    agents["main"].command_store.register_command(_command("deploy", "deployed"))
    commands, rest = split_commands(
        ["/deploy now"], lambda name: session._command_store_for(name) is not None
    )
    assert (commands, rest) == (["/deploy now"], [])
    await session.execute_slash_command("/deploy now")
    await session.flushed(session.acp_agent)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
    assert "deployed" in "".join(output)


async def test_backend_commands_go_to_the_agent_as_prompt() -> None:
    session, agents, _, _ = _session("main")
    agent = agents["main"]
    agent.command_store.register_command(_command("context", "never printed here"))
    agent.is_backend_command = lambda name: name == "context"  # type: ignore[method-assign]

    commands, rest = split_commands(
        ["/context"], lambda name: session._command_store_for(name) is not None
    )

    assert (commands, rest) == ([], ["/context"])
    assert "context" in [c.name for c in session.list_commands()]  # Still listed


async def test_switching_agents_follows_the_new_agent() -> None:
    session, agents, sent, _ = _session("first", "second")
    await session.switch_active_agent("second")
    await _updated(session)
    sent.clear()

    agents["first"].command_store.register_command(_command("old", "x"))
    await _updated(session)
    assert sent == []
    agents["second"].command_store.register_command(_command("new", "x"))
    await _updated(session)
    assert len(sent) == 1
    assert "new" in sent[0]
    assert "old" not in sent[0]


async def test_a_change_while_an_update_is_sent_is_sent_too() -> None:
    session, agents, sent, _ = _session("main")
    store = agents["main"].command_store
    sending = asyncio.Event()
    release = asyncio.Event()
    send = session.acp_agent.send_update.side_effect

    async def slow_send(session_id: str, update: v2.SessionUpdate) -> None:
        sending.set()
        await release.wait()
        await send(session_id, update)

    session.acp_agent.send_update.side_effect = slow_send
    store.register_command(_command("first", "x"))
    await sending.wait()  # The first update is on its way
    store.register_command(_command("second", "x"))
    release.set()
    await _updated(session)
    assert "second" in sent[-1]
