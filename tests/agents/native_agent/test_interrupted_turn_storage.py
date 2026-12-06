"""A native turn cancelled mid-tool is stored with its prompt, and the conversation goes on."""

import asyncio
from contextlib import suppress
from typing import TYPE_CHECKING

from pydantic_ai import ModelMessage, ModelRequest, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from agentpool import Agent, AgentPool
from agentpool.models.manifest import AgentsManifest


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence


def _text(part: UserPromptPart) -> str:
    if isinstance(part.content, str):
        return part.content
    return " ".join(item for item in part.content if isinstance(item, str))


def _prompts(messages: Sequence[ModelMessage]) -> list[str]:
    return [
        _text(part)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]


async def test_an_interrupted_turn_keeps_its_prompt_and_the_next_turn_runs() -> None:
    tool_started = asyncio.Event()
    seen: list[list[ModelMessage]] = []

    async def slow() -> str:
        """Take a long time."""
        tool_started.set()
        await asyncio.Event().wait()
        return "unreachable"

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        seen.append(list(messages))
        if len(seen) == 1:
            yield {0: DeltaToolCall("slow", "{}", tool_call_id="call_slow")}
            return
        yield "ok"

    manifest = AgentsManifest.model_validate({"storage": {"providers": [{"type": "memory"}]}})
    async with AgentPool(manifest) as pool:
        agent = Agent(name="worker", model=FunctionModel(stream_function=stream), tools=[slow])
        await pool.add_agent(agent)
        task = asyncio.create_task(agent.run("Do the slow thing"))
        await asyncio.wait_for(tool_started.wait(), 10)
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        assert agent.session_id is not None
        stored = await pool.storage.get_session_messages(agent.session_id)
        result = await agent.run("Are you there?")

    # A stored turn is its final message, holding the exchange: a restored conversation
    # gets the prompt back from it
    (interrupted,) = stored
    assert "[Request interrupted by user]" in str(interrupted.content)
    assert _prompts(interrupted.to_pydantic_ai()) == ["Do the slow thing"]
    assert result.content == "ok"
    # The next request carries the interrupted exchange: its prompt and the tool call,
    # closed out with a synthesized result
    second = seen[-1]
    assert _prompts(second) == ["Do the slow thing", "Are you there?"]
    returns = [
        part
        for message in second
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert [part.tool_call_id for part in returns] == ["call_slow"]
