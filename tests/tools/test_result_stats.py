"""Search and listing tools report what they found as a ``StatsContentItem``."""

from typing import TYPE_CHECKING, Any

from fsspec.implementations.memory import MemoryFileSystem
import pytest
from upathtools import to_async_fs

from agentpool import Agent, AgentContext
from agentpool.agents.events import StatsContentItem, ToolCallProgressEvent
from agentpool.tool_impls.grep import create_grep_tool
from agentpool.tool_impls.list_directory import create_list_directory_tool


if TYPE_CHECKING:
    from agentpool.agents.base_agent import BaseAgent
    from agentpool.agents.events import RichAgentStreamEvent


@pytest.fixture
def fs() -> Any:
    memfs = MemoryFileSystem(skip_instance_cache=True)
    memfs.store = {}
    memfs.pseudo_dirs = [""]
    memfs.mkdir("/mem")
    memfs.pipe("/mem/a.py", b"needle = 1\nother\nneedle = 2\n")
    memfs.pipe("/mem/b.py", b"needle = 3\n")
    memfs.pipe("/mem/c.txt", b"nothing here\n")
    return to_async_fs(memfs)


@pytest.fixture
def emitted() -> list[RichAgentStreamEvent[Any]]:
    return []


@pytest.fixture
def ctx(emitted: list[RichAgentStreamEvent[Any]]) -> AgentContext:
    agent = Agent[None](name="stats_agent", model="test")

    async def capture(background: BaseAgent.BackgroundEvent) -> None:
        emitted.append(background.event)

    agent.background_event.connect(capture)
    return AgentContext(node=agent, tool_call_id="c1", tool_name="t", tool_input={})


def _stats(emitted: list[RichAgentStreamEvent[Any]]) -> list[StatsContentItem]:
    return [
        item
        for event in emitted
        if isinstance(event, ToolCallProgressEvent)
        for item in event.items
        if isinstance(item, StatsContentItem)
    ]


async def test_grep_reports_its_match_count(fs: Any, ctx: AgentContext, emitted: list[Any]):
    tool = create_grep_tool(fs=fs)
    await tool.execute_and_unwrap(ctx=ctx, pattern="needle", path="/mem")
    assert _stats(emitted) == [StatsContentItem(matches=3, truncated=False)]


async def test_grep_without_matches_reports_zero(fs: Any, ctx: AgentContext, emitted: list[Any]):
    tool = create_grep_tool(fs=fs)
    await tool.execute_and_unwrap(ctx=ctx, pattern="absent", path="/mem")
    assert _stats(emitted) == [StatsContentItem(matches=0, truncated=False)]


async def test_grep_says_when_it_stopped_at_the_limit(
    fs: Any, ctx: AgentContext, emitted: list[Any]
):
    tool = create_grep_tool(fs=fs)
    await tool.execute_and_unwrap(ctx=ctx, pattern="needle", path="/mem", max_matches=2)
    assert _stats(emitted) == [StatsContentItem(matches=2, truncated=True)]


async def test_list_directory_reports_its_entries(fs: Any, ctx: AgentContext, emitted: list[Any]):
    tool = create_list_directory_tool(fs=fs)
    await tool.execute_and_unwrap(ctx=ctx, path="/mem", pattern="*.py")
    assert _stats(emitted) == [StatsContentItem(files=2, truncated=False)]


async def test_list_directory_says_when_it_stopped_at_the_limit(
    fs: Any, ctx: AgentContext, emitted: list[Any]
):
    tool = create_list_directory_tool(fs=fs, max_items=3)
    await tool.execute_and_unwrap(ctx=ctx, path="/mem")
    assert _stats(emitted) == [StatsContentItem(files=3, truncated=True)]
