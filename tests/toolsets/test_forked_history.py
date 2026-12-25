"""Tools that continue on a copy of the conversation (#163)."""

import json
from typing import TYPE_CHECKING, Any

from pydantic_ai.messages import TextPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
import pytest

from agentpool import Agent, AgentPool
from agentpool.agents.context import AgentContext  # noqa: TC001
from agentpool_toolsets.fsspec_toolset import FSSpecTools
from agentpool_toolsets.streaming_tools import StreamChunk, StreamingToolBase


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from pydantic_ai.messages import ModelMessage


class _WriteText(StreamingToolBase):
    async def process_stream(
        self, ctx: AgentContext, stream: AsyncIterator[StreamChunk], **kwargs: Any
    ) -> str:
        return "".join([chunk.text async for chunk in stream])

    def build_prompt(self, description: str, **kwargs: Any) -> str:
        return "FORKED"


async def write_text(ctx: AgentContext, description: str) -> str:
    """Write a text."""
    return await _WriteText().execute(ctx, description)


@pytest.mark.parametrize("own_session", [True, False])
@pytest.mark.parametrize("tool", ["agentic_edit", "write_text"])
async def test_the_fork_is_of_the_session_acting(
    tmp_path: Path, tool: str, own_session: bool
) -> None:
    path = tmp_path / "a.txt"
    path.write_text("old\n")
    forks: list[list[str]] = []

    async def model(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        parts = [part for message in messages for part in message.parts]
        texts = [str(p.content) for p in parts if isinstance(p, UserPromptPart | TextPart)]
        match parts[-1]:
            case UserPromptPart() if "use the tool" in texts[-1]:
                arguments = {"description": "text"}
                if tool == "agentic_edit":
                    arguments = {"path": path.as_posix(), "display_description": "edit"}
                yield {0: DeltaToolCall(tool, json.dumps(arguments), tool_call_id="c1")}
            case ToolReturnPart():
                yield "done"
            case _ if "FORKED" in texts[-1] or "You MUST" in texts[-1]:
                forks.append(texts[:-1])
                yield "new\n"
            case _:
                yield "ok"

    async with AgentPool() as pool:
        agent = Agent(
            name="editor",
            model=FunctionModel(stream_function=model),
            toolsets=[FSSpecTools(edit_tool="agentic")],
            tools=[write_text],
        )
        await pool.add_agent(agent)
        session = await pool.sessions.open("client-session", "editor")
        await agent.run("default talk")
        await agent.run("client talk", session=session)
        acting = session if own_session else None
        result = await agent.run("use the tool", session=acting)
        assert result.content == "done"
        [fork] = forks
        [talk] = [text for text in fork if "talk" in text]
        assert ("client talk" if own_session else "default talk") in talk
        # What the fork said is in no conversation
        histories = [session.history.get_history(), agent.conversation.get_history()]
        assert sorted(map(len, histories)) == [2, 4]
