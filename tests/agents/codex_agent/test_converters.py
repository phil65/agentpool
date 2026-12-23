"""What goes to Codex: prompts and MCP servers; and how its items are shown."""

import base64
from typing import Any

from codexed.models import (
    ThreadItemAgentMessage,
    ThreadItemCollabAgentToolCall,
    ThreadItemCommandExecution,
    ThreadItemFunctionCallOutput,
    ThreadItemImageGeneration,
    Turn,
)
from pydantic import HttpUrl
from pydantic_ai import AudioUrl, BinaryContent, DocumentUrl, ImageUrl
import pytest

from agentpool.agents.codex_agent.codex_converters import (
    COLLAB_TITLES,
    _format_tool_result,
    mcp_config_to_codex,
    tool_start,
    turns_to_chat_messages,
    user_content_to_codex,
)
from agentpool_config.mcp_server import SSEMCPServerConfig, StdioMCPServerConfig


PNG = b"\x89PNG\r\n\x1a\n"


def test_tool_filters_and_timeouts_of_mcp_servers() -> None:
    config = StdioMCPServerConfig(
        name="files",
        command="srv",
        args=["--x"],
        disabled_tools=["delete"],
        timeout=90,
        init_timeout=5,
    )
    name, server = mcp_config_to_codex(config)
    assert name == "files"
    assert server.model_dump(exclude_none=True) == {
        "command": "srv",
        "args": ["--x"],
        "enabled": True,
        "disabled_tools": ["delete"],
        "startup_timeout_sec": 5,
        "tool_timeout_sec": 90,
    }


def test_sse_headers_and_codexs_own_timeouts() -> None:
    url = HttpUrl("http://localhost:1/sse")
    config = SSEMCPServerConfig(name="s", url=url, headers={"A": "b"}, enabled_tools=["read"])
    _, server = mcp_config_to_codex(config)
    assert server.model_dump(exclude_none=True) == {
        "url": "http://localhost:1/sse",
        "http_headers": {"A": "b"},
        "enabled": True,
        "enabled_tools": ["read"],
    }


def test_attachments() -> None:
    content = [
        "look",
        ImageUrl(url="http://x/i.png"),
        BinaryContent(PNG, media_type="image/png"),
        AudioUrl(url="http://x/a.mp3"),
        BinaryContent(b"RIFF", media_type="audio/wav"),
        BinaryContent(b"a,b", media_type="text/csv", identifier="t.csv"),
        BinaryContent(b"%PDF", media_type="application/pdf", identifier="d.pdf"),
        DocumentUrl(url="http://x/d.pdf"),
    ]
    items = [item.model_dump(exclude_none=True) for item in user_content_to_codex(content)]
    assert [(i["type"], i.get("url") or i.get("text")) for i in items] == [
        ("text", "look"),
        ("image", "http://x/i.png"),
        ("image", f"data:image/png;base64,{base64.b64encode(PNG).decode()}"),
        ("audio", "http://x/a.mp3"),
        ("audio", f"data:audio/wav;base64,{base64.b64encode(b'RIFF').decode()}"),
        ("text", '<context ref="t.csv">\na,b\n</context>'),
        ("text", "[Attached, but not readable here: d.pdf (application/pdf)]"),
        ("text", "[Attached, but not readable here: http://x/d.pdf]"),
    ]


async def test_generated_images_are_results() -> None:
    data = base64.b64encode(PNG).decode()
    item = ThreadItemImageGeneration(id="i", status="completed", result=data, saved_path="/i.png")
    assert await _format_tool_result(item) == [
        "Image saved to /i.png",
        BinaryContent(PNG, media_type="image/png"),
    ]


@pytest.mark.parametrize("tool", list(COLLAB_TITLES))
def test_every_subagent_tool_has_a_title(tool: str) -> None:
    item = ThreadItemCollabAgentToolCall.model_validate({
        "id": "c",
        "tool": tool,
        "status": "inProgress",
        "senderThreadId": "t",
    })
    start = tool_start(item)
    assert start is not None
    assert start.title


def test_the_titles_cover_codexs_tools() -> None:
    from typing import get_args

    from codexed.models.v2_types import CollabAgentTool

    assert set(COLLAB_TITLES) == set(get_args(CollabAgentTool.__value__))


@pytest.mark.parametrize(("output", "shown"), [("a.txt\n", "```\na.txt\n\n```"), (None, "")])
async def test_a_commands_output_is_its_result(output: str | None, shown: str) -> None:
    item = ThreadItemCommandExecution(
        id="c", command="ls", command_actions=[], cwd="/", status="completed"
    )
    item.aggregated_output = output
    assert await _format_tool_result(item) == shown


@pytest.mark.parametrize("kind", ["delegation", "automation"])
@pytest.mark.parametrize(
    "output", ["Check the build", [{"type": "input_text", "text": "Check the build"}]]
)
def test_a_turn_started_without_a_user_message_is_loaded(kind: Any, output: Any) -> None:
    prompt = ThreadItemFunctionCallOutput(id="1", name="job", output=output, kind=kind)
    answer = ThreadItemAgentMessage(id="2", text="It passes")
    turn = Turn(id="t", status="completed", items=[prompt, answer])
    asked, answered = turns_to_chat_messages([turn], "thread")
    assert (asked.role, asked.content) == ("user", ["Check the build"])
    assert (answered.role, answered.content) == ("assistant", "It passes")


def test_a_tool_result_is_no_prompt() -> None:
    result = ThreadItemFunctionCallOutput(id="1", name="job", output="ok", kind="toolResult")
    turn = Turn(id="t", status="completed", items=[result])
    assert turns_to_chat_messages([turn], "thread") == []
