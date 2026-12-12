"""What MCP tool results turn into: for the model, through the tool bridge and in code mode.

The rule (``mcp_result_to_tool_return``): the tool's value is its structured content if
there is any, else its text. Text that only repeats the structured content as JSON (what
the MCP spec asks servers to send for older clients) is left out. Everything else (images,
audio, other text) goes to the model as extra content.
"""

import asyncio
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

import fastmcp
from mcp.types import ImageContent, TextContent
from pydantic_ai import (
    BinaryContent,
    BinaryImage,
    ModelMessage,
    ToolFailed,
    ToolReturn,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
import pytest

from agentpool import Agent, AgentPool
from agentpool.mcp_server import MCPClient
from agentpool.mcp_server.tool_bridge import ToolManagerBridge
from agentpool.tools.base import ToolResult
from agentpool_config.mcp_server import StdioMCPServerConfig
from tests.mcp_server.result_server import PNG


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


SERVER = Path(__file__).parent.parent / "mcp_server" / "result_server.py"
CONFIG = StdioMCPServerConfig(name="results", command=sys.executable, args=[str(SERVER)])
TIMEOUT = 60


async def _call(name: str) -> Any:
    async with asyncio.timeout(TIMEOUT), MCPClient(config=CONFIG) as client:
        return await client.call_tool(name)


@pytest.mark.parametrize(
    ("tool", "expected"),
    [
        ("text_only", "hello"),
        ("two_texts", ["a", "b"]),
        ("point", {"x": 1, "y": 2}),
        ("word", "abc"),
    ],
)
async def test_value_is_structured_content_or_text(tool: str, expected: Any) -> None:
    """No placeholder, no wrapper: the value itself (a plain dict, not a generated class)."""
    result = await _call(tool)
    assert result == expected
    assert type(result) is type(expected)


async def test_image_only_result_is_the_image() -> None:
    result = await _call("picture")
    assert isinstance(result, BinaryImage)
    assert result.data == PNG


async def test_text_with_image_keeps_both() -> None:
    result = await _call("captioned_picture")
    assert isinstance(result, ToolReturn)
    assert result.return_value == "a picture"
    assert isinstance(result.content, list)
    (image,) = result.content
    assert isinstance(image, BinaryContent)
    assert image.data == PNG


async def test_error_result_raises() -> None:
    with pytest.raises(ToolFailed, match="it broke"):
        await _call("fails")


def _calling(tool: str, seen: dict[str, Any]) -> FunctionModel:
    """A model that calls ``tool`` once and records the request with its result."""

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        if not any(isinstance(p, ToolReturnPart) for m in messages for p in m.parts):
            yield {0: DeltaToolCall(name=tool, json_args="{}")}
            return
        seen["parts"] = list(messages[-1].parts)
        yield "done"

    return FunctionModel(stream_function=model)


@pytest.mark.parametrize(
    ("tool", "expected"),
    [("text_only", "hello"), ("point", {"x": 1, "y": 2}), ("word", "abc")],
)
async def test_model_gets_the_value_as_tool_result_once(tool: str, expected: Any) -> None:
    """The text is the tool result, not a placeholder; nothing is sent twice."""
    seen: dict[str, Any] = {}
    agent = Agent(name="caller", model=_calling(tool, seen), mcp_servers=[CONFIG])
    async with asyncio.timeout(TIMEOUT), agent:
        await agent.run("go")
    (part,) = seen["parts"]  # No extra user prompt part repeating the text
    assert isinstance(part, ToolReturnPart)
    assert part.content == expected


async def test_model_gets_image_after_text() -> None:
    seen: dict[str, Any] = {}
    agent = Agent(name="caller", model=_calling("captioned_picture", seen), mcp_servers=[CONFIG])
    async with asyncio.timeout(TIMEOUT), agent:
        await agent.run("go")
    tool_part, user_part = seen["parts"]
    assert isinstance(tool_part, ToolReturnPart)
    assert tool_part.content == "a picture"
    assert isinstance(user_part, UserPromptPart)
    assert any(isinstance(c, BinaryContent) and c.data == PNG for c in user_part.content)


# --- The tool bridge: MCP tools (and native ones) re-exposed to other agents ---


def native_picture() -> ToolResult:
    """A native tool answering with text and an image."""
    return ToolResult(content=["see", BinaryImage(data=PNG, media_type="image/png")])


def native_tool_return() -> ToolReturn:
    """A native tool answering with a pydantic-ai ToolReturn."""
    return ToolReturn(return_value={"n": 1}, content=["note"])


async def _bridge_results(*names: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Call ``names`` through the bridge; return the listed tools and the call results."""
    async with asyncio.timeout(TIMEOUT), AgentPool() as pool:
        agent = Agent(name="caller", model="test", mcp_servers=[CONFIG])
        agent.tools.register_tool(native_picture)
        agent.tools.register_tool(native_tool_return)
        await pool.add_agent(agent)
        async with (
            ToolManagerBridge(node=agent) as bridge,
            fastmcp.Client(bridge.url, auth=bridge.token) as client,
        ):
            listed = {t.name: t for t in await client.list_tools()}
            results = {n: await client.call_tool(n, {}, raise_on_error=False) for n in names}
    return listed, results


async def test_bridge_passes_mcp_results_through() -> None:
    names = ["text_only", "two_texts", "point", "word", "picture", "captioned_picture", "fails"]
    listed, results = await _bridge_results(*names)

    def texts(name: str) -> list[str]:
        return [b.text for b in results[name].content if isinstance(b, TextContent)]

    assert texts("text_only") == ["hello"]
    assert results["text_only"].structured_content is None
    assert texts("two_texts") == ["a", "b"]
    # Structured content plus its JSON as text, under the upstream output schema
    assert listed["point"].output_schema == {
        "description": "A point.",
        "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
        "required": ["x", "y"],
        "type": "object",
    }
    assert results["point"].structured_content == {"x": 1, "y": 2}
    assert results["point"].data.x == 1
    assert len(texts("point")) == 1
    assert listed["word"].output_schema
    assert listed["word"].output_schema.get("x-fastmcp-wrap-result")
    assert results["word"].structured_content == {"result": "abc"}
    assert results["word"].data == "abc"
    (image,) = results["picture"].content
    assert isinstance(image, ImageContent)
    assert image.mime_type == "image/png"
    text, image = results["captioned_picture"].content
    assert isinstance(text, TextContent)
    assert text.text == "a picture"
    assert isinstance(image, ImageContent)
    assert results["fails"].is_error
    assert "it broke" in texts("fails")[0]


async def test_bridge_converts_native_rich_results() -> None:
    _, results = await _bridge_results("native_picture", "native_tool_return")
    text, image = results["native_picture"].content
    assert isinstance(text, TextContent)
    assert text.text == "see"
    assert isinstance(image, ImageContent)
    assert image.mime_type == "image/png"
    value, note = results["native_tool_return"].content
    assert isinstance(value, TextContent)
    assert isinstance(note, TextContent)
    assert note.text == "note"
    assert results["native_tool_return"].structured_content == {"n": 1}


# --- Code mode: scripts get the value the stub promises ---


async def _run_script(code: str) -> Any:
    agent = Agent(name="caller", model="test", mcp_servers=[CONFIG], tool_mode="codemode")
    async with asyncio.timeout(TIMEOUT), agent:
        await agent.tools.get_tools()  # Hands the tools to code mode
        provider = agent.tools._codemode_provider
        assert provider
        return await provider.execute(agent.get_context(), code, "t")


async def test_codemode_scripts_get_plain_values() -> None:
    code = """
async def main():
    p = await point()
    return [await text_only(), await word(), p["x"] + p["y"], await two_texts()]
"""
    assert await _run_script(code) == ["hello", "abc", 3, ["a", "b"]]


async def test_codemode_error_raises_in_script() -> None:
    code = """
async def main():
    try:
        await fails()
    except Exception as e:
        return f"caught: {e}"
"""
    assert await _run_script(code) == "caught: it broke"


async def test_codemode_stub_return_types() -> None:
    """Without an output schema the result is mostly text, not the dict it used to promise.

    (``Any`` would be exact: schemez renders an empty return schema as ``str``.)
    """
    agent = Agent(name="caller", model="test", mcp_servers=[CONFIG], tool_mode="codemode")
    async with asyncio.timeout(TIMEOUT), agent:
        (execute,) = await agent.tools.get_tools()
    assert "async def text_only() -> str" in execute.description
    assert "async def point() -> dict[str, typing.Any]" in execute.description
    assert "async def word() -> str" in execute.description


# --- The conversions themselves ---


async def test_embedded_blob_becomes_binary_content() -> None:
    """Not a ``[Binary data: ...]`` text the model would take for the tool's answer."""
    import base64

    from mcp.types import BlobResourceContents, EmbeddedResource

    from agentpool.mcp_server.conversions import from_mcp_content

    blob = BlobResourceContents(
        uri="file:///a.pdf", blob=base64.b64encode(b"%PDF").decode(), mime_type="application/pdf"
    )
    (content,) = await from_mcp_content([EmbeddedResource(type="resource", resource=blob)])
    assert isinstance(content, BinaryContent)
    assert content.data == b"%PDF"
    assert content.media_type == "application/pdf"


def test_to_mcp_content_blocks() -> None:
    from mcp.types import AudioContent, EmbeddedResource, ResourceLink
    from pydantic_ai import ImageUrl

    from agentpool.mcp_server.conversions import to_mcp_content

    blocks = to_mcp_content([
        "text",
        BinaryImage(data=PNG, media_type="image/png"),
        BinaryContent(data=b"RIFF", media_type="audio/wav"),
        BinaryContent(data=b"%PDF", media_type="application/pdf"),
        ImageUrl(url="https://x.org/a.png"),
        {"n": 1},
    ])
    kinds = [type(b) for b in blocks]
    assert kinds == [
        TextContent,
        ImageContent,
        AudioContent,
        EmbeddedResource,
        ResourceLink,
        TextContent,
    ]
    link = blocks[4]
    assert isinstance(link, ResourceLink)
    assert link.mime_type == "image/png"
    last = blocks[5]
    assert isinstance(last, TextContent)
    assert last.text == '{"n":1}'
