"""The read tool keeps its size limits for files with long lines, like minified JSON."""

from typing import TYPE_CHECKING, Any

from exxec import LocalExecutionEnvironment
import pytest

from agentpool import Agent, AgentContext
from agentpool.repomap.context import generate_file_context
from agentpool.tool_impls.read import create_read_tool


if TYPE_CHECKING:
    from pathlib import Path


async def _read(path: Path, **kwargs: Any) -> Any:
    tool = create_read_tool(
        env=LocalExecutionEnvironment(), max_file_size_kb=1, large_file_tokens=200
    )
    agent = Agent[None](name="a", model="test")
    ctx = AgentContext(node=agent, tool_call_id="call_1", tool_name="read", tool_input={})
    return await tool.execute_and_unwrap(ctx=ctx, path=str(path), **kwargs)


@pytest.mark.parametrize("lines", [1, 200])
async def test_a_large_file_with_long_lines_is_cut(tmp_path: Path, lines: int) -> None:
    file = tmp_path / "data.txt"
    file.write_text("\n".join(["é" * 5000] * lines), encoding="utf-8")
    shown = await _read(file)
    assert "é" * 100 in shown
    text, note = shown.split("\n\n[Content truncated")
    assert note == " at 800 bytes]"  # 200 tokens
    assert len(text.encode()) <= 800


async def test_the_start_of_a_line_over_the_limit_is_shown(tmp_path: Path) -> None:
    file = tmp_path / "data.txt"
    file.write_text("short\n" + "é" * 5000 + "\nlast\n", encoding="utf-8")
    start = "é" * 512 + "\n\n[Content truncated at 1024 bytes]"
    assert await _read(file, line=2) == start
    assert await _read(file, line=2, limit=1) == start
    assert await _read(file, line=-2) == start
    assert await _read(file, line=1) == "short\n\n[Content truncated at 1024 bytes]"
    assert await _read(file, line=3) == "last"


async def test_file_context_of_one_long_line_is_cut(tmp_path: Path) -> None:
    file = tmp_path / "data.txt"
    file.write_text("x" * 100_000, encoding="utf-8")
    context = await generate_file_context(file)
    assert context == "x" * 64_000 + "\n\n[Content truncated at 64000 bytes]"


async def test_an_svg_image_is_read_as_text(tmp_path: Path) -> None:
    file = tmp_path / "logo.svg"
    file.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>\n', encoding="utf-8")
    assert await _read(file) == '<svg xmlns="http://www.w3.org/2000/svg"/>'


async def test_line_numbers_are_those_of_the_structure_map(tmp_path: Path) -> None:
    """A form feed doesn't end a line, as in editors, ripgrep and the structure map."""
    file = tmp_path / "data.py"
    file.write_bytes(b"a = 1\r\n\fb = 2\r\nc = 3\r\n")
    assert await _read(file, line=3) == "c = 3"
    assert await _read(file, line=2, limit=1) == "\fb = 2"
