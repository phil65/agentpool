"""The read tool returns converted documents within its size limits."""

from pathlib import Path
from typing import Any

from exxec import LocalExecutionEnvironment
from pydantic_ai import BinaryContent

from agentpool import Agent, AgentContext
from agentpool.prompts.conversion_manager import ConversionManager
from agentpool.tool_impls.read import create_read_tool
from agentpool_config.converters import ConversionConfig


PDF = Path(__file__).parents[1] / "prompts" / "data" / "two_pages.pdf"
FULL = (
    '<!-- docler:page_break {"next_page":1} -->\n\nFirst page text\n\n'
    '<!-- docler:page_break {"next_page":2} -->\n\nSecond page text'
)


def _ctx() -> AgentContext:
    agent = Agent[None](name="a", model="test")
    return AgentContext(node=agent, tool_call_id="call_1", tool_name="read", tool_input={})


async def _read(**kwargs: Any) -> Any:
    tool = create_read_tool(
        env=LocalExecutionEnvironment(),
        converter=ConversionManager(ConversionConfig()),
        large_file_tokens=kwargs.pop("large_file_tokens", 12_000),
    )
    return await tool.execute_and_unwrap(ctx=_ctx(), **kwargs)


async def test_small_documents_are_returned_whole() -> None:
    assert await _read(path=str(PDF)) == FULL


async def test_large_documents_are_cut_with_a_note() -> None:
    lines = FULL.splitlines()
    # 12 tokens ~ 48 characters (line contents, without newlines): the first marker line
    # (43) and the empty line fit, the page text (15 more) doesn't
    result = await _read(path=str(PDF), large_file_tokens=12)
    # lines 1-2 are the marker and an empty line, then the note
    assert result.startswith(f"{lines[0]}\n\n\n[Converted document: {len(lines)} lines")
    assert "Showing lines 1-2; read on with line=3 and limit" in result
    assert "First page text" not in result
    # Not even the first line fits: its start is shown
    result = await _read(path=str(PDF), large_file_tokens=5)
    assert result.startswith(lines[0][:20] + "\n\n[Converted document")
    assert "Showing the start of line 1" in result


async def test_line_and_limit_select_lines_of_the_markdown() -> None:
    assert await _read(path=str(PDF), line=5, limit=3) == (
        '<!-- docler:page_break {"next_page":2} -->\n\nSecond page text'
    )
    assert await _read(path=str(PDF), line=-1) == "Second page text"
    # A range is honored even for a document above the threshold, without the note
    assert await _read(path=str(PDF), line=3, limit=1, large_file_tokens=5) == "First page text"


async def test_files_the_converter_cannot_read_stay_binary(tmp_path: Path) -> None:
    path = tmp_path / "blob.bin"
    path.write_bytes(b"\x00\x01\x02 binary")
    result = await _read(path=str(path))
    assert isinstance(result, list)
    assert isinstance(result[0], BinaryContent)


class _Sandbox(LocalExecutionEnvironment):
    """An environment whose files are elsewhere (a memory filesystem)."""

    def __init__(self, fs: Any) -> None:
        super().__init__()
        self._fs = fs

    def get_fs(self) -> Any:
        return self._fs


async def _read_in(env: LocalExecutionEnvironment, path: str) -> Any:
    tool = create_read_tool(env=env, converter=ConversionManager(ConversionConfig()))
    return await tool.execute_and_unwrap(ctx=_ctx(), path=path)


async def test_documents_are_read_from_the_agents_environment() -> None:
    """#75.4: a sandbox's document is converted; the host file of that path is not read."""
    from fsspec.implementations.asyn_wrapper import AsyncFileSystemWrapper
    from fsspec.implementations.memory import MemoryFileSystem

    memory = MemoryFileSystem(skip_instance_cache=True)
    memory.store, memory.pseudo_dirs = {}, [""]
    memory.pipe("/sandbox_only.pdf", PDF.read_bytes())
    sandbox = _Sandbox(AsyncFileSystemWrapper(memory))

    assert await _read_in(sandbox, "/sandbox_only.pdf") == FULL
    host_only = await _read_in(sandbox, str(PDF))
    assert "First page text" not in str(host_only)  # Not in the sandbox: an error


def _limited(markdown: str, max_file_size_kb: int) -> str:
    tool = create_read_tool(env=LocalExecutionEnvironment(), max_file_size_kb=max_file_size_kb)
    return tool._limit_markdown(markdown, None, None, max_file_size_kb * 1024)


def test_converted_documents_keep_the_byte_limit() -> None:
    """#75.5: under the token threshold the byte limit still holds (multibyte text too)."""
    for markdown in ("漢" * 35_000, "a" * 40_000, "漢\n" * 30_000):
        limited = _limited(markdown, 16)
        body = limited.split("\n\n[Converted document")[0]
        assert len(body.encode()) <= 16 * 1024
        assert "[Converted document" in limited


def test_a_document_that_fits_gets_no_note() -> None:
    """#75.5: no "read on" hint pointing past the end of the document."""
    markdown = "abc\n" * 3_000  # 12 KB, ~3000 tokens
    assert _limited(markdown, 64) == markdown


def test_the_read_on_hint_points_into_the_document() -> None:
    """#75.5: lines whose newlines push it over the limit: the hint names a next line."""
    import re

    markdown = "abc\n" * 15_000  # Line bodies fit 48 KB, with the newlines they don't
    limited = _limited(markdown, 64)
    match = re.search(r"read on with line=(\d+)", limited)
    assert match is not None
    assert int(match.group(1)) <= 15_000
