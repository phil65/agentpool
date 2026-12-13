"""grep's `max_matches` caps the matches in total, for every backend.

ripgrep's `--max-count` and GNU grep's `--max-count` limit matches per file: the
parsers cap the total, so truncation is reported when there are more matches than
asked for (and only then), not only when the output size limit is hit.
"""

import shutil
from typing import TYPE_CHECKING, Any

from exxec import LocalExecutionEnvironment
from fsspec.implementations.local import LocalFileSystem
import pytest
from upathtools import to_async_fs

from agentpool import Agent, AgentContext
from agentpool.agents.events import StatsContentItem
from agentpool.tool_impls.grep import create_grep_tool
from agentpool_toolsets.fsspec_toolset.grep import (
    _parse_gnu_grep_output,
    _parse_ripgrep_json_output,
    grep_with_fsspec,
    grep_with_subprocess,
)


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """Three files with three matching lines each (9 matches), plus other lines."""
    for name in ("a", "b", "c"):
        lines = ["needle 1", "other", "needle 2", "other", "needle 3", "tail"]
        (tmp_path / f"{name}.txt").write_text("\n".join(lines) + "\n")
    return tmp_path


BACKENDS = [
    pytest.param(
        "ripgrep",
        marks=pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed"),
    ),
    pytest.param("grep", marks=pytest.mark.skipif(shutil.which("grep") is None, reason="no grep")),
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("max_matches", "count", "truncated"),
    [(4, 4, True), (8, 8, True), (9, 9, False), (20, 9, False)],
)
async def test_subprocess_grep_caps_matches_in_total(
    tree: Path, backend: Any, max_matches: int, count: int, truncated: bool
):
    async with LocalExecutionEnvironment() as env:
        result = await grep_with_subprocess(
            env, "needle", str(tree), backend=backend, max_matches=max_matches
        )
    assert "error" not in result, result
    assert result["match_count"] == count
    assert result["was_truncated"] is truncated
    assert result["matches"].count("needle") == count


@pytest.mark.parametrize(
    ("max_matches", "count", "truncated"),
    [(4, 4, True), (9, 9, False), (20, 9, False)],
)
async def test_fsspec_grep_reports_truncation_only_for_more_matches(
    tree: Path, max_matches: int, count: int, truncated: bool
):
    fs = to_async_fs(LocalFileSystem())
    result = await grep_with_fsspec(fs, "needle", str(tree), max_matches=max_matches)
    assert result["match_count"] == count
    assert result["was_truncated"] is truncated


def _rg_event(kind: str, path: str, line: int, text: str) -> str:
    import json

    data = {"path": {"text": path}, "line_number": line, "lines": {"text": text + "\n"}}
    return json.dumps({"type": kind, "data": data})


def test_ripgrep_parser_drops_context_of_the_cut_match():
    # max_matches=1, context 1: the second match and its leading context line go
    stdout = "\n".join([
        _rg_event("context", "f", 1, "before"),
        _rg_event("match", "f", 2, "needle"),
        _rg_event("context", "f", 3, "after"),
        _rg_event("context", "f", 9, "before second"),
        _rg_event("match", "f", 10, "needle again"),
    ])
    result = _parse_ripgrep_json_output(stdout, 10_000, max_matches=1, context_lines=1)
    assert result["match_count"] == 1
    assert result["was_truncated"] is True
    table = result["matches"]
    assert "before |" in table
    assert "after |" in table
    assert "before second" not in table
    assert "needle again" not in table


def test_gnu_grep_parser_drops_context_of_the_cut_match():
    stdout = (
        "f\x001-before\nf\x002:needle\nf\x003-after\n--\n"
        "f\x009-before second\nf\x0010:needle again\n"
    )
    result = _parse_gnu_grep_output(stdout, 10_000, max_matches=1, context_lines=1)
    assert result["match_count"] == 1
    assert result["was_truncated"] is True
    assert "before second" not in result["matches"]
    assert "needle again" not in result["matches"]


@pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed")
async def test_grep_tool_reports_total_cap_in_stats(tree: Path, monkeypatch: pytest.MonkeyPatch):
    from agentpool.agents.events import StreamEventEmitter

    seen: list[Any] = []

    async def progress(self: Any, *args: Any, items: list[Any] | None = None, **kw: Any) -> None:
        seen.extend(items or [])

    monkeypatch.setattr(StreamEventEmitter, "tool_call_progress", progress)
    agent = Agent[None](name="grep_agent", model="test")
    ctx = AgentContext(node=agent, tool_call_id="call_1", tool_name="grep", tool_input={})
    async with LocalExecutionEnvironment() as env:
        tool = create_grep_tool(env=env)
        tool._grep_backend = "ripgrep"
        text = await tool.execute_and_unwrap(
            ctx=ctx, pattern="needle", path=str(tree), max_matches=5
        )
    stats = [item for item in seen if isinstance(item, StatsContentItem)]
    assert stats == [StatsContentItem(matches=5, truncated=True)]
    assert "Found 5 matches" in str(text)
    assert "[Results truncated]" in str(text)
