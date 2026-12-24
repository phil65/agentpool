"""agentic_edit with mode="create" writes new files only."""

from typing import TYPE_CHECKING, Any, Literal

from pydantic_ai import RunContext, RunUsage
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel
import pytest

from agentpool import Agent
from agentpool_toolsets.fsspec_toolset import FSSpecTools


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


@pytest.mark.parametrize(
    ("mode", "existing", "result", "content"),
    [
        ("create", None, "Successfully created", "new\n"),
        ("create", "old\n", "Error: File", "old\n"),
        ("create", "", "Error: File", ""),
        ("overwrite", "old\n", "Successfully edited", "new\n"),
    ],
    ids=["create", "create-existing", "create-existing-empty", "overwrite"],
)
async def test_create_keeps_an_existing_file(
    tmp_path: Path,
    mode: Literal["create", "overwrite"],
    existing: str | None,
    result: str,
    content: str,
):
    async def stream(messages: Any, info: Any) -> AsyncIterator[str]:
        yield "new\n"

    path = tmp_path / "notes.md"
    if existing is not None:
        path.write_text(existing)
    run_ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    async with Agent(name="editor", model=FunctionModel(stream_function=stream)) as agent:
        output = await FSSpecTools(edit_tool="agentic").agentic_edit(
            run_ctx, agent.get_context(), str(path), "write notes", mode=mode
        )
    assert output.startswith(result)
    assert path.read_text() == content
