"""Zed tool results: the content Zed stored, in its old and current forms."""

import base64
from contextlib import closing
import json
import sqlite3
from typing import TYPE_CHECKING

from pydantic_ai import BinaryContent, ToolReturnPart
import pytest

from agentpool_config.storage import ZedStorageConfig
from agentpool_storage.zed_provider.provider import ZedStorageProvider


if TYPE_CHECKING:
    from pathlib import Path


# 1x1 PNG
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


async def _part(
    tmp_path: Path, content: object, output: object = None, name: str = "read_file"
) -> ToolReturnPart:
    """The result of a tool call, as read from a thread with it."""
    result = {
        "tool_use_id": "t1",
        "tool_name": name,
        "is_error": False,
        "content": content,
        "output": output,
    }
    agent = {"content": [{"Text": "done"}], "tool_results": {"t1": result}}
    thread = {"title": "t", "version": "0.3.0", "messages": [{"Agent": agent}]}
    path = tmp_path / "threads.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE threads (id TEXT, data_type TEXT, data BLOB)")
        db.execute("INSERT INTO threads VALUES ('t', 'json', ?)", (json.dumps(thread).encode(),))
        db.commit()
    provider = ZedStorageProvider(ZedStorageConfig(path=str(path)))
    [message] = await provider.get_session_messages("t")
    [part] = [p for m in message.messages for p in m.parts if isinstance(p, ToolReturnPart)]
    return part


@pytest.mark.parametrize(
    "content",
    [
        [{"Text": "hello"}],  # Since September 2026: a list
        {"Text": "hello"},  # Before: one item
        "hello",  # An item as plain string
        [{"Text": "hel"}, {"Text": "lo"}],
    ],
)
async def test_tool_result_text_in_every_form(tmp_path: Path, content: object) -> None:
    part = await _part(tmp_path, content)
    assert part.content == "hello"


async def test_edit_file_result_keeps_the_text_the_model_saw(tmp_path: Path) -> None:
    """Its raw output is a structured diff; the text comes from the content."""
    output = {"input_path": "a.py", "old_text": "x", "new_text": "y", "diff": "-x\n+y"}
    content = {"Text": "Edited a.py successfully"}
    part = await _part(tmp_path, content, output, name="edit_file")
    assert part.content == "Edited a.py successfully"


async def test_raw_output_when_the_content_has_no_text(tmp_path: Path) -> None:
    part = await _part(tmp_path, None, "raw text")
    assert part.content == "raw text"


async def test_tool_result_images_are_kept(tmp_path: Path) -> None:
    image = {"Image": {"source": base64.b64encode(PNG).decode(), "size": None}}
    part = await _part(tmp_path, [{"Text": "screenshot"}, image])
    assert isinstance(part.content, list)
    text, binary = part.content
    assert text == "screenshot"
    assert isinstance(binary, BinaryContent)
    assert binary.data == PNG
    assert binary.media_type == "image/png"
