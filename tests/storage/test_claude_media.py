"""Images and documents of Claude Code transcripts reach the history as content."""

import base64
import json
from typing import TYPE_CHECKING, Any

from pydantic_ai import BinaryContent, DocumentUrl, ModelRequest, ToolReturnPart, UserPromptPart
import pytest
from tracestore import claude

from agentpool_storage.trace_messages import to_chat_message


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 16
PDF = b"%PDF-1.4 test"


def _image() -> dict[str, Any]:
    data = base64.b64encode(PNG).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


@pytest.fixture
def request_of(tmp_path: Path) -> Callable[[list[dict[str, Any]]], ModelRequest]:
    """The request of a transcript's user message with some content, after a tool call."""

    def read(content: list[dict[str, Any]]) -> ModelRequest:
        call = {"type": "tool_use", "id": "tool-1", "name": "screenshot", "input": {}}
        path = tmp_path / "s1.jsonl"
        entries = [
            _entry("assistant", "a1", None, [call]),
            _entry("user", "u1", "a1", content),
        ]
        path.write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")
        found = claude.read(path).messages[-1]
        [request] = to_chat_message(found, "s1", name="claude", model=None).messages
        assert isinstance(request, ModelRequest)
        return request

    return read


def _entry(role: str, uuid: str, parent: str | None, content: list[Any]) -> dict[str, Any]:
    return {
        "type": role,
        "uuid": uuid,
        "parentUuid": parent,
        "sessionId": "s1",
        "timestamp": "2026-12-01T10:00:00Z",
        "message": {"role": role, "content": content},
    }


def _contents(request: ModelRequest) -> list[Any]:
    found: list[Any] = []
    for part in request.parts:
        assert isinstance(part, UserPromptPart)
        found.extend([part.content] if isinstance(part.content, str) else part.content)
    return found


def test_a_users_image_is_content(
    request_of: Callable[[list[dict[str, Any]]], ModelRequest],
) -> None:
    contents = _contents(request_of([{"type": "text", "text": "what is this?"}, _image()]))
    text, image = contents
    assert text == "what is this?"
    assert isinstance(image, BinaryContent)
    assert image.data == PNG
    assert image.media_type == "image/png"


def test_documents_are_content(
    request_of: Callable[[list[dict[str, Any]]], ModelRequest],
) -> None:
    pdf = base64.b64encode(PDF).decode()
    documents = [
        {
            "type": "document",
            "source": {"type": "base64", "media_type": "application/pdf", "data": pdf},
        },
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": "notes"},
        },
        {"type": "document", "source": {"type": "url", "url": "https://example.com/a.pdf"}},
        {"type": "document", "source": {"type": "file", "file_id": "file_1"}, "title": "Spec"},
    ]
    binary, text, url, uploaded = _contents(request_of(documents))
    assert isinstance(binary, BinaryContent)
    assert binary.data == PDF
    assert text == "notes"
    assert url == DocumentUrl(url="https://example.com/a.pdf")
    assert "Spec" in uploaded


def test_a_tool_results_images_are_kept(
    request_of: Callable[[list[dict[str, Any]]], ModelRequest],
) -> None:
    result = {
        "type": "tool_result",
        "tool_use_id": "tool-1",
        "content": [
            {"type": "text", "text": "the page"},
            _image(),
            {"type": "tool_reference", "tool_name": "Read"},
        ],
    }
    [part] = request_of([result]).parts
    assert isinstance(part, ToolReturnPart)
    assert part.tool_name == "screenshot"
    assert isinstance(part.content, list)
    text, image = part.content
    assert text == "the page"
    assert isinstance(image, BinaryContent)
    assert image.data == PNG


def test_a_text_only_tool_result_stays_text(
    request_of: Callable[[list[dict[str, Any]]], ModelRequest],
) -> None:
    result = {
        "type": "tool_result",
        "tool_use_id": "tool-1",
        "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
    }
    [part] = request_of([result]).parts
    assert isinstance(part, ToolReturnPart)
    assert part.content == "a\nb"
