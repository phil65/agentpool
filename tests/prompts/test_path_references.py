"""Files mentioned in a prompt (``PathReference``): media, other binary files, filesystems."""

from typing import TYPE_CHECKING

from aclientp.schema.v2 import ResourceLink
from fsspec.implementations.memory import MemoryFileSystem
from pydantic_ai import BinaryContent, ImageUrl
import pytest
from upathtools.async_ops import to_async_fs

from agentpool.common_types import PathReference
from agentpool.prompts.convert import convert_prompts
from agentpool_server.acp_server.converters import from_acp_content


if TYPE_CHECKING:
    from pathlib import Path

PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"


@pytest.mark.parametrize("mime_type", [None, "image/png"])
async def test_a_mentioned_image_reaches_the_model_as_an_image(
    tmp_path: Path, mime_type: str | None
):
    """Not as text, nor as a ``file://`` URL, which no provider can open."""
    image = tmp_path / "my shot.png"
    image.write_bytes(PNG)
    link = ResourceLink(name="shot", uri=image.as_uri(), mime_type=mime_type)
    name, content = await convert_prompts([from_acp_content(link)])
    assert name == f"[@{image.as_uri().rsplit('/', 1)[1]}]({image.as_uri()})"
    assert isinstance(content, BinaryContent)
    assert (content.data, content.media_type) == (PNG, "image/png")


async def test_other_binary_files_are_named_and_svg_is_text(tmp_path: Path):
    (tmp_path / "data.bin").write_bytes(PNG)
    (tmp_path / "icon.svg").write_text("<svg/>")
    binary = PathReference(str(tmp_path / "data.bin"))
    svg = PathReference(str(tmp_path / "icon.svg"), mime_type="image/svg+xml")
    first, second = await convert_prompts([binary, svg])
    assert f"(binary file, {len(PNG)} bytes)" in str(first)
    assert "<svg/>" in str(second)


async def test_files_are_read_from_the_filesystem_of_the_reference():
    """The one of the session, not the host's."""
    memory = MemoryFileSystem()
    root = "/agentpool-path-references"
    memory.pipe({f"{root}/a.py": b"def mentioned():\n    pass\n", f"{root}/shot.png": PNG})
    fs = to_async_fs(memory)
    try:
        paths = (f"{root}/a.py", f"{root}/shot.png", root)
        text, image, directory = await convert_prompts([PathReference(p, fs=fs) for p in paths])
    finally:
        memory.rm(root, recursive=True)
    assert "def mentioned" in str(text)
    assert isinstance(image, BinaryContent)
    assert "mentioned" in str(directory)


async def test_other_urls_stay_urls():
    link = ResourceLink(name="x", uri="https://example.com/x.png", mime_type="image/png")
    assert await convert_prompts([from_acp_content(link)]) == [
        ImageUrl("https://example.com/x.png")
    ]
