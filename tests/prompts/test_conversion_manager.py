"""``ConversionManager`` converts with the first docler-rs converter that supports the type."""

import base64
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

from docler_rs import Converter
import fsspec
from pydantic import ValidationError
import pytest

from agentpool.prompts.conversion_manager import ConversionManager
from agentpool_config.converters import ConversionConfig


if TYPE_CHECKING:
    from collections.abc import Iterator


HTML = (
    b"<html><head><title>T</title><script>x()</script></head>"
    b"<body><h1>Hi</h1><p>a <b>b</b></p></body></html>"
)
CSV = b"Name;Preis\nApfel;1,50\n"


@pytest.fixture
def html_file(tmp_path: Path) -> Path:
    path = tmp_path / "page.html"
    path.write_bytes(HTML)
    return path


@pytest.fixture
def memory_html() -> Iterator[str]:
    fs = fsspec.filesystem("memory")
    fs.pipe("/conversion-test/page.html", HTML)
    yield "memory://conversion-test/page.html"
    fs.rm("/conversion-test", recursive=True)


async def test_default_config_uses_local_converters(html_file: Path, tmp_path: Path) -> None:
    manager = ConversionManager(ConversionConfig())
    # The markdown itself (head and scripts dropped), not a Document's repr
    assert await manager.convert_file(html_file) == "# Hi\n\na **b**"

    csv_path = tmp_path / "prices.csv"
    csv_path.write_bytes(CSV)
    assert await manager.convert_file(csv_path) == (
        "| Name | Preis |\n| --- | --- |\n| Apfel | 1,50 |"
    )
    for name in ["a.pdf", "a.docx", "a.pptx", "a.xlsx", "a.ods", "a.md", "a.txt"]:
        assert manager.supports_file(name), name
    assert not manager.supports_file("photo.png")


async def test_paged_documents_keep_their_page_markers() -> None:
    pdf = Path(__file__).parent / "data" / "two_pages.pdf"
    markdown = await ConversionManager(ConversionConfig()).convert_file(pdf)
    assert markdown == (
        '<!-- docler:page_break {"next_page":1} -->\n\nFirst page text\n\n'
        '<!-- docler:page_break {"next_page":2} -->\n\nSecond page text'
    )


async def test_pdf_layout_is_configurable() -> None:
    config = ConversionConfig.model_validate({"providers": [{"type": "pdf_layout"}]})
    pdf = Path(__file__).parent / "data" / "two_pages.pdf"
    markdown = await ConversionManager(config).convert_file(pdf)
    first, second = markdown.split('<!-- docler:page_break {"next_page":2} -->')
    assert "```text\nFirst page text\n```" in first
    assert "```text\nSecond page text\n```" in second


async def test_first_supporting_converter_wins(html_file: Path) -> None:
    manager = ConversionManager([Converter({"type": "text"}), Converter({"type": "html"})])
    assert await manager.convert_file(html_file) == "# Hi\n\na **b**"


async def test_no_supporting_converter_is_a_clear_error(html_file: Path) -> None:
    for manager in [
        ConversionManager([Converter({"type": "unpdf"})]),
        ConversionManager(ConversionConfig(providers=[])),
    ]:
        with pytest.raises(ValueError, match="No converter"):
            await manager.convert_file(html_file)
        with pytest.raises(ValueError, match="No converter"):
            await manager.convert_content(HTML, "text/html")


async def test_remote_paths_are_read_and_converted(memory_html: str) -> None:
    manager = ConversionManager(ConversionConfig())
    assert await manager.convert_file(memory_html) == "# Hi\n\na **b**"


async def test_convert_content_accepts_bytes_bytesio_and_base64() -> None:
    manager = ConversionManager(ConversionConfig())
    encoded = base64.b64encode(HTML).decode()
    for content in [HTML, BytesIO(HTML), encoded]:
        assert await manager.convert_content(content, "text/html; charset=utf-8") == (
            "# Hi\n\na **b**"
        )


async def test_max_size_refuses_larger_documents(html_file: Path, memory_html: str) -> None:
    manager = ConversionManager(ConversionConfig(max_size=len(HTML) - 1))
    for path in [html_file, memory_html]:
        with pytest.raises(ValueError, match="conversion limit"):
            await manager.convert_file(path)
    with pytest.raises(ValueError, match="conversion limit"):
        await manager.convert_content(HTML, "text/html")
    assert await ConversionManager(ConversionConfig(max_size=len(HTML))).convert_file(html_file)


async def test_conversion_failures_are_value_errors(tmp_path: Path) -> None:
    path = tmp_path / "latin1.txt"
    path.write_bytes("Grüße".encode("latin-1"))  # undeclared non-UTF-8 text
    manager = ConversionManager(ConversionConfig())
    with pytest.raises(ValueError, match="'text' failed") as exc_info:
        await manager.convert_file(path)
    assert exc_info.value.__cause__ is not None


def test_config_parses_typed_providers() -> None:
    config = ConversionConfig.model_validate({
        "providers": [{"type": "csv", "delimiter": "semicolon"}, {"type": "unpdf"}],
        "max_size": 1024,
    })
    assert [p.type for p in config.get_converter_configs()] == ["csv", "unpdf"]
    assert [p.type for p in ConversionConfig().get_converter_configs()] == [
        "unpdf",
        "undoc",
        "calamine",
        "html",
        "csv",
        "text",
    ]
    for invalid in [
        {"providers": [{"type": "markitdown"}]},
        {"providers": [{"type": "csv", "delimiter": ","}]},
        {"default_provider": "unpdf"},
    ]:
        with pytest.raises(ValidationError):
            ConversionConfig.model_validate(invalid)
