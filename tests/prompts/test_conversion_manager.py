"""``ConversionManager`` converts with the first docler converter that supports the type."""

from typing import TYPE_CHECKING, ClassVar

from docler.converters.base import ConverterResult, DocumentConverter
import pytest

from agentpool.prompts.conversion_manager import ConversionManager


if TYPE_CHECKING:
    from io import BytesIO
    from pathlib import Path


class _PdfConverter(DocumentConverter):
    NAME = "test_agentpool_pdf"
    SUPPORTED_MIME_TYPES: ClassVar[set[str]] = {"application/pdf"}
    calls: ClassVar[list[str]] = []

    async def _convert_async(self, data: BytesIO, mime_type: str) -> ConverterResult:
        self.calls.append(self.NAME)
        return ConverterResult(content=f"# Converted by {self.NAME}\n\n{data.read().decode()}")


class _OtherPdfConverter(_PdfConverter):
    NAME = "test_agentpool_pdf_other"


class _HtmlConverter(DocumentConverter):
    NAME = "test_agentpool_html"
    SUPPORTED_MIME_TYPES: ClassVar[set[str]] = {"text/html"}

    def _convert_sync(self, data: BytesIO, mime_type: str) -> ConverterResult:
        return ConverterResult(content="html")


@pytest.fixture
def pdf_file(tmp_path: Path) -> Path:
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"page text")
    return path


async def test_convert_file_returns_the_markdown_of_the_first_supporting_converter(
    pdf_file: Path,
) -> None:
    _PdfConverter.calls.clear()
    manager = ConversionManager([_HtmlConverter(), _PdfConverter(), _OtherPdfConverter()])
    # The markdown itself: not a coroutine's or a Document's repr
    assert await manager.convert_file(pdf_file) == "# Converted by test_agentpool_pdf\n\npage text"
    assert _PdfConverter.calls == ["test_agentpool_pdf"]


async def test_no_supporting_converter_is_a_clear_error(pdf_file: Path) -> None:
    manager = ConversionManager([_HtmlConverter()])
    with pytest.raises(ValueError, match="No converter"):
        await manager.convert_file(pdf_file)
    with pytest.raises(ValueError, match="No converter"):
        await manager.convert_content(b"page text", "application/pdf")


async def test_convert_content() -> None:
    manager = ConversionManager([_PdfConverter()])
    result = await manager.convert_content(b"page text", "application/pdf")
    assert result == "# Converted by test_agentpool_pdf\n\npage text"


def test_supports_checks_the_mime_type(pdf_file: Path) -> None:
    manager = ConversionManager([_HtmlConverter()])
    assert manager.supports_content("text/html")
    assert not manager.supports_content("application/pdf")
    assert not manager.supports_file(pdf_file)
    assert manager.supports_file("page.html")
