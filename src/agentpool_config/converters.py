"""Converter configuration."""

from docler_rs.config import (
    CalamineConfig,
    ConverterConfig,
    CsvConfig,
    HtmlConfig,
    TextConfig,
    UndocConfig,
    UnpdfConfig,
)
from pydantic import ConfigDict, Field
from schemez import Schema


def default_converter_configs() -> list[ConverterConfig]:
    """The local converters used when no `providers` are configured.

    All run in-process (pure Rust, no API keys): PDF, Office (docx/pptx/xlsx/...), OpenDocument
    spreadsheets, HTML, CSV/TSV, and plain text / Markdown.
    """
    return [
        UnpdfConfig(),
        UndocConfig(),
        CalamineConfig(),
        HtmlConfig(),
        CsvConfig(),
        TextConfig(),
    ]


class ConversionConfig(Schema):
    """Document conversion configuration (converters from `docler-rs`)."""

    providers: list[ConverterConfig] | None = Field(
        default=None,
        examples=[
            [{"type": "unpdf"}, {"type": "undoc"}],
            [{"type": "hybrid", "text": {"type": "unpdf"}, "ocr": {"type": "mistral"}}],
        ],
        title="Converter providers",
    )
    """Converters in order of preference: a document goes to the first one supporting its MIME
    type. Unset uses the local converters (unpdf, undoc, calamine, html, csv, text); an empty
    list disables conversion."""

    max_size: int | None = Field(
        default=None,
        examples=[1048576, 10485760, 52428800],
        title="Size limit",
    )
    """Largest document (in bytes) to convert; larger ones are refused."""

    model_config = ConfigDict(frozen=True)

    def get_converter_configs(self) -> list[ConverterConfig]:
        """The configured converters, or the local defaults when none are configured."""
        if self.providers is None:
            return default_converter_configs()
        return list(self.providers)
