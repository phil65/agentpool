"""Document-to-markdown conversion with `docler-rs` converters."""

import asyncio
import base64
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

from docler_rs import Converter, DoclerError
from upathtools import read_path, to_upath

from agentpool.mime_utils import guess_type
from agentpool_config.converters import ConversionConfig


if TYPE_CHECKING:
    from collections.abc import Sequence

    from docler_rs import Document
    from upathtools import JoinablePathLike


_LOCAL_PROTOCOLS = frozenset({"", "file", "local"})


def _normalize_mime(mime_type: str) -> str:
    return mime_type.split(";", 1)[0].strip().lower()


def _render(document: Document) -> str:
    """The document's markdown, with page markers only where it has real boundaries.

    PDF pages, slides, sheets and page breaks are marked
    (`<!-- docler:page_break {"next_page":N} -->`, with the sheet / slide name); a document
    without boundaries (HTML, text, CSV) is its plain markdown.
    """
    return document.markdown("none" if document.unit == "whole" else "docler")


class ConversionManager:
    """Converts documents to markdown with the first converter that supports their MIME type.

    Converters come from `docler-rs` and run off the event loop (on Tokio), so conversions are
    awaited directly. Local files are read by docler itself; other paths (s3://, https://, ...)
    are read here and passed as bytes.
    """

    def __init__(self, config: ConversionConfig | Sequence[Converter]) -> None:
        """Create the manager.

        Args:
            config: The conversion config, or the converters to use (in order of preference)
        """
        if isinstance(config, ConversionConfig):
            self.config = config
            converters = [Converter(cfg) for cfg in config.get_converter_configs()]
        else:
            self.config = ConversionConfig(providers=[])
            converters = list(config)
        self._converters = [
            (converter, frozenset(_normalize_mime(m) for m in converter.mime_types))
            for converter in converters
        ]

    def _find_converter(self, mime_type: str) -> Converter | None:
        normalized = _normalize_mime(mime_type)
        return next((c for c, mimes in self._converters if normalized in mimes), None)

    def supports_file(self, path: JoinablePathLike) -> bool:
        """Whether a converter supports the file (judged by its MIME type).

        Args:
            path: The file's path
        """
        mime_type = guess_type(str(path)) or "application/octet-stream"
        return self._find_converter(mime_type) is not None

    def supports_content(self, mime_type: str) -> bool:
        """Whether a converter supports content of this MIME type.

        Args:
            mime_type: The content's MIME type
        """
        return self._find_converter(mime_type) is not None

    async def convert_file(self, path: JoinablePathLike) -> str:
        """Convert a file to markdown with the first converter that supports it.

        Args:
            path: The file's path (local or remote URI)

        Raises:
            ValueError: No converter supports the file's type, the file exceeds `max_size`,
                or the conversion failed
        """
        upath = to_upath(path)
        mime_type = guess_type(str(path)) or "application/octet-stream"
        if (converter := self._find_converter(mime_type)) is None:
            msg = f"No converter supports {mime_type!r} ({path})"
            raise ValueError(msg)
        if upath.protocol in _LOCAL_PROTOCOLS:
            local_path = upath.path
            stat = await asyncio.to_thread(Path(local_path).stat)
            self._check_size(stat.st_size, str(path))
            document = await self._convert(converter, local_path, mime_type, str(path))
        else:
            data = await read_path(upath, mode="rb")
            self._check_size(len(data), str(path))
            document = await self._convert(
                converter, data, mime_type, str(path), filename=upath.name
            )
        return _render(document)

    async def convert_content(self, content: bytes | BytesIO | str, mime_type: str) -> str:
        """Convert content to markdown with the first converter that supports it.

        Args:
            content: The content (bytes, BytesIO, or base64-encoded string)
            mime_type: The content's MIME type

        Raises:
            ValueError: No converter supports the MIME type, the content exceeds `max_size`,
                or the conversion failed
        """
        if (converter := self._find_converter(mime_type)) is None:
            msg = f"No converter supports {mime_type!r}"
            raise ValueError(msg)
        match content:
            case bytes():
                data = content
            case BytesIO():
                data = content.getvalue()
            case str():
                data = base64.b64decode(content)
        self._check_size(len(data), f"{mime_type} content")
        document = await self._convert(converter, data, mime_type, f"{mime_type} content")
        return _render(document)

    def _check_size(self, size: int, label: str) -> None:
        if self.config.max_size is not None and size > self.config.max_size:
            msg = (
                f"{label} is {size} bytes, more than the conversion limit of {self.config.max_size}"
            )
            raise ValueError(msg)

    async def _convert(
        self,
        converter: Converter,
        source: str | bytes,
        mime_type: str,
        label: str,
        *,
        filename: str | None = None,
    ) -> Document:
        """Convert with `converter`, mapping docler errors to `ValueError`.

        Images are not extracted: the markdown is for a model, which cannot follow references
        to extracted image files.
        """
        try:
            return await converter.convert(
                source, images=False, mime_type=mime_type, filename=filename
            )
        except DoclerError as err:
            msg = f"Converting {label} with {converter.name!r} failed: {err}"
            raise ValueError(msg) from err
