from typing import TYPE_CHECKING

from agentpool.mime_utils import guess_type
from agentpool_config.converters import ConversionConfig


if TYPE_CHECKING:
    from io import BytesIO

    from docler.converters.base import DocumentConverter
    from upathtools import JoinablePathLike


class ConversionManager:
    """Converts documents to markdown with the first configured converter that supports them.

    docler's converters are async (they run blocking backends off the event loop themselves),
    so they are awaited directly.
    """

    def __init__(self, config: ConversionConfig | list[DocumentConverter]) -> None:
        """Create the manager.

        Args:
            config: The conversion config, or the converters to use (in order of preference)
        """
        if isinstance(config, list):
            self.config = ConversionConfig()
            self._converters = config
        else:
            self.config = config
            self._converters = [i.get_provider() for i in config.providers or []]

    def _find_converter(self, mime_type: str) -> DocumentConverter | None:
        return next((c for c in self._converters if c.supports_mime_type(mime_type)), None)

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
            ValueError: No converter supports the file's type
        """
        mime_type = guess_type(str(path)) or "text/plain"
        if (converter := self._find_converter(mime_type)) is None:
            msg = f"No converter supports {mime_type!r} ({path})"
            raise ValueError(msg)
        document = await converter.convert_file(path)
        return document.content

    async def convert_content(self, content: bytes | BytesIO | str, mime_type: str) -> str:
        """Convert content to markdown with the first converter that supports it.

        Args:
            content: The content (bytes, BytesIO, or base64-encoded string)
            mime_type: The content's MIME type

        Raises:
            ValueError: No converter supports the MIME type
        """
        if (converter := self._find_converter(mime_type)) is None:
            msg = f"No converter supports {mime_type!r}"
            raise ValueError(msg)
        document = await converter.convert_content(content, mime_type)
        return document.content
