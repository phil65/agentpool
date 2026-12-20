"""Files people send to the chat server: kept in a temporary directory, size-limited."""

from dataclasses import dataclass
import mimetypes
import re
import shutil
import tempfile
from typing import TYPE_CHECKING
import uuid

from upathtools import to_upath

from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import Mapping

    import httpx2
    from upath import UPath


logger = get_logger(__name__)

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True, slots=True)
class Attachment:
    """A file that came with a message (downloaded) or failed to."""

    filename: str
    path: UPath | None
    """Where it was saved (None: not downloaded, see ``note``)."""
    mime_type: str | None = None
    size: int | None = None
    note: str | None = None
    """Why it was not downloaded (too large, failed)."""

    def describe(self) -> str:
        """The attachment as a line of the agent's prompt."""
        if self.path is None:
            return f"[attachment {self.filename!r}: {self.note or 'not available'}]"
        kind = self.mime_type or "unknown type"
        return f"[attachment {self.filename!r} ({kind}, {self.size} bytes) at {self.path}]"


class TooLargeError(ValueError):
    """A file is larger than the server takes."""


class MediaStore:
    """A temporary directory for downloaded files, removed when the server stops.

    Single files larger than ``max_file_bytes`` are refused. Beyond ``max_total_bytes``
    in all, the oldest files are deleted (a turn reading an old file finds it gone).
    """

    def __init__(self, *, max_file_bytes: int, max_total_bytes: int) -> None:
        self.max_file_bytes = max_file_bytes
        self.max_total_bytes = max_total_bytes
        self._dir: UPath | None = None
        self._files: list[UPath] = []

    def open(self) -> None:
        """Create the directory."""
        if self._dir is None:
            self._dir = to_upath(tempfile.mkdtemp(prefix="agentpool-chat-"))

    def close(self) -> None:
        """Remove the directory and its files."""
        directory, self._dir = self._dir, None
        self._files.clear()
        if directory is not None:
            shutil.rmtree(directory.path, ignore_errors=True)

    @property
    def directory(self) -> UPath:
        if self._dir is None:
            msg = "The media store is not open"
            raise RuntimeError(msg)
        return self._dir

    def check_size(self, size: int | None) -> None:
        """Raise ``TooLargeError`` if a file of ``size`` bytes can't be taken."""
        if size is not None and size > self.max_file_bytes:
            msg = f"{size} bytes, more than {self.max_file_bytes} allowed"
            raise TooLargeError(msg)

    def add(self, filename: str, data: bytes, mime_type: str | None = None) -> Attachment:
        """Save ``data`` as a new file.

        Raises:
            TooLargeError: Larger than a file may be
        """
        self.check_size(len(data))
        safe = _UNSAFE.sub("_", filename).strip("._") or "file"
        path = self.directory / f"{uuid.uuid4().hex[:8]}-{safe[-80:]}"
        path.write_bytes(data)
        self._files.append(path)
        self._evict()
        guessed = mime_type or mimetypes.guess_type(filename)[0]
        return Attachment(filename=filename, path=path, mime_type=guessed, size=len(data))

    def _evict(self) -> None:
        sizes = {path: path.stat().st_size for path in self._files if path.exists()}
        self._files = [path for path in self._files if path in sizes]
        total = sum(sizes.values())
        while total > self.max_total_bytes and len(self._files) > 1:
            oldest = self._files.pop(0)
            total -= sizes[oldest]
            oldest.unlink(missing_ok=True)

    async def download(
        self,
        client: httpx2.AsyncClient,
        url: str,
        filename: str,
        *,
        headers: Mapping[str, str] | None = None,
        size: int | None = None,
        mime_type: str | None = None,
    ) -> Attachment:
        """Download ``url`` (stopping once it exceeds the size limit).

        Failures become an attachment with a note instead of an error: the message still
        reaches the agent.
        """
        try:
            self.check_size(size)
            data = bytearray()
            async with client.stream("GET", url, headers=dict(headers or {})) as response:
                response.raise_for_status()
                async for chunk in response.aiter_bytes():
                    data.extend(chunk)
                    self.check_size(len(data))
            return self.add(filename, bytes(data), mime_type)
        except TooLargeError as e:
            return Attachment(filename=filename, path=None, size=size, note=f"too large ({e})")
        except Exception:
            logger.warning("Download failed", filename=filename, exc_info=True)
            return Attachment(filename=filename, path=None, note="download failed")
