"""What clients read through ``resource*`` requests: files of this machine, and content of edits.

Clients browse directories to pick one for a session, and open the files of a session. Files
outside the directories of the server and its sessions are refused, which keeps a client from
wandering off. It is no barrier against a hostile one: who may talk to the server may have an
agent read (and do) anything the agent can.
"""

import base64
from collections import OrderedDict
import mimetypes
from pathlib import Path
import stat
from typing import TYPE_CHECKING
from urllib.parse import quote

import anyio
import anyio.to_thread

from agentpool.utils.time_utils import ms_to_datetime
from agentpool_server.ahp_server.models import (
    DirectoryEntry,
    ResourceListResult,
    ResourceReadResult,
    ResourceResolveResult,
)
from agentpool_server.ahp_server.wire import (
    InvalidParamsError,
    NotFoundError,
    PermissionDeniedError,
    file_path,
    file_uri,
    timestamp,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    from agentpool_server.ahp_server.models import (
        ResourceListParams,
        ResourceReadParams,
        ResourceResolveParams,
    )


CONTENT_SCHEME = "agentpool-content"
"""Scheme of the URIs of content that is no file (any more)."""

MAX_CONTENT = 32 * 2**20
"""Bytes of such content kept; the oldest goes first."""

MAX_READ = 64 * 2**20
"""Bytes of a file that are read at once."""


class ContentStore:
    """Files as they were before and after an edit, for clients to show the difference."""

    def __init__(self, max_size: int = MAX_CONTENT) -> None:
        """Keep up to ``max_size`` bytes."""
        self._items: OrderedDict[str, bytes] = OrderedDict()
        self._size = 0
        self._max_size = max_size

    def add(self, key: str, path: str, text: str) -> str:
        """Keep the content of a file, and return its URI (which ends with the file's name)."""
        name = quote(Path(path).name, safe="")
        uri = f"{CONTENT_SCHEME}:/{quote(key)}/{name}"
        self._size -= len(self._items.pop(uri, b""))
        self._items[uri] = data = text.encode()
        self._size += len(data)
        while self._size > self._max_size and len(self._items) > 1:
            _, dropped = self._items.popitem(last=False)
            self._size -= len(dropped)
        return uri

    def get(self, uri: str) -> bytes | None:
        """Content by its URI."""
        return self._items.get(uri)


def _is_within(path: Path, roots: Collection[Path]) -> bool:
    return any(path.is_relative_to(root) for root in roots)


class Resources:
    """Answers the ``resource*`` requests."""

    def __init__(self, contents: ContentStore, directories: Callable[[], Collection[str]]) -> None:
        """Serve ``contents``, and the files in the directories (of the server, its sessions)."""
        self.contents = contents
        self._directories = directories

    async def _resolve(self, uri: str, *, browsing: bool = False) -> Path:
        """The real path of a file URI, links followed.

        ``browsing`` for a directory to work in also allows the user's home directory, and
        the directories above an allowed one.

        Raises:
            NotFoundError: It doesn't exist
            PermissionDeniedError: It is somewhere else
        """
        try:
            path = await anyio.to_thread.run_sync(lambda: file_path(uri).resolve(strict=True))
            directories = [*self._directories(), *([str(Path.home())] if browsing else [])]
            roots = await anyio.to_thread.run_sync(lambda: [Path(d).resolve() for d in directories])
        except (FileNotFoundError, NotADirectoryError) as e:
            raise NotFoundError(f"Not found: {uri}") from e
        except (OSError, RuntimeError) as e:
            raise PermissionDeniedError(f"Not accessible: {uri}") from e
        above = browsing and any(root.is_relative_to(path) for root in roots)
        if not above and not _is_within(path, roots):
            raise PermissionDeniedError(f"Outside the directories of the server: {uri}")
        return path

    async def entries(self, params: ResourceListParams) -> ResourceListResult:
        """What is in a directory, directories first."""
        path = await self._resolve(params.uri, browsing=True)

        def found() -> list[DirectoryEntry]:
            entries = [
                DirectoryEntry(name=item.name, type="directory" if item.is_dir() else "file")
                for item in path.iterdir()
            ]
            return sorted(entries, key=lambda e: (e.type, e.name.lower()))

        try:
            return ResourceListResult(entries=await anyio.to_thread.run_sync(found))
        except NotADirectoryError as e:
            raise InvalidParamsError(f"Not a directory: {params.uri}") from e
        except OSError as e:
            raise PermissionDeniedError(f"Not accessible: {params.uri}") from e

    async def resolve(self, params: ResourceResolveParams) -> ResourceResolveResult:
        """What is at a URI (``stat``), and its URI without links."""
        if (content := self.contents.get(params.uri)) is not None:
            return ResourceResolveResult(uri=params.uri, type="file", size=len(content))
        path = await self._resolve(params.uri, browsing=True)
        info = await anyio.Path(path).stat()
        is_directory = stat.S_ISDIR(info.st_mode)
        return ResourceResolveResult(
            uri=file_uri(path),
            type="directory" if is_directory else "file",
            mtime=timestamp(ms_to_datetime(info.st_mtime_ns // 1_000_000)),
            size=None if is_directory else info.st_size,
            content_type=None if is_directory else mimetypes.guess_type(path.name)[0],
        )

    async def read_file(self, uri: str) -> tuple[Path, bytes]:
        """A file the client may read, with its real path."""
        path = await self._resolve(uri)
        try:
            size = (await anyio.Path(path).stat()).st_size
            if size > MAX_READ:
                raise InvalidParamsError(f"Too large to read ({size} bytes): {uri}")
            return path, await anyio.Path(path).read_bytes()
        except IsADirectoryError as e:
            raise InvalidParamsError(f"A directory: {uri}") from e
        except OSError as e:
            raise PermissionDeniedError(f"Not accessible: {uri}") from e

    async def read(self, params: ResourceReadParams) -> ResourceReadResult:
        """The content at a URI, as text if it is text."""
        if (data := self.contents.get(params.uri)) is not None:
            name = params.uri.rpartition("/")[2]
        elif params.uri.startswith(f"{CONTENT_SCHEME}:"):
            raise NotFoundError(f"Not kept any more: {params.uri}")
        else:
            path, data = await self.read_file(params.uri)
            name = path.name
        content_type = mimetypes.guess_type(name)[0]
        if params.encoding != "base64":
            try:
                text = data.decode()
            except UnicodeDecodeError:
                pass
            else:
                return ResourceReadResult(data=text, encoding="utf-8", content_type=content_type)
        encoded = base64.b64encode(data).decode()
        return ResourceReadResult(data=encoded, encoding="base64", content_type=content_type)
