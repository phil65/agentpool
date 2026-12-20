"""Writing small state files so that readers and crashes never see half a file."""

from typing import TYPE_CHECKING
import uuid


if TYPE_CHECKING:
    from upath import UPath


def atomic_write_text(path: UPath, text: str) -> None:
    """Write ``text`` to ``path`` through a temporary file that replaces it.

    Readers see the old content or the new one, never a truncated file (local file
    systems; other file systems replace as atomically as they can).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        temp.write_text(text, encoding="utf-8")
        temp.replace(path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
