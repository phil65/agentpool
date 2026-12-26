"""Prompt conversion to pydantic-ai UserContent."""

import os
from pathlib import Path
from typing import TYPE_CHECKING

from pathlib_abc import JoinablePath
from pydantic import BaseModel
from pydantic_ai import (
    AudioUrl,
    BinaryContent,
    BinaryImage,
    CachePoint,
    DocumentUrl,
    ImageUrl,
    StructuredContent,
    TextContent,
    UploadedFile,
    VideoUrl,
)
from upathtools import read_path, to_upath

from agentpool.common_types import PathReference
from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic_ai import UserContent
    from upathtools import JoinablePathLike

    from agentpool.common_types import PromptCompatible


logger = get_logger(__name__)

MEDIA_TYPES = ("image/", "audio/", "video/")


async def _convert_path(path: JoinablePathLike) -> UserContent:
    from agentpool.mime_utils import guess_type

    path_obj = to_upath(path)
    mime_type = guess_type(str(path_obj))
    is_http = path_obj.protocol in {"http", "https"}

    match mime_type:
        case "application/pdf":
            return (
                DocumentUrl(url=str(path_obj))
                if is_http
                else BinaryContent(
                    data=await read_path(path_obj, mode="rb"),
                    media_type="application/pdf",
                )
            )
        case str() if mime_type.startswith("image/"):
            return (
                ImageUrl(url=str(path_obj))
                if is_http
                else BinaryImage(
                    data=await read_path(path_obj, mode="rb"),
                    media_type=mime_type,
                )
            )
        case str() if mime_type.startswith("audio/"):
            return (
                AudioUrl(url=str(path_obj))
                if is_http
                else BinaryContent(
                    data=await read_path(path_obj, mode="rb"),
                    media_type=mime_type,
                )
            )
        case str() if mime_type.startswith("video/"):
            return (
                VideoUrl(url=str(path_obj))
                if is_http
                else BinaryContent(
                    data=await read_path(path_obj, mode="rb"),
                    media_type=mime_type,
                )
            )
        case _:
            return await read_path(path_obj)


def _media_type(reference: PathReference) -> str | None:
    """The type of a file that models take as it is (None: any other file)."""
    from agentpool.mime_utils import guess_type

    mime_type = reference.mime_type
    if not mime_type or mime_type.endswith("/*"):
        mime_type = guess_type(reference.path) or ""
    if mime_type.endswith("+xml"):  # SVG: text
        return None
    is_media = mime_type == "application/pdf" or mime_type.startswith(MEDIA_TYPES)
    return mime_type if is_media else None


async def _read_media(reference: PathReference) -> BinaryContent | None:
    """A referenced image, audio, video or PDF file (None: another one, or unreadable)."""
    from agentpool.repomap.context import read_file

    if (media_type := _media_type(reference)) is None:
        return None
    try:
        data = await read_file(Path(reference.path), reference.fs)
    except Exception as e:  # noqa: BLE001 (each kind of filesystem has its own errors)
        logger.warning("Failed to read a file", path=reference.path, error=str(e))
        return None
    content_type = BinaryImage if media_type.startswith("image/") else BinaryContent
    return content_type(data=data, media_type=media_type)


async def convert_prompts(prompts: Sequence[PromptCompatible]) -> list[UserContent]:
    """Convert prompts to pydantic-ai UserContent format.

    Handles:
    - PathReference -> Image, audio, video and PDF content, else repo map / file outline context
    - pydantic-ai UserContent (incl. str) -> pass through
    - BaseModel -> JSON string
    - UPath/PathLike -> Auto-detect and convert to appropriate Content
    """
    result: list[UserContent] = []
    for p in prompts:
        match p:
            case PathReference(path=path, fs=fs, display_name=display_name) as reference:
                from agentpool.repomap import get_resource_context

                # Add display link if available
                if display_name:
                    result.append(display_name)

                if (media := await _read_media(reference)) is not None:
                    result.append(media)
                    continue

                # Generate context (repo map / file outline)
                context = await get_resource_context(Path(path), fs=fs, max_files_to_read=50)
                if context:
                    uri = f"file://{path}"
                    result.append(f'\n<context ref="{uri}">\n{context}\n</context>')
                elif not display_name:
                    # No context generated and no display name - use path as fallback
                    result.append(path)

            case (
                str()
                | TextContent()
                | StructuredContent()
                | ImageUrl()
                | AudioUrl()
                | DocumentUrl()
                | VideoUrl()
                | BinaryContent()
                | BinaryImage()
                | UploadedFile()
                | CachePoint()
            ):
                result.append(p)

            case BaseModel():
                result.append(p.model_dump_json())

            case _ if isinstance(p, os.PathLike | JoinablePath) or hasattr(p, "__vfspath__"):
                result.append(await _convert_path(p))

            case _:
                result.append(str(p))
    return result
