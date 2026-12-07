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


if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic_ai import UserContent
    from upathtools import JoinablePathLike

    from agentpool.common_types import PromptCompatible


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


async def convert_prompts(prompts: Sequence[PromptCompatible]) -> list[UserContent]:
    """Convert prompts to pydantic-ai UserContent format.

    Handles:
    - PathReference -> Repo map / file outline context
    - pydantic-ai UserContent (incl. str) -> pass through
    - BaseModel -> JSON string
    - UPath/PathLike -> Auto-detect and convert to appropriate Content
    """
    result: list[UserContent] = []
    for p in prompts:
        match p:
            case PathReference(path=path, fs=fs, display_name=display_name):
                from agentpool.repomap import get_resource_context

                # Add display link if available
                if display_name:
                    result.append(display_name)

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
