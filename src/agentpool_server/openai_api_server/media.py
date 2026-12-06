"""Images and files of a request, as prompt content of the agent (both endpoints).

Clients send them as URLs or inline: an image as a ``data:`` URL, a file as base64 or as a
``data:`` URL (what OpenAI's docs show). Inline content becomes ``BinaryContent``: model
providers can't fetch a ``data:`` URL.
"""

import base64
import binascii
import mimetypes

from pydantic_ai import BinaryContent, DocumentUrl, ImageUrl


PDF_MAGIC = b"%PDF-"


class MediaError(ValueError):
    """An image or file of the request can't be used."""


def _from_data_url(url: str, what: str) -> BinaryContent:
    try:
        return BinaryContent.from_data_uri(url)
    except (ValueError, binascii.Error) as e:
        msg = f"{what} data URL must be base64-encoded (data:<media type>;base64,<data>)"
        raise MediaError(msg) from e


def image_content(url: str, detail: str | None = None) -> ImageUrl | BinaryContent:
    """An image of the prompt: ``url`` is a web URL or a ``data:`` URL.

    Raises:
        MediaError: A ``data:`` URL that is no base64-encoded image
    """
    metadata = {"detail": detail} if detail else None
    if not url.startswith("data:"):
        return ImageUrl(url=url, vendor_metadata=metadata)
    content = _from_data_url(url, "An image")
    if not content.is_image:
        msg = f"An image data URL holds {content.media_type}, not an image"
        raise MediaError(msg)
    return BinaryContent(content.data, media_type=content.media_type, vendor_metadata=metadata)


def _media_type(data: bytes, filename: str | None) -> str:
    """The media type of a file sent without one: from its name, else from its bytes."""
    if filename and (guessed := mimetypes.guess_type(filename)[0]):
        return guessed
    if data.startswith(PDF_MAGIC):
        return "application/pdf"
    try:
        data.decode()
    except UnicodeDecodeError:
        return "application/octet-stream"
    return "text/plain"


def file_content(file_data: str, filename: str | None = None) -> BinaryContent:
    """A file of the prompt, sent inline: a ``data:`` URL or plain base64.

    Raises:
        MediaError: Neither a base64 ``data:`` URL nor base64
    """
    if file_data.startswith("data:"):
        return _from_data_url(file_data, "A file")
    try:
        data = base64.b64decode(file_data, validate=True)
    except binascii.Error as e:
        msg = "A file's data must be base64 or a base64 data URL"
        raise MediaError(msg) from e
    return BinaryContent(data, media_type=_media_type(data, filename))


def file_url_content(url: str) -> DocumentUrl | BinaryContent:
    """A file of the prompt, by URL (a ``data:`` URL is inline content).

    Raises:
        MediaError: A ``data:`` URL that is not base64-encoded
    """
    if url.startswith("data:"):
        return _from_data_url(url, "A file")
    return DocumentUrl(url=url)
