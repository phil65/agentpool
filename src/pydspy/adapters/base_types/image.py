from __future__ import annotations

import base64
from functools import lru_cache
import io
import mimetypes
import os
from typing import Any
from urllib.parse import urlparse
import warnings

import httpx
import pydantic
from upath import UPath

from pydspy.adapters.base_types.base_type import Type


try:
    from PIL import Image as PILImage

    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


class Image(Type):
    """Image type."""

    url: str

    model_config = pydantic.ConfigDict(
        frozen=True,
        str_strip_whitespace=True,
        validate_assignment=True,
        extra="forbid",
    )

    def __init__(self, url: Any = None, *, download: bool = False, **data):
        """Create an Image.

        Parameters
        ----------
        url:
            The image source. Supported values include

            - ``str``: HTTP(S)/GS URL or local file path
            - ``bytes``: raw image bytes
            - ``PIL.Image.Image``: a PIL image instance
            - ``dict`` with a single ``{"url": value}`` entry (legacy form)
            - already encoded data URI

        download:
            Whether remote URLs should be downloaded to infer their MIME type.

        data:
            Additional data to be included in the image.

        kwargs:
            Additional keyword arguments are passed to `pydantic.BaseModel`.

        """
        if url is not None and "url" not in data:
            # Support a positional argument while allowing ``url=`` in **data.
            if isinstance(url, dict) and set(url.keys()) == {"url"}:
                # Legacy dict form from previous model validator.
                data["url"] = url["url"]
            else:
                # ``url`` may be a string, bytes, or a PIL image.
                data["url"] = url

        if "url" in data:
            # Normalize any accepted input into a base64 data URI or plain URL.
            data["url"] = encode_image(data["url"], download_images=download)

        # Delegate the rest of initialization to pydantic's BaseModel.
        super().__init__(**data)

    @lru_cache(maxsize=32)
    def format(self) -> list[dict[str, Any]] | str:
        try:
            image_url = encode_image(self.url)
        except Exception as e:  # noqa: BLE001
            msg = f"Failed to format image for DSPy: {e}"
            raise ValueError(msg)  # noqa: B904
        return [{"type": "image_url", "image_url": {"url": image_url}}]

    @classmethod
    def from_url(cls, url: str, download: bool = False):
        warnings.warn(
            "Image.from_url is deprecated; use Image(url) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return cls(url, download=download)

    def __str__(self):
        return self.serialize_model()

    def __repr__(self):
        if "base64" in self.url:
            len_base64 = len(self.url.split("base64,")[1])
            image_type = self.url.split(";")[0].split("/")[-1]
            return (
                f"Image(url=data:image/{image_type};base64,"
                f"<IMAGE_BASE_64_ENCODED({len_base64!s})>)"
            )
        return f"Image(url='{self.url}')"


def is_url(string: str) -> bool:
    """Check if a string is a valid URL."""
    try:
        result = urlparse(string)
        return all([result.scheme in ("http", "https", "gs"), result.netloc])
    except ValueError:
        return False


def encode_image(  # noqa: PLR0911
    image: str | bytes | PILImage.Image | dict, download_images: bool = False
) -> str:
    """Encode an image or file to a base64 data URI.

    Args:
        image: The image / file to encode. Can be a PIL Image, path, URL, or data URI.
        download_images: Whether to download images from URLs.

    Returns:
        str: The data URI of the file or the URL if download_images is False.

    Raises:
        ValueError: If the file type is not supported.
    """
    from upath import UPath

    if isinstance(image, dict) and "url" in image:
        # NOTE: Not doing other validation for now
        return image["url"]
    if isinstance(image, str):
        if image.startswith("data:"):
            # Already a data URI
            return image
        if UPath(image).is_file():
            return _encode_image_from_file(image)
        if is_url(image):
            # URL
            if download_images:
                return _encode_image_from_url(image)

            return image  # Return the URL as is
        # Unsupported string format
        msg = (
            f"Unrecognized file string: {image}; If this file type should be"
            " supported, please open an issue."
        )
        raise ValueError(msg)
    if PIL_AVAILABLE and isinstance(image, PILImage.Image):
        # PIL Image
        return _encode_pil_image(image)
    if isinstance(image, bytes):
        # Raw bytes
        if not PIL_AVAILABLE:
            msg = "Pillow is required to process image bytes."
            raise ImportError(msg)
        img = PILImage.open(io.BytesIO(image))
        return _encode_pil_image(img)
    if isinstance(image, Image):
        return image.url
    print(f"Unsupported image type: {type(image)}")
    msg = f"Unsupported image type: {type(image)}"
    raise ValueError(msg)


def _encode_image_from_file(file_path: str) -> str:
    """Encode a file from a file path to a base64 data URI."""
    with UPath(file_path).open("rb") as file:
        file_data = file.read()

    # Use mimetypes to guess directly from the file path
    mime_type, _ = mimetypes.guess_type(file_path)
    if mime_type is None:
        msg = f"Could not determine MIME type for file: {file_path}"
        raise ValueError(msg)

    encoded_data = base64.b64encode(file_data).decode("utf-8")
    return f"data:{mime_type};base64,{encoded_data}"


def _encode_image_from_url(image_url: str) -> str:
    """Encode a file from a URL to a base64 data URI."""
    response = httpx.get(image_url)
    response.raise_for_status()
    content_type = response.headers.get("Content-Type", "")

    # Use the content type from the response headers if available
    if content_type:
        mime_type = content_type
    else:
        # Try to guess MIME type from URL
        mime_type, _ = mimetypes.guess_type(image_url)
        if mime_type is None:
            msg = f"Could not determine MIME type for URL: {image_url}"
            raise ValueError(msg)

    encoded_data = base64.b64encode(response.content).decode("utf-8")
    return f"data:{mime_type};base64,{encoded_data}"


def _encode_pil_image(image: PILImage.Image) -> str:
    """Encode a PIL Image object to a base64 data URI."""
    buffered = io.BytesIO()
    file_format = image.format or "PNG"
    image.save(buffered, format=file_format)

    # Get the correct MIME type using the image format
    file_extension = file_format.lower()
    mime_type, _ = mimetypes.guess_type(f"file.{file_extension}")
    if mime_type is None:
        msg = f"Could not determine MIME type for image format: {file_format}"
        raise ValueError(msg)

    encoded_data = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded_data}"


def _get_file_extension(path_or_url: str) -> str:
    """Extract the file extension from a file path or URL."""
    extension = os.path.splitext(urlparse(path_or_url).path)[1].lstrip(".").lower()  # noqa: PTH122
    return extension or "png"  # Default to 'png' if no extension found


def is_image(obj) -> bool:
    """Check if the object is an image or a valid media file reference."""
    if PIL_AVAILABLE and isinstance(obj, PILImage.Image):
        return True
    return (
        (isinstance(obj, str) and obj.startswith("data:"))
        or UPath(obj).is_file()
        or is_url(obj)
    )
