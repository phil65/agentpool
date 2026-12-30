"""AHP messages: actions and results to and from JSON, errors, version negotiation, URIs."""

import base64
from datetime import UTC
from pathlib import Path
import posixpath
import re
from typing import TYPE_CHECKING, Any, TypeAliasType, get_args
from urllib.parse import quote, unquote, urlsplit

from pydantic import BaseModel, ValidationError

from agentpool.utils.json_numbers import integral_numbers
from agentpool.utils.time_utils import get_now
from agentpool_server.ahp_server import models
from agentpool_server.ahp_server._spec import SUPPORTED_VERSIONS
from agentpool_server.ahp_server.models import (
    ChatToolCallApprovedAction,
    ChatToolCallDeniedAction,
)


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from datetime import datetime


ROOT = "ahp-root://"
"""The root channel."""

type Json = dict[str, Any]


# --- errors --------------------------------------------------------------------------------


class AhpError(Exception):
    """A request fails with this JSON-RPC error."""

    code = -32603
    """JSON-RPC's internal error."""

    def __init__(self, message: str, data: Json | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.data = data


class InvalidRequestError(AhpError):
    """The message is not a request the connection can take now."""

    code = -32600


class MethodNotFoundError(AhpError):
    """The server has no such method."""

    code = -32601


class InvalidParamsError(AhpError):
    """The parameters don't fit the method."""

    code = -32602


class SessionNotFoundError(AhpError):
    """No session has this URI."""

    code = -32001


class ProviderNotFoundError(AhpError):
    """No agent has this provider ID."""

    code = -32002


class SessionExistsError(AhpError):
    """The URI for a new session is taken."""

    code = -32003


class UnsupportedVersionError(AhpError):
    """None of the client's protocol versions is supported."""

    code = -32005


class NotFoundError(AhpError):
    """No resource or channel has this URI."""

    code = -32008


class PermissionDeniedError(AhpError):
    """The client may not access the resource."""

    code = -32009


# --- versions ------------------------------------------------------------------------------

type Version = tuple[int, int, int]

_VERSION = re.compile(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)")


def parse_version(version: str) -> Version:
    """A ``MAJOR.MINOR.PATCH`` version as numbers, to compare.

    Raises:
        InvalidParamsError: It has another form (also with a prerelease or build part)
    """
    if (match := _VERSION.fullmatch(version)) is None:
        raise InvalidParamsError(f"Invalid protocol version: {version!r}")
    major, minor, patch = match.groups()
    return int(major), int(minor), int(patch)


def _compatible(version: Version, baseline: Version) -> bool:
    """Whether ``version`` is ``^baseline``."""
    fixed = 1 if baseline[0] else 2 if baseline[1] else 3
    return version[:fixed] == baseline[:fixed] and version >= baseline


def negotiate(offered: Sequence[str]) -> str:
    """The highest of the client's versions that is compatible with a supported one.

    Raises:
        UnsupportedVersionError: There is none
        InvalidParamsError: One isn't a version
    """
    baselines = [parse_version(version) for version in SUPPORTED_VERSIONS]
    parsed = {parse_version(version): version for version in offered}
    fitting = [v for v in parsed if any(_compatible(v, baseline) for baseline in baselines)]
    if not fitting:
        supported = list(SUPPORTED_VERSIONS)
        msg = f"Unsupported protocol versions {list(offered)} (supported: {supported})"
        raise UnsupportedVersionError(msg, {"supportedVersions": supported})
    return parsed[max(fitting)]


# --- JSON ----------------------------------------------------------------------------------


def dump(model: BaseModel) -> Json:
    """A model as JSON, without its unset fields."""
    dumped: Json = integral_numbers(model.model_dump(mode="json", by_alias=True, exclude_none=True))
    return dumped


def parse_params[M: BaseModel](model: type[M], params: object) -> M:
    """The parameters of a request or notification.

    Raises:
        InvalidParamsError: They don't fit
    """
    try:
        return model.model_validate(params)
    except ValidationError as e:
        raise InvalidParamsError(_problem(e)) from e


def _problem(error: ValidationError) -> str:
    first = error.errors(include_url=False)[0]
    where = ".".join(str(part) for part in first["loc"])
    return f"{where}: {first['msg']}" if where else first["msg"]


def _members(union: Any) -> Iterator[type[BaseModel]]:
    """The classes of a (nested) union type."""
    if isinstance(union, TypeAliasType):
        yield from _members(union.__value__)
    elif isinstance(union, type) and issubclass(union, BaseModel):
        yield union
    else:
        for member in get_args(union):
            yield from _members(member)


ACTIONS: dict[str, type[BaseModel]] = {
    cls.model_fields["type"].default: cls for cls in _members(models.StateAction)
}
"""The class of each action type (two have the type of a confirmation, see below)."""


def parse_action(data: object) -> BaseModel:
    """An action from its JSON.

    By its type, not as the union: that would try every one of some 100 classes.

    Raises:
        InvalidParamsError: Its type is unknown, or its fields don't fit
    """
    match data:
        case {"type": "chat/toolCallConfirmed", "approved": True}:
            return parse_params(ChatToolCallApprovedAction, data)
        case {"type": "chat/toolCallConfirmed", "approved": False}:
            return parse_params(ChatToolCallDeniedAction, data)
        case {"type": str(kind)} if kind != "chat/toolCallConfirmed" and kind in ACTIONS:
            return parse_params(ACTIONS[kind], data)
        case {"type": str(kind)}:
            raise InvalidParamsError(f"Invalid or unknown action {kind!r}")
        case _:
            raise InvalidParamsError("Not an action")


# --- times ---------------------------------------------------------------------------------


def timestamp(time: datetime | None = None) -> str:
    """A time (default: now) as JavaScript writes it: UTC, with milliseconds and ``Z``."""
    text = (time or get_now()).astimezone(UTC).isoformat(timespec="milliseconds")
    return text.replace("+00:00", "Z")


# --- URIs ----------------------------------------------------------------------------------


def normalize_uri(uri: str) -> str:
    """A channel URI as the server writes it.

    VS Code re-serializes the URIs it gets, which adds or drops an empty authority:
    ``ahp-root:`` is ``ahp-root://``, ``coder:///id`` is ``coder:/id``.
    """
    scheme, separator, rest = uri.partition(":")
    if not separator:
        return uri
    if scheme == "ahp-root":
        return ROOT
    return f"{scheme}:{rest[2:]}" if rest.startswith("///") else uri


def default_chat_uri(session: str) -> str:
    """The URI of a session's default chat.

    VS Code never asks for it but derives it from the session's, in this way.
    """
    encoded = base64.urlsafe_b64encode(session.encode()).decode().rstrip("=")
    return f"ahp-chat://default/{encoded}"


def file_uri(path: str | Path) -> str:
    """The ``file:`` URI of an absolute path."""
    return Path(path).as_uri()


def tool_file_uri(path: str, directory: str) -> str:
    """The ``file:`` URI of a path a tool names, which may be relative to its directory.

    By the path's own form, not this system's: tools can run on another machine.
    """
    if not re.match(r"[/\\]|[A-Za-z]:[/\\]", path):
        path = f"{directory}/{path}"
    if re.match(r"\\|[A-Za-z]:[/\\]", path):  # Windows; "\\host\share" names a host
        path = path.replace("\\", "/")
    path = quote(posixpath.normpath(path), safe="/:")
    if path.startswith("//"):
        return f"file:{path}"
    return f"file://{path}" if path.startswith("/") else f"file:///{path}"


def content_uri(channel: str, *parts: str) -> str:
    """The URI of content that belongs to a channel (for ``resourceRead``)."""
    return "/".join((channel, *(quote(part, safe="") for part in parts)))


def file_path(uri: str) -> Path:
    """The path of a ``file:`` URI.

    Raises:
        InvalidParamsError: It is no ``file:`` URI of this machine
    """
    parts = urlsplit(uri)
    if parts.scheme != "file" or parts.netloc not in {"", "localhost"} or not parts.path:
        raise InvalidParamsError(f"Not a file on this host: {uri!r}")
    path = unquote(parts.path)
    if "\0" in path:
        raise InvalidParamsError(f"Not a file on this host: {uri!r}")
    # A Windows path has its drive after the slash: /C:/work
    return Path(path[1:] if re.match(r"/[A-Za-z]:", path) else path)
