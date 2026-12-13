"""JSON Patch (RFC 6902): amend a JSON document with a list of operations.

Used where a protocol sends changes of a value instead of the value (AG-UI state and
activities).
"""

from copy import deepcopy
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class JsonPatchError(ValueError):
    """A patch that doesn't apply to its document."""


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """``document`` with ``patch`` applied; ``document`` itself is left as it was.

    Atomic: either every operation applies, or none does.

    Args:
        document: The JSON value to amend
        patch: The operations (``op``, ``path``, and ``value`` or ``from``), in order

    Raises:
        JsonPatchError: An operation doesn't apply (a missing path, a failed ``test``)
    """
    result = deepcopy(document)
    for operation in patch:
        result = _apply(result, operation)
    return result


def _apply(document: Any, operation: Mapping[str, Any]) -> Any:  # noqa: PLR0911
    op = operation.get("op")
    path = _tokens(operation.get("path"))
    match op:
        case "add":
            return _add(document, path, deepcopy(_value(operation)))
        case "remove":
            return _remove(document, path)
        case "replace":
            _get(document, path)  # It must exist
            if not path:
                return deepcopy(_value(operation))
            parent = _get(document, path[:-1])
            if isinstance(parent, list):
                parent[_index(parent, path[-1])] = deepcopy(_value(operation))
            else:
                parent[path[-1]] = deepcopy(_value(operation))
            return document
        case "move":
            source = _tokens(operation.get("from"))
            if path[: len(source)] == source and len(path) > len(source):
                msg = "Cannot move a value into itself"
                raise JsonPatchError(msg)
            value = _get(document, source)
            return _add(_remove(document, source), path, value)
        case "copy":
            return _add(document, path, deepcopy(_get(document, _tokens(operation.get("from")))))
        case "test":
            if not _equal(_get(document, path), _value(operation)):
                msg = f"Test failed at {operation.get('path')!r}"
                raise JsonPatchError(msg)
            return document
        case _:
            msg = f"Unknown operation {op!r}"
            raise JsonPatchError(msg)


def _value(operation: Mapping[str, Any]) -> Any:
    if "value" not in operation:
        msg = f"Operation {operation.get('op')!r} has no value"
        raise JsonPatchError(msg)
    return operation["value"]


def _tokens(pointer: Any) -> list[str]:
    """The reference tokens of a JSON Pointer (RFC 6901)."""
    if pointer == "":
        return []
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        msg = f"Invalid JSON pointer {pointer!r}"
        raise JsonPatchError(msg)
    return [t.replace("~1", "/").replace("~0", "~") for t in pointer[1:].split("/")]


def _index(array: list[Any], token: str, *, end: bool = False) -> int:
    """The index ``token`` names in ``array`` (with ``end``: also the one after its last)."""
    if end and token == "-":
        return len(array)
    if not (token.isascii() and token.isdigit()) or (len(token) > 1 and token[0] == "0"):
        msg = f"Invalid array index {token!r}"
        raise JsonPatchError(msg)
    index = int(token)
    if index >= len(array) + end:
        msg = f"Array index {index} out of range"
        raise JsonPatchError(msg)
    return index


def _get(document: Any, path: Sequence[str]) -> Any:
    current = document
    for token in path:
        match current:
            case dict():
                if token not in current:
                    msg = f"No member {token!r}"
                    raise JsonPatchError(msg)
                current = current[token]
            case list():
                current = current[_index(current, token)]
            case _:
                msg = f"Cannot look up {token!r} in a {type(current).__name__}"
                raise JsonPatchError(msg)
    return current


def _add(document: Any, path: Sequence[str], value: Any) -> Any:
    if not path:
        return value
    match _get(document, path[:-1]):
        case dict() as parent:
            parent[path[-1]] = value
        case list() as parent:
            parent.insert(_index(parent, path[-1], end=True), value)
        case parent:
            msg = f"Cannot add to a {type(parent).__name__}"
            raise JsonPatchError(msg)
    return document


def _remove(document: Any, path: Sequence[str]) -> Any:
    _get(document, path)  # It must exist
    if not path:
        return None
    parent = _get(document, path[:-1])
    if isinstance(parent, list):
        del parent[_index(parent, path[-1])]
    else:
        del parent[path[-1]]
    return document


def _equal(a: Any, b: Any) -> bool:
    """JSON equality: ``1`` equals ``1.0``, but not ``true``."""
    match a, b:
        case dict(), dict():
            return a.keys() == b.keys() and all(_equal(a[key], b[key]) for key in a)
        case list(), list():
            return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b, strict=True))
        case _:
            return isinstance(a, bool) == isinstance(b, bool) and a == b
