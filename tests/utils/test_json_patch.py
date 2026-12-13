"""JSON Patch (RFC 6902)."""

from typing import Any

import pytest

from agentpool.utils.json_patch import JsonPatchError, apply_patch


@pytest.mark.parametrize(
    ("document", "patch", "expected"),
    [
        ({"a": 1}, [{"op": "add", "path": "/b", "value": [1]}], {"a": 1, "b": [1]}),
        ([1, 3], [{"op": "add", "path": "/1", "value": 2}], [1, 2, 3]),
        ([1], [{"op": "add", "path": "/-", "value": 2}], [1, 2]),
        ({"a": 1}, [{"op": "add", "path": "", "value": "x"}], "x"),
        ({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}], {"b": 2}),
        ([1, 2], [{"op": "remove", "path": "/0"}], [2]),
        ({"a": [1]}, [{"op": "replace", "path": "/a/0", "value": None}], {"a": [None]}),
        ({"a": {"b": 1}}, [{"op": "move", "from": "/a/b", "path": "/c"}], {"a": {}, "c": 1}),
        ({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}], {"a": [1], "b": [1]}),
        ({"a/b": 1, "m~n": 2}, [{"op": "remove", "path": "/a~1b"}], {"m~n": 2}),
        ({"m~n": 2}, [{"op": "replace", "path": "/m~0n", "value": 3}], {"m~n": 3}),
        ({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}], {"a": 1}),
    ],
)
def test_apply(document: Any, patch: list[dict[str, Any]], expected: Any) -> None:
    assert apply_patch(document, patch) == expected


@pytest.mark.parametrize(
    "operation",
    [
        {"op": "remove", "path": "/nope"},
        {"op": "replace", "path": "/nope", "value": 1},
        {"op": "add", "path": "/list/5", "value": 1},
        {"op": "add", "path": "/list/01", "value": 1},
        {"op": "add", "path": "/a/b", "value": 1},
        {"op": "add", "path": "a", "value": 1},
        {"op": "add", "path": "/b"},
        {"op": "test", "path": "/a", "value": True},
        {"op": "move", "from": "/list", "path": "/list/0"},
        {"op": "frobnicate", "path": "/a"},
    ],
)
def test_a_patch_applies_as_a_whole_or_not_at_all(operation: dict[str, Any]) -> None:
    document = {"a": 1, "list": [1]}
    with pytest.raises(JsonPatchError):
        apply_patch(document, [{"op": "replace", "path": "/a", "value": 9}, operation])
    assert document == {"a": 1, "list": [1]}
