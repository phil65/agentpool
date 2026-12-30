"""The reducers against the spec's own test cases (``scripts/generate_ahp_models.py``)."""

import json
from pathlib import Path
from typing import Any

import pytest

from agentpool_server.ahp_server.models import ChatState, RootState, SessionState
from agentpool_server.ahp_server.reducers import reduce_chat, reduce_root, reduce_session
from agentpool_server.ahp_server.wire import InvalidParamsError, dump, parse_action


FIXTURES = Path(__file__).parents[2] / "fixtures" / "ahp" / "reducers.json"
CASES: dict[str, dict[str, Any]] = json.loads(FIXTURES.read_text(encoding="utf-8"))

CLIENT_ONLY = {
    "103-delta-skips-parts-without-id",
    "283-chat-backgroundworkset-keeps-unknown-kind",
    "284-chat-backgroundworkremoved-removes-unknown-kind",
}
"""Cases whose state has parts of a later version. Only a client can get such a state (from a
newer host); the host makes its own."""


def without_nulls(value: Any) -> Any:
    """The cases write a field without value as ``null``; it is the same as leaving it out."""
    match value:
        case dict():
            return {k: without_nulls(v) for k, v in value.items() if v is not None}
        case list():
            return [without_nulls(item) for item in value]
        case _:
            return value


@pytest.mark.parametrize("name", sorted(CASES.keys() - CLIENT_ONLY))
def test_spec_case(name: str):
    case = CASES[name]
    actions = []
    for data in case["actions"]:
        try:
            actions.append(parse_action(data))
        except InvalidParamsError:  # Of a later version: changes nothing
            assert "unknown" in case["description"].lower(), data
    initial = without_nulls(case["initial"])
    match case["reducer"]:
        case "root":
            root = RootState.model_validate(initial)
            for action in actions:
                root = reduce_root(root, action)
            result = dump(root)
        case "session":
            session = SessionState.model_validate(initial)
            for action in actions:
                session = reduce_session(session, action)
            result = dump(session)
        case "chat":
            chat = ChatState.model_validate(initial)
            for action in actions:
                chat = reduce_chat(chat, action)
            result = dump(chat)
        case other:
            pytest.fail(f"No reducer for {other}")
    assert result == without_nulls(case["expected"])
