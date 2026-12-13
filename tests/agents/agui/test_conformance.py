"""The AG-UI specification's conformance streams, consumed by our client."""

import json
from pathlib import Path
from typing import Any

import pytest

from agentpool.agents.agui_agent.errors import ProtocolError
from agentpool.agents.agui_agent.protocol import EventPipeline
from agentpool.agents.agui_agent.thread import Thread


STREAMS = Path(__file__).parents[2] / "fixtures" / "ag_ui" / "streams-1.0"

NOT_OURS = {
    # What the reference client does to its request for peers older than 1.0; we send 1.0
    "era-0-0-39-flattens-content",
    "era-0-0-47-upgrades-binary-content",
    "era-0-0-57-subagent-dropped-with-warning",
    "era-current-peer-keeps-modern-content",
    "era-pinned-peer-omits-protocol-version",
    # An admitted gap of the reference client: the specification wants the role stripped
    "unknown-enum-value-role-fatal",
}

FIXTURES = {
    path.stem: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted(STREAMS.glob("*.json"))
    if path.stem not in NOT_OURS
}


def _matches(expected: Any, actual: Any) -> bool:
    """Whether ``actual`` has what ``expected`` names (lists: the same length)."""
    match expected, actual:
        case dict(), dict():
            return all(k in actual and _matches(v, actual[k]) for k, v in expected.items())
        case list(), list():
            return len(expected) == len(actual) and all(
                _matches(e, a) for e, a in zip(expected, actual, strict=True)
            )
        case _:
            return bool(expected == actual)


@pytest.mark.parametrize("name", FIXTURES)
def test_stream(name: str) -> None:
    fixture = FIXTURES[name]
    expect = fixture["expect"]
    pipeline = EventPipeline()
    thread = Thread()
    if (given := fixture.get("input", {}).get("messages")) is not None:
        from agentpool.agents.agui_agent.thread import load_messages

        thread.messages = load_messages(given)
    if (state := fixture.get("input", {}).get("state")) is not None:
        thread.state = state
    delivered: list[Any] = []
    failure: ProtocolError | None = None
    try:
        for raw in fixture["stream"]:
            for event in pipeline.feed(json.dumps(raw)):
                thread.apply(event)
                delivered.append(event)
    except ProtocolError as e:
        failure = e
    assert (failure is not None) == (expect["outcome"] == "failed"), failure
    types = [event.type.value for event in delivered]
    if (wanted := expect.get("eventTypes")) is not None:
        assert types == wanted
    for absent in expect.get("eventTypesAbsent", []):
        assert absent not in types
    if "runError" in expect:
        assert "RUN_ERROR" in types
    messages = [m.model_dump(mode="json", by_alias=True) for m in thread.messages]
    activities = [
        {"id": key, "role": "activity", "activityType": a.activity_type, "content": a.content}
        for key, a in thread.activities.items()
    ]
    if "messages" in expect:
        wanted_activities = [m for m in expect["messages"] if m.get("role") == "activity"]
        wanted_messages = [m for m in expect["messages"] if m.get("role") != "activity"]
        assert _matches(wanted_messages, messages), messages
        assert _matches(wanted_activities, activities), activities
    if "messageCount" in expect:
        assert len(messages) + len(activities) == expect["messageCount"]
    if "state" in expect:
        assert _matches(expect["state"], thread.state), thread.state
