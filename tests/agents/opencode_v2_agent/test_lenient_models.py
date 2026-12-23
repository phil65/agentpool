"""Strict SDK models in tests, lenient for users; invalid SSE events are logged, not dropped."""

import asyncio
import json
import logging
import os
import subprocess
import sys
import textwrap
from typing import Any

import httpx2
from pydantic import TypeAdapter, ValidationError
import pytest

from agentpool.agents.events import RunErrorEvent
from agentpool.agents.opencode_v2_agent import OpenCodeV2Agent
from agentpool.agents.opencode_v2_agent.events import V2EventTracker
from opencode_v2_sdk import _strict
from opencode_v2_sdk.client import InvalidV2Event, OpenCodeV2Client, OpenCodeV2Error
from opencode_v2_sdk.models import SessionMessagesResponse, SessionTextDelta, V2Event
from tests.agents.opencode_v2_agent.test_opencode_v2_agent import _FakeV2Server


# An assistant message as an OpenCode dev build (newer than the pinned spec) sends it
MESSAGES_PAYLOAD: dict[str, Any] = {
    "data": [
        {"id": "msg_u1", "type": "user", "time": {"created": 1}, "text": "hi"},
        {
            "id": "msg_a1",
            "type": "assistant",
            "time": {"created": 2, "firstToken": 3, "completed": 4},
            "agent": "build",
            "model": {"id": "m", "providerID": "p"},
            "content": [{"type": "text", "text": "hello"}],
            "finish": "stop",
            "futureField": "v_next",
        },
    ],
    "cursor": {},
}
STEP_STARTED_EVENT: dict[str, Any] = {
    "id": "evt_1",
    "created": 1,
    "type": "session.step.started",
    "durable": {"aggregateID": "ses_1", "seq": 1},
    "data": {
        "sessionID": "ses_1",
        "assistantMessageID": "msg_1",
        "agent": "build",
        "model": {"id": "m", "providerID": "p"},
        "started": 1,
        "futureField": "v_next",
    },
}

LENIENT_CHECK = textwrap.dedent("""
    import json, sys
    from pydantic import TypeAdapter
    from opencode_v2_sdk.models import SessionMessagesResponse, V2Event
    messages, event = json.loads(sys.argv[1]), json.loads(sys.argv[2])
    SessionMessagesResponse.model_validate(messages)
    TypeAdapter(V2Event).validate_python(event)
""")


def _client(server: _FakeV2Server) -> tuple[httpx2.AsyncClient, OpenCodeV2Client]:
    http = httpx2.AsyncClient(
        base_url="http://v2.test", transport=httpx2.MockTransport(server.handle)
    )
    return http, OpenCodeV2Client("http://v2.test", http_client=http)


def test_tests_run_with_strict_models() -> None:
    """The conftest sets the env var, so spec-conformance tests reject unknown fields."""
    assert _strict.STRICT_MODELS
    assert SessionTextDelta.model_config.get("extra") == "forbid"
    with pytest.raises(ValidationError, match="futureField"):
        SessionMessagesResponse.model_validate(MESSAGES_PAYLOAD)
    with pytest.raises(ValidationError, match="futureField"):
        TypeAdapter(V2Event).validate_python(STEP_STARTED_EVENT)


def test_models_ignore_unknown_fields_without_the_env_var() -> None:
    """Users (no env var) accept fields newer than the pinned spec."""
    env = {k: v for k, v in os.environ.items() if k != "OPENCODE_V2_SDK_STRICT_MODELS"}
    args = [json.dumps(MESSAGES_PAYLOAD), json.dumps(STEP_STARTED_EVENT)]
    result = subprocess.run(
        [sys.executable, "-c", LENIENT_CHECK, *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    strict = subprocess.run(
        [sys.executable, "-c", LENIENT_CHECK, *args],
        env={**env, "OPENCODE_V2_SDK_STRICT_MODELS": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert strict.returncode != 0
    assert "futureField" in strict.stderr


async def test_invalid_event_is_logged_and_yielded(caplog: pytest.LogCaptureFixture) -> None:
    """A non-critical event that fails validation is logged (once per type), not dropped."""
    server = _FakeV2Server()
    http, client = _client(server)
    bad_delta = {
        "id": "evt_1",
        "created": 1,
        "type": "session.text.delta",
        "location": {"directory": "/work"},
        "data": {"sessionID": "ses_1", "assistantMessageID": "msg_1", "ordinal": 0, "delta": 5},
    }
    server.push_event(bad_delta)
    server.push_event({**bad_delta, "id": "evt_2"})
    server.push_event({"id": "evt_3", "created": 1, "type": "session.brand.new", "data": {}})
    server.event_queue.put_nowait(None)
    caplog.set_level(logging.DEBUG, logger="opencode_v2_sdk.client")
    async with http:
        events = [e async for e in client.events()]
    invalid = [e for e in events if isinstance(e, InvalidV2Event)]
    assert [(e.type, e.session_id) for e in invalid] == [
        ("session.text.delta", "ses_1"),
        ("session.text.delta", "ses_1"),
        ("session.brand.new", None),
    ]
    assert not invalid[0].ends_execution
    assert "delta" in invalid[0].error
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2  # The repeated delta is logged at debug level
    assert "session.text.delta" in warnings[0]
    assert "data.delta" in warnings[0]
    assert "session.brand.new" in warnings[1]


async def test_unparseable_execution_end_fails_the_turn() -> None:
    """An execution-ending event that fails validation ends the turn with an error."""
    server = _FakeV2Server()
    http, client = _client(server)
    agent = OpenCodeV2Agent(name="oc", client=client, enable_logging=False)

    async def drive() -> None:
        while not any(p.endswith("/prompt") for _, p, _ in server.calls):
            await asyncio.sleep(0.01)
        server.push_event({
            "id": "evt_1",
            "created": 1,
            "durable": {"aggregateID": "ses_1", "seq": 1},
            "type": "session.execution.started",
            "data": {"sessionID": "ses_1"},
        })
        server.push_event({
            "id": "evt_2",
            "created": 2,
            "durable": {"aggregateID": "ses_1", "seq": "two"},  # Not an int
            "type": "session.execution.succeeded",
            "data": {"sessionID": "ses_1"},
        })

    async with http, agent:
        driver = asyncio.create_task(drive())
        with pytest.raises(OpenCodeV2Error, match=r"session\.execution\.succeeded"):
            async with asyncio.timeout(5.0):
                _ = [e async for e in agent.run_stream("hi")]
        await driver


def test_tracker_ends_execution_on_invalid_end_event() -> None:
    """Between turns (idle forwarding), an unreadable end finishes the execution as failed."""
    tracker = V2EventTracker(session_id="ses_1", agent_name="oc", message_id="m")
    other = InvalidV2Event(
        type="session.execution.succeeded", session_id="ses_2", error="x", payload={}
    )
    assert list(tracker.handle(other)) == []
    assert not tracker.done
    ours = InvalidV2Event(
        type="session.execution.failed", session_id="ses_1", error="boom", payload={}
    )
    [event] = tracker.handle(ours)
    assert isinstance(event, RunErrorEvent)
    assert event.code == "invalid_event"
    assert "boom" in event.message
    assert tracker.done
    assert tracker.failed
    assert tracker.finish_reason == "error"
