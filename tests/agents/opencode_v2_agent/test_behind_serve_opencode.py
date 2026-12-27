"""What an OpenCode node's server knows and ``serve-opencode`` shows of it (#148)."""

from typing import TYPE_CHECKING, Any

import httpx2
import pytest

from agentpool.agents.events import SyntheticMessageEvent
from agentpool_server.opencode_v2_server.event_store import EventStore
from agentpool_server.opencode_v2_server.run_converter import RunEventConverter
from agentpool_server.opencode_v2_server.server import create_app
from opencode_v2_sdk.models import (
    ModelRef,
    SessionInboxDelivered,
    SessionInboxEnqueued,
    SessionInboxEnqueuedData,
    SessionInboxItemSynthetic,
)
from tests.agents.opencode_v2_agent.test_external_prompts import (
    STARTED,
    SUCCEEDED,
    _agent,
    _delivered,
    _idle_events,
)
from tests.agents.opencode_v2_agent.test_opencode_v2_agent import _FakeV2Server


if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import BaseModel


RESULT = '<background-result kind="shell">\ndone\n</background-result>'
METADATA = {"source": "shell", "state": "completed"}


async def test_result_of_a_background_job_is_an_event() -> None:
    """Delivered from the inbox, or written into the session directly."""
    payload = {"text": RESULT, "description": "Shell finished", "metadata": METADATA}
    item = {"type": "synthetic", "payload": payload, "delivery": "steer"}
    events = await _idle_events(
        _FakeV2Server(),
        ("inbox.enqueued", {"inboxID": "msg_1", "item": item}),
        STARTED,
        _delivered("msg_1"),
        ("synthetic", {"text": "restarted"}),
        SUCCEEDED,
    )
    assert [e for e in events if isinstance(e, SyntheticMessageEvent)] == [
        SyntheticMessageEvent(
            message_id="msg_1", text=RESULT, description="Shell finished", metadata=METADATA
        ),
        SyntheticMessageEvent(message_id="msg_3", text="restarted"),
    ]


def test_result_of_a_background_job_reaches_the_opencode_client() -> None:
    emitted: list[tuple[type[BaseModel], BaseModel]] = []
    converter = RunEventConverter(
        session_id="ses_served",
        agent_id="oc",
        model_ref=ModelRef(id="m", provider_id="p"),
        emit=lambda event_cls, data: emitted.append((event_cls, data)),
    )
    converter.handle(
        SyntheticMessageEvent(
            message_id="msg_1", text=RESULT, description="Shell finished", metadata=METADATA
        )
    )
    assert [event_cls for event_cls, _ in emitted] == [SessionInboxEnqueued, SessionInboxDelivered]
    enqueued = emitted[0][1]
    assert isinstance(enqueued, SessionInboxEnqueuedData)
    assert isinstance(enqueued.item, SessionInboxItemSynthetic)
    assert enqueued.item.payload.text == RESULT
    assert enqueued.item.payload.metadata == METADATA


class _ContextServer(_FakeV2Server):
    """Answers the context routes for ``ses_1``."""

    answers = True

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        base = "/api/experimental/session/ses_1/context"
        common = {"sessionID": "ses_1", "throughSeq": 40}
        tokens = {"input": 10, "cacheRead": 0, "cacheWrite": 0}
        prompt = {
            "source": "live",
            "system": [{"label": "Rules", "source": "AGENTS.md", "chars": 40, "tokens": 10}],
            "tools": [],
        }
        payloads: dict[str, dict[str, Any]] = {
            f"{base}/usage": {
                **common,
                "compacted": False,
                "compactionCount": 0,
                "estimatedTotal": 10,
                "window": {"measured": 10, "limit": 100, "lastOutput": 0, "lastReasoning": 0},
                "cache": {"last": tokens, "session": tokens, "misses": 0},
                "media": {"count": 0, "bytes": 0},
                "prompt": prompt,
                "buckets": [],
                "steps": [],
            },
            f"{base}/raw": {**common, "source": "live", "measuredPrompt": 10, "parts": []},
        }
        if self.answers and (payload := payloads.get(request.url.path)) is not None:
            self.calls.append((request.method, str(request.url.query), None))
            return httpx2.Response(200, json={"data": payload})
        return super().handle(request)


@pytest.mark.parametrize("answers", [True, False])
async def test_context_breakdown_is_the_one_of_the_nodes_server(
    answers: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server knows its system prompt and tools; without its answer it is estimated."""
    monkeypatch.delenv("OPENCODE_PASSWORD", raising=False)
    monkeypatch.delenv("OPENCODE_SERVER_PASSWORD", raising=False)
    server = _ContextServer()
    server.answers = answers
    async with _agent(server) as agent:
        assert agent.agent_pool is not None
        store = EventStore(tmp_path / "events")
        app = create_app(agent.agent_pool, working_dir=str(tmp_path), store=store)
        transport = httpx2.ASGITransport(app=app)
        async with (
            app.router.lifespan_context(app),
            httpx2.AsyncClient(transport=transport, base_url="http://test") as client,
        ):
            created = await client.post("/api/session", json={})
            session_id = created.json()["data"]["id"]
            url = f"/api/experimental/session/{session_id}/context"
            before = (await client.get(f"{url}/usage")).json()["data"]
            assert before["prompt"]["source"] == "estimated"  # No session on the server yet
            pool_session = await agent.agent_pool.sessions.open(session_id, "oc")
            pool_session.set_sdk_session_id("ses_1")

            usage = (await client.get(f"{url}/usage?topItems=7&includeText=true")).json()["data"]
            raw = (await client.get(f"{url}/raw?includePrompt=true")).json()["data"]
    source = "live" if answers else "estimated"
    assert (usage["prompt"]["source"], raw["source"]) == (source, source)
    assert (usage["sessionID"], raw["sessionID"]) == (session_id, session_id)
    if answers:
        assert usage["prompt"]["system"][0]["label"] == "Rules"
        queries = [path for _, path, _ in server.calls if "=" in path]
        assert "topItems=7" in queries[0]
        assert "includeText=true" in queries[0]
        assert "includePrompt=true" in queries[1]
