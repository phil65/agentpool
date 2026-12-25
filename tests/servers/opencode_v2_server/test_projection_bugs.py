"""Projection, log streaming and validation of the OpenCode V2 server (#71)."""

import asyncio
import json
import re
from typing import TYPE_CHECKING

from agentpool_server.opencode_v2_server.events import integral_numbers
from agentpool_server.opencode_v2_server.routes.sessions import _log_stream
from opencode_v2_sdk.models import (
    LocationRef,
    SessionMessageAssistant,
    SessionMessageLocationSwitched,
    SessionMessageLocationSwitchedPrevious,
    SessionMoved,
    SessionMovedData,
    SessionRenamed,
    SessionRenamedData,
)

from .conftest import create_session, prompt_and_wait


if TYPE_CHECKING:
    from httpx2 import AsyncClient

    from agentpool_server.opencode_v2_server.state import ServerState


async def test_a_new_step_leaves_completed_messages_alone(
    client: AsyncClient, state: ServerState
) -> None:
    """#71.1: starting a step doesn't move the end of an earlier, completed message."""
    sid = await create_session(client, agent="helper")
    await prompt_and_wait(client, sid, "first")
    session = state.sessions[sid]
    before = {
        m.id: m.time.completed
        for m in session.projection.messages
        if isinstance(m, SessionMessageAssistant)
    }
    await asyncio.sleep(0.01)  # Later timestamps for the second turn

    await prompt_and_wait(client, sid, "second")

    after = {
        m.id: m.time.completed
        for m in session.projection.messages
        if isinstance(m, SessionMessageAssistant)
    }
    assert {k: after[k] for k in before} == before


async def test_the_synced_marker_follows_the_backlog_it_covers(
    client: AsyncClient, state: ServerState
) -> None:
    """#71.2: an event emitted while the backlog streams comes before ``log.synced``'s seq."""
    sid = await create_session(client)
    session = state.sessions[sid]
    stream = _log_stream(session, 0, follow=True)
    frames = [await anext(stream) for _ in range(len(session.events_after(0)))]
    watermark = session.seq
    session.emit(SessionRenamed, SessionRenamedData(session_id=sid, title="renamed"))

    synced = json.loads((await anext(stream)).removeprefix("data: ").strip())
    renamed = json.loads((await anext(stream)).removeprefix("data: ").strip())
    await stream.aclose()

    assert frames
    assert synced["type"] == "log.synced"
    assert synced["seq"] == watermark
    assert renamed["type"] == "session.renamed"
    assert renamed["durable"]["seq"] == watermark + 1


async def test_session_ids_that_name_no_file_are_not_found(client: AsyncClient) -> None:
    """#71.3: a malformed ``ses…`` id is a 404, not a 500."""
    assert (await client.get("/api/session/ses.bad")).status_code == 404
    assert (await client.delete("/api/session/ses.bad")).status_code == 404


async def test_a_second_move_reports_the_location_it_left(
    client: AsyncClient, state: ServerState
) -> None:
    """#71.4: the projection follows moves: ``previous`` is the last location, not the first."""
    sid = await create_session(client)
    session = state.sessions[sid]
    for directory, project in (("/dir_b", "proj_b"), ("/dir_c", "proj_c")):
        data = SessionMovedData(
            session_id=sid, location=LocationRef(directory=directory), project_id=project
        )
        session.emit(SessionMoved, data)

    moves = [
        m for m in session.projection.messages if isinstance(m, SessionMessageLocationSwitched)
    ]
    previous = moves[1].previous
    assert isinstance(previous, SessionMessageLocationSwitchedPrevious)
    assert previous.location.directory == "/dir_b"
    assert previous.project_id == "proj_b"


async def test_a_negative_shell_output_limit_is_a_bad_request(client: AsyncClient) -> None:
    """#71.5: ``limit=-1`` is a 400, not a 500."""
    response = await client.post("/api/shell", json={"command": "echo hi"})
    shell_id = response.json()["data"]["id"]
    response = await client.get(f"/api/shell/{shell_id}/output", params={"limit": "-1"})
    assert response.status_code == 400


async def test_whole_numbers_are_sent_as_integers(client: AsyncClient) -> None:
    """#148.3: token counts and times go out as OpenCode sends them (``9``, not ``9.0``).

    OpenCode Desktop reads them as integers only and showed 0 for ``9.0``.
    """
    sid = await create_session(client, agent="helper")
    await prompt_and_wait(client, sid, "hello")

    paths = [
        f"/api/session/{sid}",
        f"/api/session/{sid}/message",
        f"/api/experimental/session/{sid}/log",
    ]
    for text in [(await client.get(path)).text for path in paths]:
        assert re.search(r'"input":[1-9]\d*,', text)
        assert re.search(r'"created":[1-9]\d*[,}]', text)
        assert not re.search(r"\d\.0[,}\]]", text)


def test_fractions_and_text_are_not_changed() -> None:
    """Only whole floats become integers: not prices, booleans, or text."""
    data = {"cost": 0.25, "tokens": [9472.0, 0.0], "text": "1.0", "on": True, "big": 1e300}
    encoded = json.dumps(integral_numbers(data))
    assert encoded == (
        '{"cost": 0.25, "tokens": [9472, 0], "text": "1.0", "on": true, "big": 1e+300}'
    )
