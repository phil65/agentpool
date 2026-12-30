"""Sessions over a WebSocket: turns, approvals, several clients, queues, restarts."""

import asyncio
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from agentpool_server.ahp_server.models import (
    MarkdownResponsePart,
    ToolCallResponsePart,
)
from agentpool_server.ahp_server.reducers.status import Status
from agentpool_server.ahp_server.wire import default_chat_uri, dump
from tests.servers.ahp_server.conftest import ROOT, Client, stop


if TYPE_CHECKING:
    from pathlib import Path

    from agentpool_server.ahp_server.models import Turn
    from tests.servers.ahp_server.conftest import Script, Serve, Served


def text_of(turn: Turn) -> str:
    """The markdown of a turn."""
    return "".join(p.content for p in turn.response_parts if isinstance(p, MarkdownResponsePart))


def calls_of(client: Client, uri: str) -> list[Any]:
    """The tool calls of a chat, those of the running turn included."""
    chat = client.chat(uri)
    turns = [*chat.turns, *([chat.active_turn] if chat.active_turn else [])]
    parts = [part for turn in turns for part in turn.response_parts]
    return [part.tool_call for part in parts if isinstance(part, ToolCallResponsePart)]


async def asked(client: Client, uri: str) -> Any:
    """Wait for a tool call that waits for confirmation, and return it."""

    def waiting() -> list[Any]:
        return [c for c in calls_of(client, uri) if c.status == "pending-confirmation"]

    await client.until(waiting)
    return waiting()[0]


def confirm(client: Client, uri: str, call: Any, **fields: Any) -> dict[str, Any]:
    """An action that decides on a tool call of the running turn."""
    turn = client.chat(uri).active_turn
    assert turn is not None
    return {
        "type": "chat/toolCallConfirmed",
        "turnId": turn.id,
        "toolCallId": call.tool_call_id,
        **fields,
    }


# --- agents and sessions -------------------------------------------------------------------


async def test_the_root_lists_the_agents(served: Served) -> None:
    client = await served.connect()
    root = client.states[ROOT]
    assert [agent.provider for agent in root.agents] == ["helper", "guarded"]
    assert root.agents[0].models[0].id == served.pool.all_agents["helper"].model_name
    assert client.result["protocolVersion"] == "1.1.0"
    assert client.result["defaultDirectory"].startswith("file:///")


async def test_a_turn_streams(served: Served) -> None:
    client = await served.connect()
    uri = await client.create()
    assert client.session(uri).lifecycle == "ready"
    await client.start(uri, "Hello")
    await client.ended(uri, 1)
    turn = client.chat(uri).turns[0]
    assert (turn.state, turn.message.text) == ("complete", "Hello")
    assert text_of(turn) == "You said: Hello"
    assert "chat/delta" in [a["action"]["type"] for a in client.actions]
    assert turn.usage is not None
    await client.until(lambda: client.session(uri).title == "Hello")
    served.assert_in_sync(client)


async def test_a_conversation_goes_on(served: Served) -> None:
    client = await served.connect()
    uri = await client.create()
    for number, text in enumerate(["one", "two"], 1):
        await client.start(uri, text)
        await client.ended(uri, number)
    assert text_of(client.chat(uri).turns[1]) == "You said: one | two"
    served.assert_in_sync(client)


async def test_a_tool_call_is_shown_with_its_result(served: Served) -> None:
    client = await served.connect()
    uri = await client.create()
    await client.start(uri, "call add a=1 b=2")
    await client.ended(uri, 1)
    (call,) = calls_of(client, uri)
    assert (call.status, call.tool_name, call.success) == ("completed", "add", True)
    assert call.content[0].text == "3"
    assert text_of(client.chat(uri).turns[0]) == "Let me see.The tool said: 3"
    served.assert_in_sync(client)


async def test_a_failed_turn_says_why(served: Served) -> None:
    client = await served.connect()
    uri = await client.create()
    await client.start(uri, "fail")
    await client.ended(uri, 1)
    turn = client.chat(uri).turns[0]
    assert turn.state == "error"
    assert "The model is broken" in str(dump(turn))
    await client.start(uri, "again")
    await client.ended(uri, 2)
    assert client.chat(uri).turns[1].state == "complete"
    served.assert_in_sync(client)


async def test_listing_and_deleting_sessions(served: Served) -> None:
    client, other = await served.connect(), await served.connect()
    uri = await client.create()
    await other.until(lambda: other.notified)
    assert other.notified[0][0] == "root/sessionAdded"
    assert other.notified[0][1]["summary"]["resource"] == uri
    await client.start(uri, "Hello")
    await client.ended(uri, 1)
    (item,) = (await other.request("listSessions", channel=ROOT))["items"]
    assert (item["resource"], item["title"]) == (uri, "Hello")
    assert item["status"] & Status.IDLE
    assert await client.request("disposeSession", channel=uri) is None
    await other.until(lambda: other.notified[-1][0] == "root/sessionRemoved")
    assert (await other.request("listSessions", channel=ROOT))["items"] == []
    assert (await other.call("subscribe", channel=uri))["error"]["code"] == -32001
    assert other.states[ROOT].active_sessions == 0


async def test_a_session_uri_is_taken_once(served: Served) -> None:
    client = await served.connect()
    uri = await client.create()
    assert (await client.call("createSession", channel=uri))["error"]["code"] == -32003
    unknown = await client.call("createSession", channel=f"x:/{uuid4()}", provider="nobody")
    assert unknown["error"]["code"] == -32002
    invalid = await client.call("createSession", channel="helper:/a b")
    assert invalid["error"]["code"] == -32602


# --- approvals -----------------------------------------------------------------------------


async def test_a_tool_call_is_approved_by_another_client(served: Served) -> None:
    client, other = await served.connect(), await served.connect()
    uri = await client.create("guarded")
    await other.subscribe(uri)
    await other.subscribe(default_chat_uri(uri))
    await client.start(uri, "call add a=2 b=3")
    call = await asked(other, uri)
    assert call.options[0].id == "allow_once"
    await other.until(lambda: other.session(uri).input_needed)
    (item,) = (await client.request("listSessions", channel=ROOT))["items"]
    assert item["status"] & Status.INPUT_NEEDED == Status.INPUT_NEEDED
    action = confirm(
        other,
        uri,
        call,
        approved=True,
        confirmed="user-action",
        selectedOptionId="allow_once",
    )
    assert "rejectionReason" not in await other.dispatch(default_chat_uri(uri), action)
    late = await client.dispatch(default_chat_uri(uri), action)
    assert "doesn't wait" in late["rejectionReason"]
    for each in (client, other):
        await each.ended(uri, 1)
        assert text_of(each.chat(uri).turns[0]).endswith("The tool said: 5")
        served.assert_in_sync(each)
    assert not client.session(uri).input_needed


async def test_a_tool_allowed_for_the_session_is_not_asked_again(served: Served) -> None:
    client = await served.connect()
    uri = await client.create("guarded")
    await client.start(uri, "call add a=2 b=3")
    call = await asked(client, uri)
    action = confirm(
        client, uri, call, approved=True, confirmed="user-action", selectedOptionId="allow_session"
    )
    await client.dispatch(default_chat_uri(uri), action)
    await client.ended(uri, 1)
    await client.start(uri, "call add a=1 b=1")
    await client.ended(uri, 2)
    assert calls_of(client, uri)[1].content[0].text == "2"
    served.assert_in_sync(client)


async def test_a_denial_tells_the_agent_why(served: Served) -> None:
    client = await served.connect()
    uri = await client.create("guarded")
    await client.start(uri, "call add a=2 b=3")
    call = await asked(client, uri)
    action = confirm(
        client, uri, call, approved=False, reason="denied", reasonMessage="Use your head"
    )
    await client.dispatch(default_chat_uri(uri), action)
    await client.ended(uri, 1)
    assert calls_of(client, uri)[0].status == "cancelled"
    assert "Use your head" in text_of(client.chat(uri).turns[0])
    served.assert_in_sync(client)


async def test_an_option_must_fit_the_decision(served: Served) -> None:
    client = await served.connect()
    uri = await client.create("guarded")
    await client.start(uri, "call add a=2 b=3")
    call = await asked(client, uri)
    for option in ("deny_once", "nonsense"):
        action = confirm(
            client, uri, call, approved=True, confirmed="user-action", selectedOptionId=option
        )
        echo = await client.dispatch(default_chat_uri(uri), action)
        assert "Not an option" in echo["rejectionReason"]
    assert (await asked(client, uri)).tool_call_id == call.tool_call_id


# --- stopping, queueing, steering ----------------------------------------------------------


async def test_stopping_a_turn(served: Served, script: Script) -> None:
    client = await served.connect()
    uri = await client.create()
    turn_id = await client.start(uri, "wait")
    await script.started.wait()
    chat = default_chat_uri(uri)
    await client.until(lambda: client.chat(uri).active_turn.response_parts)
    echo = await client.dispatch(
        chat, {"type": "chat/turnCancelled", "turnId": turn_id, "duration": 5}
    )
    assert "rejectionReason" not in echo
    await client.ended(uri, 1)
    assert client.chat(uri).turns[0].state == "cancelled"
    await client.start(uri, "next")  # Right away, while the agent still stops
    await client.ended(uri, 2)
    assert client.chat(uri).turns[1].state == "complete"
    assert text_of(client.chat(uri).turns[0]) == "Working"
    served.assert_in_sync(client)


async def test_stopping_while_a_tool_call_is_asked(served: Served) -> None:
    client = await served.connect()
    uri = await client.create("guarded")
    turn_id = await client.start(uri, "call add a=2 b=3")
    await asked(client, uri)
    action = {"type": "chat/turnCancelled", "turnId": turn_id, "duration": 5}
    await client.dispatch(default_chat_uri(uri), action)
    await client.ended(uri, 1)
    await client.until(lambda: not client.session(uri).input_needed)
    await client.start(uri, "next")
    await client.ended(uri, 2)
    served.assert_in_sync(client)


async def test_only_one_turn_runs(served: Served, script: Script) -> None:
    client = await served.connect()
    uri = await client.create()
    await client.start(uri, "wait")
    action = {
        "type": "chat/turnStarted",
        "turnId": "second",
        "startedAt": "2026-01-01T00:00:00.000Z",
        "message": {"text": "Hi", "origin": {"kind": "user"}},
    }
    echo = await client.dispatch(default_chat_uri(uri), action)
    assert echo["rejectionReason"] == "A turn is running"
    script.gate.set()
    await client.ended(uri, 1)
    served.assert_in_sync(client)


def pending(kind: str, message_id: str, text: str) -> dict[str, Any]:
    """An action that adds a pending message."""
    message = {"text": text, "origin": {"kind": "user"}}
    return {"type": "chat/pendingMessageSet", "kind": kind, "id": message_id, "message": message}


async def test_queued_messages_become_turns(served: Served, script: Script) -> None:
    client = await served.connect()
    uri = await client.create()
    chat = default_chat_uri(uri)
    await client.start(uri, "wait")
    for name in ("first", "second", "dropped"):
        await client.dispatch(chat, pending("queued", name, name))
    removal = {"type": "chat/pendingMessageRemoved", "kind": "queued", "id": "dropped"}
    await client.dispatch(chat, removal)
    order = {"type": "chat/queuedMessagesReordered", "order": ["second", "first"]}
    await client.dispatch(chat, order)
    script.gate.set()
    await client.ended(uri, 3)
    assert [t.message.text for t in client.chat(uri).turns] == ["wait", "second", "first"]
    assert not client.chat(uri).queued_messages
    served.assert_in_sync(client)


async def test_a_steering_message_reaches_the_agent(served: Served) -> None:
    client = await served.connect()
    uri = await client.create("guarded")
    chat = default_chat_uri(uri)
    await client.start(uri, "call add a=2 b=3")
    call = await asked(client, uri)
    await client.dispatch(chat, pending("steering", "steer", "Mind the gap"))
    action = confirm(client, uri, call, approved=True, confirmed="user-action")
    await client.dispatch(chat, action)
    await client.ended(uri, 2)
    turns = client.chat(uri).turns
    assert [t.message.text for t in turns] == ["call add a=2 b=3", "Mind the gap"]
    assert [t.state for t in turns] == ["complete", "complete"]
    assert calls_of(client, uri)[0].status == "completed"
    assert text_of(turns[1])
    served.assert_in_sync(client)


# --- several clients, reconnecting ---------------------------------------------------------


async def test_a_turn_goes_on_without_clients(served: Served, script: Script) -> None:
    client = await served.connect()
    uri = await client.create()
    await client.start(uri, "wait")
    await client.until(lambda: client.chat(uri).active_turn.response_parts)
    await client.close()
    script.gate.set()
    again = await served.reconnect(client)
    assert again.result["type"] == "replay"
    await again.ended(uri, 1)
    assert text_of(again.chat(uri).turns[0]) == "Working done"
    served.assert_in_sync(again)


async def test_reconnecting_too_late_gives_snapshots(served: Served) -> None:
    client = await served.connect()
    uri = await client.create()
    await client.start(uri, "Hello")
    await client.ended(uri, 1)
    await client.close()
    client.seq = 1  # Of another run of the server
    again = await served.reconnect(client)
    assert again.result["type"] == "snapshot"
    assert len(again.result["snapshots"]) == 3
    served.assert_in_sync(again)


async def test_a_session_deleted_meanwhile_is_missing(served: Served) -> None:
    client, other = await served.connect(), await served.connect()
    uri = await client.create()
    await client.close()
    await other.request("disposeSession", channel=uri)
    again = await served.reconnect(client)
    assert set(again.result["missing"]) == {uri, default_chat_uri(uri)}


async def test_an_older_client_gets_no_newer_actions(served: Served) -> None:
    client = await served.connect(version="0.9.0")
    assert client.result["protocolVersion"] == "0.9.0"
    uri = await client.create()
    await client.start(uri, "Hello")
    await client.ended(uri, 1)
    served.assert_in_sync(client)


async def test_active_clients_leave_with_their_connection(served: Served) -> None:
    client, other = await served.connect(), await served.connect()
    uri = await client.create()
    await other.subscribe(uri)
    entry = {"clientId": client.client_id, "tools": []}
    action = {"type": "session/activeClientSet", "activeClient": entry}
    await client.dispatch(uri, action)
    await other.until(lambda: other.session(uri).active_clients)
    foreign = await other.dispatch(uri, action)
    assert "itself" in foreign["rejectionReason"]
    await client.close()
    await other.until(lambda: not other.session(uri).active_clients)


async def test_renaming_from_the_chat_channel(served: Served) -> None:
    """VS Code renames a chat with the session's action on the chat's channel."""
    client = await served.connect()
    uri = await client.create()
    await client.start(uri, "Hello")
    await client.ended(uri, 1)
    action = {"type": "session/titleChanged", "title": "Greeting"}
    await client.dispatch(default_chat_uri(uri), action)
    await client.until(lambda: client.session(uri).title == "Greeting")
    assert client.session(uri).chats[0].title == "Greeting"
    (item,) = (await client.request("listSessions", channel=ROOT))["items"]
    assert item["title"] == "Greeting"
    served.assert_in_sync(client)


# --- settings and models -------------------------------------------------------------------


async def test_session_settings_reach_the_agent(served: Served) -> None:
    """The guarded agent asks for each tool, unless the session's setting says otherwise."""
    client = await served.connect()
    config = await client.request("resolveSessionConfig", channel=ROOT, provider="guarded")
    ((key, schema),) = [
        (k, v) for k, v in config["schema"]["properties"].items() if k.endswith(".mode")
    ]
    assert config["values"][key] == "always"
    assert "never" in schema["enum"]
    uri = await client.create("guarded", config={key: "never", "isolation": "worktree"})
    assert client.session(uri).config.values[key] == "never"
    await client.start(uri, "call add a=1 b=2")
    await client.ended(uri, 1)
    change = {"type": "session/configChanged", "config": {key: "always"}}
    await client.dispatch(uri, change)
    await client.start(uri, "call add a=1 b=2")
    await asked(client, uri)
    wrong = {"type": "session/configChanged", "config": {key: "sometimes"}}
    assert "rejectionReason" in await client.dispatch(uri, wrong)
    served.assert_in_sync(client)


async def test_an_unknown_model_fails_the_turn(served: Served) -> None:
    client = await served.connect()
    uri = await client.create()
    await client.start(uri, "Hello", model={"id": "nobody:knows"})
    await client.ended(uri, 1)
    assert client.chat(uri).turns[0].state == "error"
    assert "nobody:knows" in str(dump(client.chat(uri).turns[0]))


# --- attachments and files -----------------------------------------------------------------


async def test_an_attached_file_is_in_the_prompt(served: Served, tmp_path: Path) -> None:
    path = tmp_path / "note.txt"
    path.write_text("first\nsecond\nthird\n")
    client = await served.connect()
    uri = await client.create()
    selection = {
        "range": {"start": {"line": 1, "character": 0}, "end": {"line": 1, "character": 6}}
    }
    attachment = {
        "type": "resource",
        "uri": path.as_uri(),
        "label": "note.txt",
        "selection": selection,
    }
    await client.start(uri, "Read", attachments=[attachment])
    await client.ended(uri, 1)
    answer = text_of(client.chat(uri).turns[0])
    assert "second" in answer
    assert "third" not in answer


async def test_reading_files(served: Served, tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("text")
    (tmp_path / "b.bin").write_bytes(b"\xff\xfe")
    client = await served.connect()
    directory = tmp_path.as_uri()
    entries = (await client.request("resourceList", channel=ROOT, uri=directory))["entries"]
    assert {"name": "a.txt", "type": "file"} in entries
    text = await client.request("resourceRead", channel=ROOT, uri=f"{directory}/a.txt")
    assert (text["data"], text["encoding"]) == ("text", "utf-8")
    data = await client.request("resourceRead", channel=ROOT, uri=f"{directory}/b.bin")
    assert (data["data"], data["encoding"]) == ("//4=", "base64")
    missing = await client.call("resourceRead", channel=ROOT, uri=f"{directory}/none")
    assert missing["error"]["code"] == -32008
    (tmp_path / "link").symlink_to("/etc/hostname")
    for uri in ("file:///etc/hostname", f"{directory}/link", f"{directory}/../../../etc/hostname"):
        assert (await client.call("resourceRead", channel=ROOT, uri=uri))["error"]["code"] in {
            -32008,
            -32009,
        }


# --- restarts ------------------------------------------------------------------------------


async def test_a_session_survives_a_restart(serve: Serve, tmp_path: Path) -> None:
    database = tmp_path / "history.db"
    first = await serve(database)
    client = await first.connect()
    uri = await client.create("guarded")
    await client.start(uri, "call add a=2 b=3")
    call = await asked(client, uri)
    action = confirm(
        client, uri, call, approved=True, confirmed="user-action", selectedOptionId="allow_session"
    )
    await client.dispatch(default_chat_uri(uri), action)
    await client.ended(uri, 1)
    await client.dispatch(uri, {"type": "session/titleChanged", "title": "Sums"})
    before = client.chat(uri).turns[0]
    await stop(first)

    second = await serve(database)
    again = await second.reconnect(client)
    assert again.result["type"] == "snapshot"
    assert again.session(uri).title == "Sums"
    after = again.chat(uri).turns[0]
    assert after.id == before.id
    assert text_of(after) == text_of(before)
    assert calls_of(again, uri)[0].content == calls_of(client, uri)[0].content
    await again.start(uri, "call add a=1 b=1")  # Still allowed, and it remembers
    await again.ended(uri, 2)
    await again.start(uri, "bye")
    await again.ended(uri, 3)
    said = text_of(again.chat(uri).turns[2])
    assert said == "You said: call add a=2 b=3 | call add a=1 b=1 | bye"
    second.assert_in_sync(again)


async def test_a_session_of_another_server_shows_up(served: Served) -> None:
    pool = served.pool
    session = await pool.sessions.open("other-1", "helper")
    await pool.all_agents["helper"].run("Hi there", session=session)
    client = await served.connect()
    (item,) = (await client.request("listSessions", channel=ROOT))["items"]
    assert item["resource"] == "helper:/other-1"
    await client.subscribe(item["resource"])
    await client.subscribe(default_chat_uri(item["resource"]))
    (turn,) = client.chat(item["resource"]).turns
    assert (turn.message.text, turn.state) == ("Hi there", "complete")
    await client.start(item["resource"], "And now?")
    await client.ended(item["resource"], 2)
    assert "Hi there" in text_of(client.chat(item["resource"]).turns[1])


async def test_sessions_run_at_the_same_time(served: Served, script: Script) -> None:
    client = await served.connect()
    slow, quick = await client.create(), await client.create()
    await client.start(slow, "wait")
    await client.start(quick, "Hello")
    await client.ended(quick, 1)
    assert client.chat(slow).active_turn is not None
    script.gate.set()
    await client.ended(slow, 1)
    await asyncio.sleep(0)
    served.assert_in_sync(client)


async def test_a_stopped_turn_survives_a_restart(
    serve: Serve, script: Script, tmp_path: Path
) -> None:
    database = tmp_path / "history.db"
    first = await serve(database)
    client = await first.connect()
    uri = await client.create()
    turn_id = await client.start(uri, "wait")
    await client.until(lambda: client.chat(uri).active_turn.response_parts)
    action = {"type": "chat/turnCancelled", "turnId": turn_id, "duration": 5}
    await client.dispatch(default_chat_uri(uri), action)
    await client.start(uri, "next")
    await client.ended(uri, 2)
    await stop(first)
    second = await serve(database)
    (item,) = (await (await second.connect()).request("listSessions", channel=ROOT))["items"]
    assert (item["resource"], item["title"]) == (uri, "wait")
    again = await second.reconnect(client)
    turns = again.chat(uri).turns
    assert [(t.message.text, t.state) for t in turns] == [
        ("wait", "cancelled"),
        ("next", "complete"),
    ]
    assert text_of(turns[0]) == "Working"
