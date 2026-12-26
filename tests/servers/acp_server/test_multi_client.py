"""Several clients on one session at once.

See ``src/agentpool_server/acp_server/MULTI_CLIENT.md``. The clients connect to one
``ACPSessionManager`` (as with ``ACPServer``) and attach to the same session.
"""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

from aclientp import RequestError, schema as v1
from aclientp.client.connection import ClientSideConnection as V1ClientSideConnection
from aclientp.client.implementations import NoOpClient
from aclientp.router import RoutedAgentConnection
from aclientp.schema import v2
from aclientp.v2.client import ClientSideConnection
from aclientp.ws_transport import connect_remote_transport
import anyio
from mcp import types
from pydantic_ai.models.function import FunctionModel
import pytest

from agentpool_server.acp_server import acp_agent
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent
from agentpool_server.acp_server.client_link import ClientRequests
from agentpool_server.acp_server.delivery import PendingPrompt, SessionDeliveryQueue
from agentpool_server.acp_server.mcp_over_acp import AcpMcpTransport
from agentpool_server.acp_server.session import ACPSession
from tests.servers.acp_server.test_detached_sessions import (
    INVALID_REQUEST,
    REQUEST_CANCELLED,
    TIMEOUT,
    _Client,
    _denied,
    _Gated,
    _Handler,
    _idle_detached,
    _permission,
    _prompt,
    _resume,
    _Server,
    _server,
    _tool_model,
    _until,
    _user_texts_of,
)
from tests.servers.acp_server.test_v2_delivery import _Reader, _Writer


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable


FORM = v2.ClientCapabilities(
    elicitation=v2.ElicitationCapabilities(form=v2.ElicitationFormCapabilities())
)
URL = v2.ClientCapabilities(
    elicitation=v2.ElicitationCapabilities(url=v2.ElicitationUrlCapabilities())
)


class _User(_Client):
    """A client whose user answers when told to, and that sees requests being withdrawn."""

    def __init__(self) -> None:
        super().__init__()
        self.answer: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self.withdrawn = asyncio.Event()
        self.elicitations: list[v2.CreateElicitationRequest] = []
        self.completed: list[str] = []

    async def _answered(self) -> Any:
        self.asked.set()
        try:
            return await asyncio.shield(self.answer)
        except asyncio.CancelledError:
            self.withdrawn.set()
            raise

    async def request_permission(
        self, params: v2.RequestPermissionRequest
    ) -> v2.RequestPermissionResponse:
        self.log.append(params)
        return await self._answered()  # type: ignore[no-any-return]

    async def create_elicitation(
        self, params: v2.CreateElicitationRequest
    ) -> v2.CreateElicitationResponse:
        self.elicitations.append(params)
        return await self._answered()  # type: ignore[no-any-return]

    async def complete_elicitation(self, params: v2.CompleteElicitationNotification) -> None:
        self.completed.append(params.elicitation_id)

    def choose(self, option_id: str) -> None:
        outcome = v2.SelectedPermissionOutcome(option_id=option_id)
        self.answer.set_result(v2.RequestPermissionResponse(outcome=outcome))


async def _wait(event: asyncio.Event) -> None:
    await asyncio.wait_for(event.wait(), TIMEOUT)


async def _new(conn: ClientSideConnection, cwd: Any) -> str:
    return (await conn.new_session(v2.NewSessionRequest(cwd=str(cwd)))).session_id


async def _stored(server: _Server, cwd: Any) -> str:
    """A session with one turn that is only in storage (needs ``idle_timeout=0``)."""
    async with server.connect() as (conn, client):
        sid = await _new(conn, cwd)
        await conn.prompt(_prompt(sid, "hello"))
        await client.wait_for(_idles(1))
    await _until(lambda: server.manager.get_session(sid) is None)
    return sid


def _idles(count: int) -> Callable[[_Client], bool]:
    return lambda c: len(c.of(v2.IdleStateSessionUpdate)) == count


# --- Watching and prompting ------------------------------------------------------------


async def test_every_client_sees_the_turns_and_can_prompt(tmp_path: Any) -> None:
    model = _Gated(turns_before=9)
    async with (
        _server(FunctionModel(stream_function=model)) as server,
        server.connect() as (first_conn, first),
        server.connect() as (second_conn, second),
    ):
        sid = await _new(first_conn, tmp_path)
        # Its own setup update is in
        await first.wait_for(lambda c: bool(c.of(v2.AvailableCommandsUpdate)))
        before = len(first.log)
        await second_conn.resume_session(_resume(sid, str(tmp_path)))
        assert len(server.session(sid).connections) == 2
        await asyncio.sleep(0.05)
        assert len(first.log) == before  # The other one's joining is not its concern

        by_second = await second_conn.prompt(_prompt(sid, "from second"))
        await first.wait_for(_idles(1))
        await second.wait_for(_idles(2))  # Its current state on attaching was idle too
        by_first = await first_conn.prompt(_prompt(sid, "from first"))
        await first.wait_for(_idles(2))
        await second.wait_for(_idles(3))

    for client in (first, second):
        assert _user_texts_of(client) == ["from second", "from first"]
        ids = [u.message_id for u in client.of(v2.UserMessage)]
        assert ids == [by_second.message_id, by_first.message_id]
        assert client.text() == "reply 1reply 2"


async def test_joining_mid_turn_gets_the_part_so_far_and_the_rest_live(tmp_path: Any) -> None:
    model = _Gated()
    async with (
        _server(FunctionModel(stream_function=model)) as server,
        server.connect() as (first_conn, first),
        server.connect() as (second_conn, second),
    ):
        sid = await _new(first_conn, tmp_path)
        await first_conn.prompt(_prompt(sid, "hello"))
        await _wait(model.first_part_sent)
        await second_conn.resume_session(_resume(sid, str(tmp_path)))
        model.gate.set()
        await asyncio.gather(first.wait_for(_idles(1)), second.wait_for(_idles(1)))
    assert first.text() == second.text() == "first part. second part."
    assert _user_texts_of(second) == ["hello"]


async def test_a_changed_config_option_reaches_the_other_client(tmp_path: Any) -> None:
    async with (
        _server(FunctionModel(stream_function=_Gated())) as server,
        server.connect() as (first_conn, _),
        server.connect() as (second_conn, second),
    ):
        created = await first_conn.new_session(v2.NewSessionRequest(cwd=str(tmp_path)))
        assert isinstance(created.config_options, list)
        mode = next(o for o in created.config_options if o.config_id == "mode")
        assert isinstance(mode, v2.SelectSessionConfigOption)
        values = [getattr(option, "value", None) for option in mode.options]
        other = next(v for v in values if isinstance(v, str) and v != mode.current_value)
        await second_conn.resume_session(_resume(created.session_id, str(tmp_path), replay=False))
        await first_conn.set_session_config_option(
            v2.SetConfigOptionIdRequest(
                session_id=created.session_id, config_id="mode", value=other
            )
        )
        await second.wait_for(lambda c: bool(c.of(v2.ConfigOptionUpdate)))
    changed = next(
        o for o in second.of(v2.ConfigOptionUpdate)[-1].config_options if o.config_id == "mode"
    )
    assert isinstance(changed, v2.SelectSessionConfigOption)
    assert changed.current_value == other


async def test_a_client_that_did_not_join_can_prompt_but_not_reconfigure(tmp_path: Any) -> None:
    model = _Gated()
    async with (
        _server(FunctionModel(stream_function=model)) as server,
        server.connect() as (first_conn, first),
        server.connect() as (other_conn, other),
    ):
        sid = await _new(first_conn, tmp_path)
        await first_conn.prompt(_prompt(sid, "one"))
        await _wait(model.first_part_sent)
        await other_conn.cancel(v2.CancelSessionNotification(session_id=sid))  # Ignored
        with pytest.raises(RequestError) as refused:
            await other_conn.set_session_config_option(
                v2.SetConfigOptionIdRequest(session_id=sid, config_id="mode", value="x")
            )
        assert refused.value.code == INVALID_REQUEST
        assert server.session(sid).delivery.turn_running
        model.gate.set()
        await first.wait_for(_idles(1))
        await other_conn.prompt(_prompt(sid, "two"))  # Joins with it
        await first.wait_for(_idles(2))
        assert len(server.session(sid).connections) == 2
        await other.wait_for(lambda c: c.text() == "reply 2")


async def test_clients_opening_a_stored_session_together_each_get_it_once(tmp_path: Any) -> None:
    model = _Gated(turns_before=9)
    async with _server(FunctionModel(stream_function=model), idle_timeout=0) as server:
        sid = await _stored(server, tmp_path)
        async with (
            server.connect() as (first_conn, first),
            server.connect() as (second_conn, second),
        ):
            await asyncio.gather(
                first_conn.resume_session(_resume(sid, str(tmp_path))),
                second_conn.resume_session(_resume(sid, str(tmp_path))),
            )
            assert len(server.session(sid).connections) == 2
    for client in (first, second):
        assert _user_texts_of(client) == ["hello"]
        assert client.text() == "reply 1"
        assert len(client.of(v2.ReplayComplete)) == 1


async def test_a_failed_restore_leaves_no_session_behind(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Gated(turns_before=9)
    async with _server(FunctionModel(stream_function=model), idle_timeout=0) as server:
        sid = await _stored(server, tmp_path)
        load_session = server.agent.load_session

        async def fails_once(session_id: str) -> Any:
            monkeypatch.setattr(server.agent, "load_session", load_session)
            await asyncio.sleep(0.05)  # The other client waits for it
            return None

        monkeypatch.setattr(server.agent, "load_session", fails_once)
        async with server.connect() as (first_conn, _), server.connect() as (second_conn, second):
            failed, _ = await asyncio.gather(
                first_conn.resume_session(_resume(sid, str(tmp_path))),
                second_conn.resume_session(_resume(sid, str(tmp_path))),
                return_exceptions=True,
            )
            assert isinstance(failed, RequestError)
            assert len(server.session(sid).connections) == 1
        assert _user_texts_of(second) == ["hello"]  # Restored for it, not half open
        assert second.text() == "reply 1"


@pytest.mark.parametrize("stored", [True, False], ids=["stored", "active"])
async def test_a_client_still_getting_the_replay_holds_up_nobody(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, stored: bool
) -> None:
    """A cancelled resume doesn't leave its connection attached either."""
    model = _Gated(turns_before=9)
    flushed = ACPSession.flushed
    slow: list[Any] = []

    async def first_one_never(self: ACPSession, handler: Any) -> None:
        slow[:] = slow or [handler]
        if handler is slow[0]:
            await asyncio.Event().wait()
        await flushed(self, handler)

    async with (
        _server(FunctionModel(stream_function=model), idle_timeout=0 if stored else 60) as server,
        server.connect() as (slow_conn, _),
        server.connect() as (conn, client),
    ):
        if stored:
            sid = await _stored(server, tmp_path)
        else:
            sid = (await _idle_detached(server, str(tmp_path))).session_id
        monkeypatch.setattr(ACPSession, "flushed", first_one_never)
        resuming = asyncio.create_task(slow_conn.resume_session(_resume(sid, str(tmp_path))))
        await _until(lambda: bool(slow))
        await asyncio.wait_for(conn.resume_session(_resume(sid, str(tmp_path))), TIMEOUT)
        session = server.session(sid)
        assert len(session.connections) == 2
        resuming.cancel()
        await _until(lambda: not session.is_attached(slow[0]))
        assert len(session.connections) == 1
        await conn.prompt(_prompt(sid, "next"))
        await client.wait_for(lambda c: _user_texts_of(c)[-1:] == ["next"])


async def test_the_setup_of_a_stored_session_does_not_wait_for_the_first_client(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with (
        _server(FunctionModel(stream_function=_Gated(turns_before=9)), idle_timeout=0) as server,
        server.connect() as (conn, client),
    ):
        sid = await _stored(server, tmp_path)
        flushing = asyncio.Event()

        async def never(self: ACPSession, handler: Any) -> None:
            flushing.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(ACPSession, "flushed", never)
        resuming = asyncio.create_task(conn.resume_session(_resume(sid, str(tmp_path))))
        await _wait(flushing)
        await client.wait_for(lambda c: bool(c.of(v2.AvailableCommandsUpdate)))
        resuming.cancel()


async def test_a_cancelled_prompt_does_not_leave_its_client_attached(tmp_path: Any) -> None:
    model = _Gated()
    async with (
        _server(FunctionModel(stream_function=model)) as server,
        server.connect() as (first_conn, first),
        server.connect() as (second_conn, _),
    ):
        sid = await _new(first_conn, tmp_path)
        await first_conn.prompt(_prompt(sid, "one"))
        await _wait(model.first_part_sent)
        session = server.session(sid)

        async def cancelled_prompt() -> None:
            waiting = session.delivery.waiting_queue
            prompt = asyncio.create_task(second_conn.prompt(_prompt(sid, "x", delivery="queue")))
            await _until(lambda: len(waiting) == 1 and len(session.connections) == 2)
            prompt.cancel()
            await _until(lambda: not waiting)
            await asyncio.sleep(0.05)

        await cancelled_prompt()
        assert len(session.connections) == 1  # It only joined with the prompt
        await second_conn.resume_session(_resume(sid, str(tmp_path), replay=False))
        await cancelled_prompt()
        assert len(session.connections) == 2  # It had joined before
        model.gate.set()
        await first.wait_for(_idles(1))
    assert model.calls == [["one"]]


async def test_a_cancelled_resume_keeps_a_client_that_joined_with_a_prompt(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    history = ACPSession.history
    reading = asyncio.Event()

    async def never(self: ACPSession) -> Any:
        reading.set()
        await asyncio.Event().wait()

    async with (
        _server(FunctionModel(stream_function=_Gated(turns_before=9))) as server,
        server.connect() as (conn, client),
    ):
        session = await _idle_detached(server, str(tmp_path))
        sid = session.session_id
        monkeypatch.setattr(ACPSession, "history", never)
        resuming = asyncio.create_task(conn.resume_session(_resume(sid, str(tmp_path))))
        await _wait(reading)
        monkeypatch.setattr(ACPSession, "history", history)
        await conn.prompt(_prompt(sid, "hi"))
        resuming.cancel()
        await client.wait_for(lambda c: c.text() == "reply 1")
        await asyncio.sleep(0.05)
        assert len(session.connections) == 1


async def test_a_session_that_fails_to_open_leaves_no_task(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fails(self: ACPSession) -> None:
        raise RuntimeError("no")

    monkeypatch.setattr(ACPSession, "initialize", fails)
    async with (
        _server(FunctionModel(stream_function=_Gated())) as server,
        server.connect() as (conn, _),
    ):
        with pytest.raises(RequestError):
            await _new(conn, tmp_path)
        assert not server.manager.active_sessions
        await _until(lambda: all(t.get_name() != "acp-session-outbox" for t in asyncio.all_tasks()))


# --- Leaving ---------------------------------------------------------------------------


async def test_the_idle_timeout_starts_when_the_last_client_leaves(tmp_path: Any) -> None:
    async with _server(FunctionModel(stream_function=_Gated()), idle_timeout=0.05) as server:
        async with server.connect() as (first_conn, _):
            sid = await _new(first_conn, tmp_path)
            async with server.connect() as (second_conn, _):
                await second_conn.resume_session(_resume(sid, str(tmp_path), replay=False))
            await _until(lambda: len(server.session(sid).connections) == 1)
            await asyncio.sleep(0.2)
            assert server.manager.get_session(sid) is not None
        await _until(lambda: server.manager.get_session(sid) is None)


async def test_close_leaves_the_session_to_the_others_and_the_last_one_ends_it(
    tmp_path: Any,
) -> None:
    model = _Gated()
    async with (
        _server(FunctionModel(stream_function=model)) as server,
        server.connect() as (first_conn, first),
        server.connect() as (second_conn, second),
    ):
        sid = await _new(first_conn, tmp_path)
        await second_conn.resume_session(_resume(sid, str(tmp_path), replay=False))
        await first_conn.prompt(_prompt(sid, "one"))
        await _wait(model.first_part_sent)
        session = server.session(sid)
        mine = asyncio.create_task(first_conn.prompt(_prompt(sid, "two", delivery="queue")))
        theirs = asyncio.create_task(second_conn.prompt(_prompt(sid, "three", delivery="queue")))
        await _until(lambda: len(session.delivery.waiting_queue) == 2)

        await first_conn.close_session(v2.CloseSessionRequest(session_id=sid))
        with pytest.raises(RequestError) as cancelled:
            await asyncio.wait_for(mine, TIMEOUT)
        assert cancelled.value.code == REQUEST_CANCELLED
        seen = len(first.log)
        assert isinstance(first.log[-1], v2.IdleStateSessionUpdate)  # Over for this one
        assert first.log[-1].stop_reason == "cancelled"
        assert session.delivery.turn_running  # Goes on for the other one
        model.gate.set()
        await asyncio.wait_for(theirs, TIMEOUT)
        await second.wait_for(_idles(3))  # On attaching, after "one", after "three"
        assert len(first.log) == seen
        assert model.calls == [["one"], ["three"]]

        await second_conn.close_session(v2.CloseSessionRequest(session_id=sid))
        assert server.manager.get_session(sid) is None


async def test_a_prompt_does_not_start_a_turn_while_its_client_leaves(tmp_path: Any) -> None:
    """The turn ends while the last updates for the leaving client are still written."""
    model = _Gated()
    async with (
        _server(FunctionModel(stream_function=model)) as server,
        server.connect() as (first_conn, first),
        server.connect() as (second_conn, _),
    ):
        sid = await _new(first_conn, tmp_path)
        await second_conn.resume_session(_resume(sid, str(tmp_path), replay=False))
        await first_conn.prompt(_prompt(sid, "one"))
        await _wait(model.first_part_sent)
        session = server.session(sid)
        prompt = asyncio.create_task(second_conn.prompt(_prompt(sid, "two", delivery="queue")))
        await _until(lambda: len(session.delivery.waiting_queue) == 1)
        written = asyncio.Event()
        leaving = session.connections[1]
        session._viewers[leaving].outbox.put(lambda: _wait(written))
        closing = asyncio.create_task(
            second_conn.close_session(v2.CloseSessionRequest(session_id=sid))
        )
        await _until(lambda: not session.is_attached(leaving))
        model.gate.set()
        await first.wait_for(_idles(1))
        written.set()
        await asyncio.wait_for(closing, TIMEOUT)
        with pytest.raises(RequestError) as cancelled:
            await asyncio.wait_for(prompt, TIMEOUT)
        assert cancelled.value.code == REQUEST_CANCELLED
        assert not session.delivery.turn_running
    assert model.calls == [["one"]]


async def test_a_prompt_overtaken_by_its_clients_close_is_cancelled(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Gated(turns_before=9)
    claiming, claimed = asyncio.Event(), asyncio.Event()

    class _SlowStore:
        @asynccontextmanager
        async def claim(self, *args: Any) -> AsyncGenerator[Any]:
            claiming.set()
            await _wait(claimed)
            yield SimpleNamespace(message_id=None, record=None)

    async with (
        _server(FunctionModel(stream_function=model)) as server,
        server.connect() as (first_conn, _),
        server.connect() as (second_conn, _),
    ):
        sid = await _new(first_conn, tmp_path)
        await second_conn.resume_session(_resume(sid, str(tmp_path), replay=False))
        monkeypatch.setattr(acp_agent, "idempotency_store", lambda storage: _SlowStore())
        prompt = asyncio.create_task(second_conn.prompt(_prompt(sid, "late")))
        await _wait(claiming)
        await second_conn.close_session(v2.CloseSessionRequest(session_id=sid))
        claimed.set()
        with pytest.raises(RequestError) as cancelled:
            await asyncio.wait_for(prompt, TIMEOUT)
        assert cancelled.value.code == REQUEST_CANCELLED
        assert not server.session(sid).delivery.turn_running
    assert not model.calls


@pytest.mark.parametrize("turn_ends", [False, True])
@pytest.mark.parametrize("outcome", [None, "not_inserted"])
async def test_a_steer_withdrawn_while_the_backend_takes_it_is_not_inserted(
    outcome: str | None, turn_ends: bool
) -> None:
    taking, taken = asyncio.Event(), asyncio.Event()
    revoked: list[str] = []

    async def revoke() -> bool:
        revoked.append("s1")
        return True

    async def steer(*args: Any, **kwargs: Any) -> Any:
        taking.set()
        await _wait(taken)
        return SimpleNamespace(outcome=outcome, steer_id="s1", withdraw=revoke)

    agent = SimpleNamespace(capabilities=SimpleNamespace(native_steer=True), steer=steer)
    session: Any = SimpleNamespace(agent=agent, _command_store_for=lambda name: None)
    queue = SessionDeliveryQueue("s")
    queue.turn_running = queue.agent_streaming = True
    pending = PendingPrompt(
        message_id="m",
        raw_blocks=[v2.TextContent(text="hi")],
        contents=["hi"],
        delivery="steer",
        record_claim=AsyncMock(),
    )
    queue.waiting_steers.append(pending)
    dispatching = asyncio.create_task(queue.dispatch_waiting_steers(session, AsyncMock()))
    await _wait(taking)
    await queue.withdraw([pending])
    if turn_ends:
        queue.reclaim_uninserted_steers()
    taken.set()
    await asyncio.wait_for(dispatching, TIMEOUT)
    assert pending.gone
    assert pending.inserted.is_set()
    assert not queue.waiting_steers
    assert not queue.in_flight_steers
    assert revoked == (["s1"] if outcome is None else [])


async def test_a_client_back_at_once_gets_the_end_of_its_last_stay_first(tmp_path: Any) -> None:
    async with _server(FunctionModel(stream_function=_Gated())) as server:
        session = await _idle_detached(server, str(tmp_path))
        handler: Any = _Handler()
        await server.manager.attach(session, _Handler())  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        await server.manager.attach(session, handler)
        handler.sent.clear()
        written = asyncio.Event()
        session._viewers[handler].outbox.put(lambda: _wait(written))
        session.delivery.turn_running = True
        leaving = asyncio.create_task(server.manager.leave(session, handler))
        await _until(lambda: not session.is_attached(handler))
        back = asyncio.create_task(server.manager.attach(session, handler))
        await _until(lambda: session.is_attached(handler))
        await asyncio.sleep(0.05)
        written.set()
        await asyncio.wait_for(asyncio.gather(leaving, back), TIMEOUT)
        session.delivery.turn_running = False
    kinds = (v2.IdleStateSessionUpdate, v2.RunningStateSessionUpdate)
    assert [type(u) for u in handler.sent if isinstance(u, kinds)] == list(kinds)


# --- Permission requests ----------------------------------------------------------------


async def test_the_first_answer_counts_and_withdraws_the_request_elsewhere(tmp_path: Any) -> None:
    ran: list[str] = []

    async def gated_tool() -> str:
        """Tool needing approval."""
        ran.append("ran")
        return "done"

    first, second = _User(), _User()
    async with (
        _server(
            FunctionModel(stream_function=_tool_model()),
            tools=[gated_tool],
            tool_confirmation_mode="always",
        ) as server,
        server.connect(first) as (first_conn, _),
        server.connect(second) as (second_conn, _),
    ):
        sid = await _new(first_conn, tmp_path)
        await second_conn.resume_session(_resume(sid, str(tmp_path), replay=False))
        await first_conn.prompt(_prompt(sid, "run it"))
        await asyncio.gather(_wait(first.asked), _wait(second.asked))
        assert not ran
        second.choose("allow_once")
        await _wait(first.withdrawn)
        await asyncio.gather(first.wait_for(_idles(1)), second.wait_for(_idles(2)))
    assert ran == ["ran"]
    assert not second.withdrawn.is_set()
    for client in (first, second):
        assert len(client.of(v2.RequestPermissionRequest)) == 1
        kinds = [type(u) for u in client.log if isinstance(u, v2.RunningStateSessionUpdate)]
        assert len(kinds) == 2  # Before the request and once it is answered
        assert len(client.of(v2.RequiresActionStateSessionUpdate)) == 1


async def test_a_pending_request_reaches_late_joiners_and_survives_leavers(tmp_path: Any) -> None:
    async with _server(FunctionModel(stream_function=_Gated())) as server:
        early, late = _User(), _User()
        async with server.connect(late) as (late_conn, _):
            async with server.connect(early) as (early_conn, _):
                sid = await _new(early_conn, tmp_path)
                session = server.session(sid)
                asking = asyncio.create_task(session.request_permission(_permission(sid)))
                await _wait(early.asked)
                await late_conn.resume_session(_resume(sid, str(tmp_path), replay=False))
                await _wait(late.asked)
                assert not early.withdrawn.is_set()  # Both have it now
            await _until(lambda: len(session.connections) == 1)
            assert not asking.done()
            late.choose("allow")
            response = await asyncio.wait_for(asking, TIMEOUT)
        assert response.outcome == v2.SelectedPermissionOutcome(option_id="allow")
        assert len(late.of(v2.RequestPermissionRequest)) == 1


async def test_closing_withdraws_the_request_before_the_response(tmp_path: Any) -> None:
    async with _server(FunctionModel(stream_function=_Gated())) as server:
        leaving, staying = _User(), _User()
        async with (
            server.connect(leaving) as (leaving_conn, _),
            server.connect(staying) as (staying_conn, _),
        ):
            sid = await _new(leaving_conn, tmp_path)
            await staying_conn.resume_session(_resume(sid, str(tmp_path), replay=False))
            asking = asyncio.create_task(server.session(sid).request_permission(_permission(sid)))
            await asyncio.gather(_wait(leaving.asked), _wait(staying.asked))
            await leaving_conn.close_session(v2.CloseSessionRequest(session_id=sid))
            await _wait(leaving.withdrawn)
            assert not staying.withdrawn.is_set()
            staying.choose("deny")
            await asyncio.wait_for(asking, TIMEOUT)


async def test_a_client_that_cannot_answer_does_not_answer_for_the_others(tmp_path: Any) -> None:
    unable = RequestError.method_not_found("session/request_permission")
    async with _server(FunctionModel(stream_function=_Gated())) as server:
        session = await _idle_detached(server, str(tmp_path))
        await server.manager.attach(session, _Handler(permission_error=unable))  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        user = _User()
        async with server.connect(user) as (conn, _):
            await conn.resume_session(_resume(session.session_id, str(tmp_path), replay=False))
            asking = asyncio.create_task(
                session.request_permission(_permission(session.session_id))
            )
            await _wait(user.asked)
            await asyncio.sleep(0.05)
            assert not asking.done()
            user.choose("allow")
            response = await asyncio.wait_for(asking, TIMEOUT)
        assert response.outcome == v2.SelectedPermissionOutcome(option_id="allow")
        await _until(lambda: len(session.connections) == 1)
        # Only the one that can't is left: its error is the outcome, not an endless wait
        with pytest.raises(RequestError):
            await asyncio.wait_for(
                session.request_permission(_permission(session.session_id)), TIMEOUT
            )


async def test_a_request_waits_when_its_last_able_client_leaves(tmp_path: Any) -> None:
    """A laptop goes to sleep while a watcher that can't answer stays: no answer yet."""
    unable = RequestError.method_not_found("session/request_permission")
    async with _server(FunctionModel(stream_function=_Gated())) as server:
        session = await _idle_detached(server, str(tmp_path))
        await server.manager.attach(session, _Handler(permission_error=unable))  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        user = _User()
        async with server.connect(user) as (conn, _):
            await conn.resume_session(_resume(session.session_id, str(tmp_path), replay=False))
            asking = asyncio.create_task(
                session.request_permission(_permission(session.session_id))
            )
            await _wait(user.asked)
        await _until(lambda: len(session.connections) == 1)
        await server.manager.attach(session, _Handler(permission_error=unable))  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        await asyncio.sleep(0.05)
        assert not asking.done()
        back = _User()
        async with server.connect(back) as (conn, _):
            await conn.resume_session(_resume(session.session_id, str(tmp_path), replay=False))
            await _wait(back.asked)
            back.choose("allow")
            response = await asyncio.wait_for(asking, TIMEOUT)
        assert response.outcome == v2.SelectedPermissionOutcome(option_id="allow")


async def test_a_request_only_watchers_are_left_with_times_out(tmp_path: Any) -> None:
    unable = RequestError.method_not_found("session/request_permission")
    async with _server(FunctionModel(stream_function=_Gated()), request_timeout=0.05) as server:
        session = await _idle_detached(server, str(tmp_path))
        await server.manager.attach(session, _Handler(permission_error=unable))  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        leaving = _Handler()
        await server.manager.attach(session, leaving)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        asking = asyncio.create_task(session.request_permission(_permission(session.session_id)))
        await asyncio.sleep(0.1)
        assert not asking.done()  # It is still being asked
        server.manager.detach(session, leaving)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        assert _denied(await asyncio.wait_for(asking, TIMEOUT))


async def test_a_client_that_cannot_be_asked_does_not_extend_the_wait() -> None:
    requests = ClientRequests(timeout=60)
    able: Any = object()
    unable: Any = object()
    asking = asyncio.create_task(
        requests.ask(AsyncMock(return_value="yes"), refusal="no", can_ask=lambda h: h is able)
    )
    await asyncio.sleep(0)
    [waiting] = requests._waiting
    deadline = waiting.deadline
    assert deadline is not None
    requests.attached(unable)
    requests.detached(unable)
    assert waiting.deadline is deadline
    requests.attached(able)
    assert await asyncio.wait_for(asking, TIMEOUT) == "yes"
    requests.close()
    assert await asyncio.wait_for(requests.ask(AsyncMock(), refusal="no"), TIMEOUT) == "no"


# --- Elicitations ------------------------------------------------------------------------


@pytest.mark.parametrize("answers", ["form", "choice"])
async def test_each_client_is_asked_in_the_form_it_supports(tmp_path: Any, answers: str) -> None:
    async with _server(FunctionModel(stream_function=_Gated())) as server:
        with_forms, without = _User(), _User()
        async with (
            server.connect(with_forms, capabilities=FORM) as (first_conn, _),
            server.connect(without) as (second_conn, _),
        ):
            sid = await _new(first_conn, tmp_path)
            await second_conn.resume_session(_resume(sid, str(tmp_path), replay=False))
            params = types.ElicitRequestFormParams(
                message="Sure?", requested_schema={"type": "boolean"}
            )
            provider = server.session(sid).input_provider
            asking = asyncio.create_task(provider.get_elicitation(params))
            await asyncio.gather(_wait(with_forms.asked), _wait(without.asked))
            if answers == "form":
                accepted = v2.AcceptElicitationResponse(content={"value": True})
                with_forms.answer.set_result(accepted)
            else:
                without.choose("true")
            result = await asyncio.wait_for(asking, TIMEOUT)
            await _wait((without if answers == "form" else with_forms).withdrawn)
    assert result == types.ElicitResult(action="accept", content={"value": True})
    assert [type(e) for e in with_forms.elicitations] == [v2.FormElicitationRequest]
    assert not with_forms.of(v2.RequestPermissionRequest)
    assert not without.elicitations
    assert len(without.of(v2.RequestPermissionRequest)) == 1


async def test_a_url_goes_to_the_clients_that_open_urls_and_completes_where_accepted(
    tmp_path: Any,
) -> None:
    async with _server(FunctionModel(stream_function=_Gated())) as server:
        users = [_User(), _User(), _User()]
        async with (
            server.connect(users[0], capabilities=URL) as (first_conn, _),
            server.connect(users[1], capabilities=URL) as (second_conn, _),
            server.connect(users[2]) as (third_conn, _),
        ):
            sid = await _new(first_conn, tmp_path)
            for conn in (second_conn, third_conn):
                await conn.resume_session(_resume(sid, str(tmp_path), replay=False))
            params = types.ElicitRequestURLParams(
                message="Log in", url="https://example.com", elicitation_id="e1"
            )
            provider = server.session(sid).input_provider
            asking = asyncio.create_task(provider.get_elicitation(params))
            await asyncio.gather(_wait(users[0].asked), _wait(users[1].asked))
            users[1].answer.set_result(v2.AcceptElicitationResponse())
            assert (await asyncio.wait_for(asking, TIMEOUT)) == types.ElicitResult(action="accept")
            await provider.elicitation_complete("e1")
            await _until(lambda: bool(users[1].completed))
            await asyncio.sleep(0.05)
    assert [user.completed for user in users] == [[], ["e1"], []]
    assert not users[2].asked.is_set()


async def test_a_url_accepted_at_the_same_time_completes_for_the_answer_that_counted(
    tmp_path: Any,
) -> None:
    accepted = asyncio.Event()

    class _Opener(_Handler):
        def __init__(self) -> None:
            super().__init__()
            self.client_capabilities = URL
            self.completed: list[str] = []

        async def create_elicitation(self, params: Any) -> v2.CreateElicitationResponse:
            await _wait(accepted)
            return v2.AcceptElicitationResponse()

        async def complete_elicitation(self, params: Any) -> None:
            self.completed.append(params.elicitation_id)

    async with _server(FunctionModel(stream_function=_Gated())) as server:
        session = await _idle_detached(server, str(tmp_path))
        openers: list[Any] = [_Opener(), _Opener()]
        for opener in openers:
            await server.manager.attach(session, opener)
        params = types.ElicitRequestURLParams(
            message="Log in", url="https://example.com", elicitation_id="e1"
        )
        asking = asyncio.create_task(session.input_provider.get_elicitation(params))
        await asyncio.sleep(0.1)
        accepted.set()
        await asyncio.wait_for(asking, TIMEOUT)
        await session.input_provider.elicitation_complete("e1")
        await _until(lambda: any(opener.completed for opener in openers))
        await asyncio.sleep(0.05)
        assert [opener.completed for opener in openers] == [["e1"], []]


# --- MCP servers of the clients ------------------------------------------------------------


class _Serving(_Handler):
    """A connection whose client can serve MCP servers."""

    def __init__(self) -> None:
        super().__init__()
        self.mcp_caller = object()
        self.conn = type("Conn", (), {"connection": object()})()


def _acp_server(server_id: str) -> v2.McpServerAcp:
    return v2.McpServerAcp(name="tools", server_id=server_id)


async def test_client_mcp_servers_follow_the_connections_that_serve_them(tmp_path: Any) -> None:
    async with _server(FunctionModel(stream_function=_Gated())) as server:
        session = await _idle_detached(server, str(tmp_path))
        old, new, watcher = _Serving(), _Serving(), _Handler()
        transport = AcpMcpTransport(old.mcp_caller, old.conn.connection, "s-old", "s")  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        session._acp_mcp_transports["tools"] = transport
        await session.attach(old, mcp_servers=[_acp_server("s-old")])  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        await session.attach(watcher)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        assert transport.connection is old.conn.connection  # A watcher takes nothing over
        # The same client on a new connection, while the old one still looks open
        await session.attach(new, mcp_servers=[_acp_server("s-new")])  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        assert (transport.connection, transport.server_id) == (new.conn.connection, "s-new")
        session.detach(new)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        assert (transport.connection, transport.server_id) == (old.conn.connection, "s-old")
        session.detach(old)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        assert transport.connection is None


# --- Over the wire, v1 and v2 --------------------------------------------------------------


@asynccontextmanager
async def _websocket_server(tmp_path: Any, tool: Callable[..., Any]) -> AsyncGenerator[str]:
    """An ``ACPServer`` whose agent calls ``tool`` once, after asking; yields its URL."""
    import socket

    from aclientp import WebSocketTransport

    from agentpool import Agent, AgentPool, AgentsManifest
    from agentpool_config.storage import SQLStorageConfig, StorageConfig
    from agentpool_server.acp_server import ACPServer
    from tests.servers.acp_server.test_v2_agent import _wait_for_ws

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
    url = f"ws://127.0.0.1:{port}"
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'sessions.db'}"
    storage = StorageConfig(providers=[SQLStorageConfig(url=db_url)])
    async with AgentPool(AgentsManifest(storage=storage)) as pool:
        agent = Agent(
            name="a",
            model=FunctionModel(stream_function=_tool_model()),
            tools=[tool],
            tool_confirmation_mode="always",
            agent_pool=pool,
        )
        pool.register("a", agent)
        transport = WebSocketTransport(host="127.0.0.1", port=port)
        async with ACPServer(pool, transport=transport, load_skills=False) as server:
            serving = asyncio.create_task(server.start())
            try:
                await _wait_for_ws(url)
                yield url
            finally:
                server._shutdown_event.set()
                await asyncio.wait_for(serving, TIMEOUT)


class _V1User(NoOpClient):
    """A v1 client whose user never answers a permission request."""

    def __init__(self) -> None:
        super().__init__()
        self.asked = asyncio.Event()
        self.withdrawn = asyncio.Event()

    async def request_permission(
        self, params: v1.RequestPermissionRequest
    ) -> v1.RequestPermissionResponse:
        self.asked.set()
        try:
            await asyncio.Event().wait()
        finally:
            self.withdrawn.set()
        raise AssertionError


async def test_v1_and_v2_clients_share_a_session_over_websockets(tmp_path: Any) -> None:
    """A v1 client starts a turn; v2 clients watch, one approves the tool and one leaves."""
    ran: list[str] = []

    async def gated_tool() -> str:
        """Tool needing approval."""
        ran.append("ran")
        return "done"

    async with (
        _websocket_server(tmp_path, gated_tool) as url,
        connect_remote_transport(url) as (reader1, writer1),
        connect_remote_transport(url) as (reader2, writer2),
        connect_remote_transport(url) as (reader3, writer3),
    ):
        old, phone, watcher = _V1User(), _User(), _User()
        old_conn = V1ClientSideConnection(lambda _: old, writer1, reader1)
        phone_conn = ClientSideConnection(phone, writer2, reader2)
        watcher_conn = ClientSideConnection(watcher, writer3, reader3)
        await old_conn.initialize(v1.InitializeRequest(protocol_version=1))
        info = v2.Implementation(name="t", version="1")
        for conn in (phone_conn, watcher_conn):
            await conn.initialize(v2.InitializeRequest(protocol_version=2, info=info))
        new = v1.NewSessionRequest(cwd=str(tmp_path), mcp_servers=[])
        sid = (await old_conn.new_session(new)).session_id
        prompt = v1.PromptRequest(session_id=sid, prompt=[v1.TextContentBlock(text="run it")])
        turn = asyncio.create_task(old_conn.prompt(prompt))
        await _wait(old.asked)
        for conn in (phone_conn, watcher_conn):
            await conn.resume_session(_resume(sid, str(tmp_path)))
        await asyncio.gather(_wait(phone.asked), _wait(watcher.asked))
        assert _user_texts_of(phone) == ["run it"]
        await watcher_conn.close_session(v2.CloseSessionRequest(session_id=sid))
        await _wait(watcher.withdrawn)
        phone.choose("allow_once")
        await _wait(old.withdrawn)
        answer = await asyncio.wait_for(turn, TIMEOUT)
        assert answer.stop_reason == "end_turn"
        await phone.wait_for(_idles(1))
        assert phone.text() == "finished"
        assert not watcher.text()
        for client_conn in (old_conn, phone_conn, watcher_conn):
            await client_conn.close()
    assert ran == ["ran"]


class _V1Watcher(NoOpClient):
    """A v1 client that records the messages it is shown."""

    def __init__(self) -> None:
        super().__init__()
        self.shown: list[tuple[str, str]] = []

    async def session_update(self, params: v1.SessionNotification) -> None:
        match params.update:
            case v1.UserMessageChunk(content=v1.TextContentBlock(text=text)):
                self.shown.append(("user", text))
            case v1.AgentMessageChunk(content=v1.TextContentBlock(text=text)):
                self.shown.append(("agent", text))


@asynccontextmanager
async def _connect_v1(
    server: _Server, client: NoOpClient
) -> AsyncGenerator[V1ClientSideConnection]:
    """A v1 client's connection to ``server``'s sessions."""
    to_agent_send, to_agent_recv = anyio.create_memory_object_stream[bytes](500)
    to_client_send, to_client_recv = anyio.create_memory_object_stream[bytes](500)
    agent_conn = RoutedAgentConnection(
        _Writer(to_client_send),
        _Reader(to_agent_recv),
        v2=lambda c: AgentPoolACPAgent(
            c, default_agent=server.agent, load_skills=False, sessions=server.manager
        ),
    )
    conn = V1ClientSideConnection(lambda _: client, _Writer(to_agent_send), _Reader(to_client_recv))
    await conn.initialize(v1.InitializeRequest(protocol_version=1))
    try:
        yield conn
    finally:
        await conn.close()
        await agent_conn.close()


async def _new_v1(conn: V1ClientSideConnection, cwd: Any) -> str:
    params = v1.NewSessionRequest(cwd=str(cwd), mcp_servers=[])
    return (await conn.new_session(params)).session_id


def _v1_prompt(session_id: str, text: str) -> v1.PromptRequest:
    return v1.PromptRequest(session_id=session_id, prompt=[v1.TextContentBlock(text=text)])


async def test_a_v1_client_sees_the_prompts_of_others_but_not_its_own(tmp_path: Any) -> None:
    model = _Gated()
    old = _V1Watcher()
    async with (
        _server(FunctionModel(stream_function=model)) as server,
        server.connect() as (conn, _),
        _connect_v1(server, old) as old_conn,
    ):
        sid = await _new_v1(old_conn, tmp_path)
        await conn.prompt(_prompt(sid, "theirs"))
        await _wait(model.first_part_sent)
        mine = asyncio.create_task(old_conn.prompt(_v1_prompt(sid, "mine")))
        await _until(lambda: bool(server.session(sid).delivery.in_flight_steers))
        model.gate.set()
        answer = await asyncio.wait_for(mine, TIMEOUT)
        assert answer.stop_reason == "end_turn"
        # Answered after its own turn, not with the end of the other client's
        assert old.shown == [
            ("user", "theirs"),
            ("agent", "first part. "),
            ("agent", "second part."),
            ("agent", "reply 2"),
        ]


async def test_a_v1_client_that_closes_mid_turn_gets_its_prompt_answered(tmp_path: Any) -> None:
    """Its ``session/prompt`` waits for an ``idle`` it would not get after leaving."""
    model = _Gated()
    async with (
        _server(FunctionModel(stream_function=model)) as server,
        server.connect() as (conn, _),
        _connect_v1(server, NoOpClient()) as old_conn,
    ):
        sid = await _new_v1(old_conn, tmp_path)
        turn = asyncio.create_task(old_conn.prompt(_v1_prompt(sid, "one")))
        await _wait(model.first_part_sent)
        await conn.resume_session(_resume(sid, str(tmp_path), replay=False))
        await old_conn.close_session(v1.CloseSessionRequest(session_id=sid))
        answer = await asyncio.wait_for(turn, TIMEOUT)
        assert answer.stop_reason == "cancelled"
        assert server.session(sid).delivery.turn_running
        model.gate.set()
