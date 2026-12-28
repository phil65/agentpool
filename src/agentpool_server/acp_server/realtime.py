"""Voice calls over ACP, as an extension: ``_agentpool/realtime/*``.

ACP has no voice. An agent that can talk (``capabilities.realtime``, e.g. Codex) is announced
in ``initialize``: ``agentCapabilities._meta.agentpool.realtime.transports`` is
``["webrtc"]``. Only the signaling goes through the connection; the audio flows between the
client and the agent's backend.

- Request ``_agentpool/realtime/start`` ``{sessionId, sdp}``: the client's WebRTC offer (an
  audio track and a data channel ``oai-events``). Answered with ``{sdp}``, the answer.
- Request ``_agentpool/realtime/stop`` ``{sessionId}``: hang up. Answered with ``{}``.
- Notification ``_agentpool/realtime/event`` ``{sessionId, event}`` to the client that
  called: ``{type: "transcript", role, text, final}`` (pieces, then the whole text with
  ``final``), ``{type: "error", message}``, ``{type: "closed", reason}`` (the last one).

What the user asks for in the call runs as turns of the session, with the updates and
permission requests of any other turn. A session has one call; it ends with the connection
that started it.
"""

import asyncio
from dataclasses import asdict
from functools import partial
from typing import TYPE_CHECKING, Any

from aclientp.exceptions import RequestError
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic.alias_generators import to_camel

from agentpool.agents.realtime import RealtimeClosed, RealtimeFailure
from agentpool.log import get_logger
from agentpool.utils.streams.helpers import closing


if TYPE_CHECKING:
    from agentpool.agents.capabilities import AgentCapabilities
    from agentpool.agents.realtime import RealtimeCall, RealtimeEvent
    from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent
    from agentpool_server.acp_server.session import ACPSession


logger = get_logger(__name__)

START = "_agentpool/realtime/start"
STOP = "_agentpool/realtime/stop"
EVENT = "_agentpool/realtime/event"


class _Params(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class StartRealtimeParams(_Params):
    """Parameters of ``_agentpool/realtime/start``."""

    session_id: str
    sdp: str = Field(min_length=1)


class StopRealtimeParams(_Params):
    """Parameters of ``_agentpool/realtime/stop``."""

    session_id: str


def parse_params[TParams: BaseModel](model: type[TParams], params: Any) -> TParams:
    """``params`` as ``model``.

    Raises:
        RequestError: They aren't valid (``invalid_params``)
    """
    try:
        return model.model_validate(params)
    except ValidationError as exc:
        raise RequestError.invalid_params({"details": str(exc)}) from exc


def realtime_meta(capabilities: AgentCapabilities) -> dict[str, Any] | None:
    """What ``agentCapabilities._meta`` tells about voice calls (None: there are none)."""
    if not capabilities.realtime:
        return None
    return {"agentpool": {"realtime": {"transports": ["webrtc"]}}}


class SessionRealtime:
    """The voice call of an ACP session, if one is in progress."""

    def __init__(self, session: ACPSession) -> None:
        self._session = session
        self._lock = asyncio.Lock()
        """Held while a call starts or stops."""
        self._call: RealtimeCall | None = None
        self._caller: AgentPoolACPAgent | None = None
        self._reader: asyncio.Task[None] | None = None

    @property
    def active(self) -> bool:
        """Whether a call is in progress."""
        return self._call is not None

    async def start(self, caller: AgentPoolACPAgent, offer: str) -> str:
        """Start a call for the client of ``caller``; returns the SDP answer.

        Raises:
            RequestError: The agent can't talk, didn't take the call, or is in one already
        """
        from agentpool.sessions.environment import use_session_environment

        session = self._session
        async with self._lock:
            agent = session.agent  # Not before: a switch hangs up first
            if not agent.capabilities.realtime:
                raise RequestError.method_not_found(START)
            if self._call is not None:
                raise RequestError.invalid_request({"details": "The session is in a call already"})
            pool_session = await session.pool_session()
            try:
                with use_session_environment(session.environment), agent.use_session(pool_session):
                    call = await agent.start_realtime(
                        offer, input_provider=session.input_provider, deps=session
                    )
            except Exception as exc:
                session.log.exception("Failed to start a voice call")
                raise RequestError.internal_error({"details": str(exc)}) from exc
            self._call, self._caller = call, caller
            self._reader = asyncio.create_task(self._read(call, caller), name="acp-realtime")
            if session.closed or not session.is_attached(caller):  # Meanwhile
                await self._hang_up()
                raise RequestError.invalid_request({"details": "The session was closed"})
        return call.answer

    async def stop(self) -> None:
        """Hang up, if a call is in progress (or starting).

        Goes on when the one who asked for it doesn't wait any more.
        """

        async def hang_up() -> None:
            async with self._lock:
                await self._hang_up()

        await asyncio.shield(self._session.tasks.create_task(hang_up(), name="acp-realtime-stop"))

    async def caller_left(self, caller: AgentPoolACPAgent) -> None:
        """Hang up if ``caller``'s connection, which left the session, made the call."""
        async with self._lock:
            if self._caller is caller:
                await self._hang_up()

    async def _hang_up(self) -> None:
        if (call := self._call) is None:
            return
        self._call = self._caller = None
        try:
            await call.stop()
        except Exception:
            self._session.log.exception("Failed to hang up")
            if self._reader is not None:  # Nothing may end it
                self._reader.cancel()
        if (reader := self._reader) is not None:  # It ends with the call's last event
            self._reader = None
            await asyncio.wait([reader])

    async def _read(self, call: RealtimeCall, caller: AgentPoolACPAgent) -> None:
        closed = RealtimeClosed()
        try:
            async with closing(call.events()) as events:
                async for event in events:
                    if isinstance(event, RealtimeClosed):
                        closed = event
                        break
                    self._send(caller, event)
        except Exception as exc:
            self._session.log.exception("A voice call failed")
            self._send(caller, RealtimeFailure(message=str(exc)))
        finally:
            if self._call is call:  # It ended by itself: nobody hangs up
                await self._release(call)
            self._send(caller, closed)

    async def _release(self, call: RealtimeCall) -> None:
        """Let the agent clean up a call that ended; then the session can have another."""
        try:
            await call.stop()
        except Exception:
            self._session.log.exception("Failed to clean up a voice call")
        finally:
            if self._call is call:  # Else someone hung up meanwhile
                self._call = self._caller = self._reader = None

    def _send(self, caller: AgentPoolACPAgent, event: RealtimeEvent) -> None:
        """Queue an event for the caller, in order with the session's updates."""
        if (viewer := self._session.viewer(caller)) is None:
            return
        params: dict[str, Any] = {"sessionId": self._session.session_id, "event": asdict(event)}
        viewer.outbox.put(partial(caller.conn.ext_notification, EVENT, params))
