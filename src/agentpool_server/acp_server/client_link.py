"""What a session keeps for the connections attached to it, or the next one.

A session can have several connections at once (``MULTI_CLIENT.md``), and it outlives
them (``DETACHED_SESSIONS.md``): a running turn goes on while no client is attached.

- :class:`Outbox`: what the session sends to one connection, written by a task of its
  own, so a client that stops reading stalls neither the turn nor the other clients.
- :class:`Viewer`: an attached connection: its outbox and the MCP servers it serves.
- :class:`TurnBuffer`: the running turn's updates, numbered, so a connection that
  attaches mid-turn gets the part it missed (the stored history has only finished turns).
- :class:`ClientRequests`: permission requests and elicitations waiting for the user.
  Every attached connection gets them, and the ones attaching later; the first answer
  counts and withdraws them from the others. They are refused once no connection that
  could answer was attached for ``timeout`` seconds.
"""

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from aclientp.schema import v2

    from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent


logger = get_logger(__name__)

DEFAULT_REQUEST_TIMEOUT = 86400.0
"""Seconds a request waits without a connection before it is refused (24 hours)."""

SEND_TIMEOUT = 60.0
"""Seconds one write to the client may take before its connection counts as gone (like
aclientp's ``max_output_stall``: a client that takes nothing that long isn't reading)."""

type LostCallback = Callable[[AgentPoolACPAgent], None]


@dataclass(frozen=True)
class ElicitationFallback:
    """An elicitation as a permission request, for clients that don't support its mode."""

    request: v2.RequestPermissionRequest
    answer: Callable[[v2.RequestPermissionResponse], v2.CreateElicitationResponse]
    """The elicitation's answer that a choice stands for."""


class Outbox:
    """What a session sends to one attached connection, written in order by one task.

    Senders only enqueue (synchronously, so the order is the order of the calls): a
    client that stops reading (a sleeping laptop, a half-open TCP connection) stalls
    this task only, not the turn or the other connections. A write that fails, or takes longer than
    ``SEND_TIMEOUT``, ends the outbox and reports the connection lost (``on_lost``).
    """

    def __init__(
        self,
        handler: AgentPoolACPAgent,
        *,
        on_lost: LostCallback,
        after: asyncio.Task[None] | None = None,
    ) -> None:
        """Start writing to ``handler`` (once ``after``, the task of its last outbox, is done)."""
        self.handler = handler
        self.failed = False
        """No more writes: the connection failed or the outbox was closed."""
        self._on_lost = on_lost
        self._queue: asyncio.Queue[Callable[[], Awaitable[None]] | asyncio.Future[None] | None]
        self._queue = asyncio.Queue()
        self.task = asyncio.create_task(self._run(after), name="acp-session-outbox")

    def put(self, send: Callable[[], Awaitable[None]]) -> None:
        """Write ``send()`` after everything put before it."""
        if not self.failed:
            self._queue.put_nowait(send)

    def written(self) -> asyncio.Future[None]:
        """Done once everything put so far is written (``ConnectionError``: it won't be)."""
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        if self.failed:
            future.set_exception(ConnectionError("The session's connection is gone"))
        else:
            self._queue.put_nowait(future)
        return future

    def end(self) -> asyncio.Future[None]:
        """Write what is queued, then stop; done once written."""
        written = self.written()
        if not self.failed:
            self._queue.put_nowait(None)
        self.failed = True
        return written

    def close(self) -> None:
        """Stop now, dropping what is not written yet (the connection gets nothing more)."""
        self.failed = True
        if self.task is not asyncio.current_task():
            self.task.cancel()
        self._fail_queued()

    def _fail_queued(self) -> None:
        while not self._queue.empty():
            item = self._queue.get_nowait()
            if isinstance(item, asyncio.Future) and not item.done():
                item.set_exception(ConnectionError("The session's connection is gone"))

    async def _run(self, after: asyncio.Task[None] | None) -> None:
        try:
            if after is not None:
                await asyncio.wait({after})
            while (item := await self._queue.get()) is not None:
                if isinstance(item, asyncio.Future):
                    if not item.done():
                        item.set_result(None)
                    continue
                try:
                    async with asyncio.timeout(SEND_TIMEOUT):
                        await item()
                except (ConnectionError, TimeoutError) as exc:
                    logger.info("The session's connection is gone", error=repr(exc))
                    self.failed = True
                    self._on_lost(self.handler)
                    return
                except Exception:  # Not this connection's fault (e.g. unserializable)
                    logger.exception("Failed to send to the client")
        finally:
            self.failed = True
            self._fail_queued()


class Viewer:
    """A connection attached to a session: it gets the session's updates and requests."""

    def __init__(
        self,
        handler: AgentPoolACPAgent,
        *,
        on_lost: LostCallback,
        after: asyncio.Task[None] | None = None,
    ) -> None:
        self.handler = handler
        self.outbox = Outbox(handler, on_lost=on_lost, after=after)
        self.acp_mcp_servers: Mapping[str, str] = {}
        """The MCP-over-ACP servers its client offers for the session (name -> ``serverId``)."""
        self.confirmed = False
        """Whether its client knows that it is attached: a request that attached it
        succeeded. Until then a failed one detaches it again."""


class TurnBuffer:
    """The updates of the running turn (its own and its child sessions'), numbered."""

    def __init__(self) -> None:
        self.active = False
        """Whether a turn runs: from the insertion of its prompt until it is stored."""
        self.history_mark: int | None = None
        """How many chat messages the history held when the turn started (None: unknown
        yet, the history has not changed since the prompt was inserted). The turn's own
        messages enter the history shortly before it ends: a replay stops at the mark."""
        self._entries: list[tuple[int, v2.UpdateSessionNotification]] = []
        self._seq = 0

    def start(self) -> None:
        """A turn starts: keep its updates from here on."""
        self.active = True
        self.history_mark = None
        self._entries.clear()

    def stop(self) -> None:
        """The turn is stored: a replay finds it in the history."""
        self.active = False
        self.history_mark = None
        self._entries.clear()

    def add(self, notification: v2.UpdateSessionNotification) -> None:
        if self.active:
            self._seq += 1
            self._entries.append((self._seq, notification))

    @property
    def entries(self) -> list[v2.UpdateSessionNotification]:
        """The updates of the running turn so far, in the order they were sent."""
        return [notification for _, notification in self._entries]


@dataclass(eq=False)
class _Request:
    send: Callable[[AgentPoolACPAgent], Awaitable[Any]]
    can_ask: Callable[[AgentPoolACPAgent], bool]
    refusal: Any
    result: asyncio.Future[Any]
    attempts: dict[AgentPoolACPAgent, asyncio.Task[None]] = field(default_factory=dict)
    """The connections being asked (their answer resolves ``result``)."""
    error: Exception | None = None
    """How the last connection that was asked and could not answer failed."""
    waits: bool = False
    """Asked while no connection was attached, or lost one that was being asked: it waits
    for the next one that can answer, whatever the attached ones can do."""
    deadline: asyncio.TimerHandle | None = field(default=None, repr=False)

    def stop_attempt(self, handler: AgentPoolACPAgent) -> asyncio.Task[None] | None:
        attempt = self.attempts.pop(handler, None)
        if attempt is not None:
            attempt.cancel()  # Withdraws it there (`$/cancel_request`)
        return attempt

    def stop_attempts(self) -> None:
        for handler in list(self.attempts):
            self.stop_attempt(handler)

    def stop_deadline(self) -> None:
        if self.deadline is not None:
            self.deadline.cancel()
            self.deadline = None

    def resolve(self, answer: Any) -> None:
        if not self.result.done():
            self.result.set_result(answer)


class ClientRequests:
    """Requests of one session that wait for the user, at any of its connections.

    A request goes to every attached connection. The first answer counts, whatever it
    is; the others get ``$/cancel_request``. A connection that fails to answer (an error,
    a capability it lacks) is no answer while another one can still give one. When none is
    left, the request fails if every client failed it, but waits for the next client if one
    that was being asked went away (a laptop that sleeps must not deny a tool call).
    """

    def __init__(
        self,
        *,
        timeout: float = DEFAULT_REQUEST_TIMEOUT,
        on_lost: LostCallback = lambda handler: None,
    ) -> None:
        self.timeout = timeout
        """Seconds a request may wait while no attached connection is being asked."""
        self._on_lost = on_lost
        """Told when a request finds its connection gone (before the disconnect is)."""
        self._waiting: list[_Request] = []
        self._handlers: list[AgentPoolACPAgent] = []
        """The attached connections."""
        self._closed = False

    def __len__(self) -> int:
        return len(self._waiting)

    async def ask[T](
        self,
        send: Callable[[AgentPoolACPAgent], Awaitable[T]],
        *,
        refusal: T,
        can_ask: Callable[[AgentPoolACPAgent], bool] = lambda handler: True,
    ) -> T:
        """Send a request to every attached connection (or the next one) and wait.

        Args:
            send: Sends the request to a connection and returns its answer
            refusal: The answer if no attached client can be asked, once none that can
                was attached for ``timeout``, or when the session closes
            can_ask: Whether a connection's client can show the request

        Raises:
            Exception: Every attached connection failed to answer (the last one's error)
        """
        if self._closed:
            return refusal
        request = _Request(send, can_ask, refusal, asyncio.get_running_loop().create_future())
        self._waiting.append(request)
        try:
            for handler in filter(can_ask, self._handlers):
                self._start(request, handler)
            self._settle(request)
            return await request.result  # type: ignore[no-any-return]
        finally:
            self._waiting.remove(request)
            request.stop_attempts()
            request.stop_deadline()

    def attached(self, handler: AgentPoolACPAgent) -> None:
        """A connection attached: it gets every waiting request (the ones it has keep on)."""
        if handler not in self._handlers:
            self._handlers.append(handler)
        for request in self._waiting:
            if handler not in request.attempts and request.can_ask(handler):
                request.stop_deadline()
                self._start(request, handler)

    def detached(self, handler: AgentPoolACPAgent) -> list[asyncio.Task[None]]:
        """A connection went away: the others keep its requests, or the next one gets them.

        Returns:
            The withdrawals of its requests: done once ``$/cancel_request`` is sent
        """
        if handler in self._handlers:
            self._handlers.remove(handler)
        withdrawals = []
        for request in self._waiting:
            if (attempt := request.stop_attempt(handler)) is not None:
                request.waits = True
                withdrawals.append(attempt)
            self._settle(request)
        return withdrawals

    def close(self) -> None:
        """The session closed: every request is refused (waiting ones are withdrawn)."""
        self._closed = True
        self._handlers.clear()
        for request in list(self._waiting):
            request.stop_attempts()
            request.stop_deadline()
            request.resolve(request.refusal)

    def _start(self, request: _Request, handler: AgentPoolACPAgent) -> None:
        request.attempts[handler] = asyncio.create_task(self._attempt(request, handler))

    async def _attempt(self, request: _Request, handler: AgentPoolACPAgent) -> None:
        try:
            answer = await request.send(handler)
        except ConnectionError:  # The connection is gone: the others or the next one answer
            logger.debug("Connection lost while a request waited for the user")
            request.attempts.pop(handler, None)
            request.waits = True
            # A failed write is not a disconnect (aclientp notices only EOF): say so
            self._on_lost(handler)
            self.detached(handler)  # Settles the request, as for any that went away
        except Exception as exc:  # noqa: BLE001 - the asker raises it if nobody else answers
            request.attempts.pop(handler, None)
            request.error = exc
            self._settle(request)
        else:
            request.resolve(answer)

    def _settle(self, request: _Request) -> None:
        """What happens to a request that no attached connection is being asked (any more)."""
        if request.attempts or request.result.done():
            return
        if request.waits or not self._handlers:  # For the next connection, or the timeout
            request.waits = True
            self._arm(request)
        elif request.error is not None:
            request.result.set_exception(request.error)
        else:  # The clients still attached can't show it
            request.resolve(request.refusal)

    def _arm(self, request: _Request) -> None:
        if request.deadline is not None:
            return

        def refuse() -> None:
            request.deadline = None
            if not request.result.done():
                logger.info("Refusing a request no connection answered", timeout=self.timeout)
                request.result.set_result(request.refusal)

        request.deadline = asyncio.get_running_loop().call_later(self.timeout, refuse)
