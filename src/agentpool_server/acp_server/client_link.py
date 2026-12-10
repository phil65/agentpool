"""What a session keeps for the connection it is attached to, or the next one.

Sessions outlive their connection (``DETACHED_SESSIONS.md``): a running turn goes on
while no client is attached. Three things bridge the gap:

- :class:`Outbox`: what the session sends to its connection, written by a task of its
  own, so a client that stops reading never stalls the turn or a takeover.
- :class:`TurnBuffer`: the running turn's updates, numbered, so a connection that
  attaches mid-turn gets the part it missed (the stored history has only finished turns).
- :class:`ClientRequests`: permission requests and elicitations waiting for the user.
  They are sent to the attached connection, sent again to the next one when it goes away
  before answering, and refused once no connection answered for ``timeout`` seconds.
"""

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from aclientp.schema import v2

    from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent


logger = get_logger(__name__)

DEFAULT_REQUEST_TIMEOUT = 86400.0
"""Seconds a request waits without a connection before it is refused (24 hours)."""

SEND_TIMEOUT = 60.0
"""Seconds one write to the client may take before its connection counts as gone (like
aclientp's ``max_output_stall``: a client that takes nothing that long isn't reading)."""

type LostCallback = Callable[[AgentPoolACPAgent], None]


class Outbox:
    """What a session sends to its attached connection, written in order by one task.

    Senders only enqueue (synchronously, so the order is the order of the calls): a
    client that stops reading (a sleeping laptop, a half-open TCP connection) stalls
    this task only, not the turn or a takeover. A write that fails, or takes longer than
    ``SEND_TIMEOUT``, ends the outbox and reports the connection lost (``on_lost``).
    """

    def __init__(self, handler: AgentPoolACPAgent, *, on_lost: LostCallback) -> None:
        self.handler = handler
        self.failed = False
        """No more writes: the connection failed or the outbox was closed."""
        self._on_lost = on_lost
        self._queue: asyncio.Queue[Callable[[], Awaitable[None]] | asyncio.Future[None] | None]
        self._queue = asyncio.Queue()
        self._task = asyncio.create_task(self._run(), name="acp-session-outbox")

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
        if self._task is not asyncio.current_task():
            self._task.cancel()
        self._fail_queued()

    def _fail_queued(self) -> None:
        while not self._queue.empty():
            item = self._queue.get_nowait()
            if isinstance(item, asyncio.Future) and not item.done():
                item.set_exception(ConnectionError("The session's connection is gone"))

    async def _run(self) -> None:
        try:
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
    refusal: Any
    result: asyncio.Future[Any]
    handler: AgentPoolACPAgent | None = None
    """The connection the request was sent to (its answer resolves ``result``)."""
    attempt: asyncio.Task[None] | None = None
    deadline: asyncio.TimerHandle | None = field(default=None, repr=False)

    def stop_attempt(self) -> None:
        if self.attempt is not None and not self.attempt.done():
            self.attempt.cancel()  # Withdraws it there (`$/cancel_request`)
        self.attempt = None
        self.handler = None

    def stop_deadline(self) -> None:
        if self.deadline is not None:
            self.deadline.cancel()
            self.deadline = None


class ClientRequests:
    """Requests of one session to its client that wait for the user."""

    def __init__(
        self,
        *,
        timeout: float = DEFAULT_REQUEST_TIMEOUT,
        on_lost: LostCallback = lambda handler: None,
    ) -> None:
        self.timeout = timeout
        """Seconds a request may wait while no connection is attached."""
        self._on_lost = on_lost
        """Told when a request finds its connection gone (before the disconnect is)."""
        self._waiting: list[_Request] = []

    def __len__(self) -> int:
        return len(self._waiting)

    async def ask[T](
        self,
        send: Callable[[AgentPoolACPAgent], Awaitable[T]],
        *,
        refusal: T,
        handler: AgentPoolACPAgent | None,
    ) -> T:
        """Send a request to ``handler`` (or the next attached connection) and wait.

        Args:
            send: Sends the request to a connection and returns its answer
            refusal: The answer once no connection answered within ``timeout``
            handler: The attached connection, None while detached
        """
        request = _Request(send, refusal, asyncio.get_running_loop().create_future())
        self._waiting.append(request)
        try:
            if handler is None:
                self._arm(request)
            else:
                self._start(request, handler)
            return await request.result  # type: ignore[no-any-return]
        finally:
            self._waiting.remove(request)
            request.stop_attempt()
            request.stop_deadline()

    def attached(self, handler: AgentPoolACPAgent) -> None:
        """A connection attached: it gets every waiting request (the ones it has keep on)."""
        for request in self._waiting:
            request.stop_deadline()
            if request.handler is not handler:
                request.stop_attempt()
                self._start(request, handler)

    def detached(self) -> None:
        """The connection went away: the requests wait for the next one, until the timeout."""
        for request in self._waiting:
            request.stop_attempt()
            self._arm(request)

    def close(self) -> None:
        """The session closed: every waiting request is refused (withdrawn from the client)."""
        for request in list(self._waiting):
            request.stop_attempt()
            request.stop_deadline()
            if not request.result.done():
                request.result.set_result(request.refusal)

    def _start(self, request: _Request, handler: AgentPoolACPAgent) -> None:
        request.handler = handler
        request.attempt = asyncio.create_task(self._attempt(request, handler))

    async def _attempt(self, request: _Request, handler: AgentPoolACPAgent) -> None:
        try:
            answer = await request.send(handler)
        except ConnectionError:  # The connection is gone: the next one gets the request
            logger.debug("Connection lost while a request waited for the user")
            # A failed write is not a disconnect (aclientp notices only EOF): say so,
            # and wait with the timeout running, as for a detached session
            request.attempt = None
            request.handler = None
            self._on_lost(handler)
            if request.handler is None and request.deadline is None:
                self._arm(request)
            return
        except Exception as exc:  # noqa: BLE001 - the asker raises it, as without detaching
            if not request.result.done():
                request.result.set_exception(exc)
            return
        if not request.result.done():
            request.result.set_result(answer)

    def _arm(self, request: _Request) -> None:
        if request.deadline is not None:
            return

        def refuse() -> None:
            request.deadline = None
            if not request.result.done():
                logger.info("Refusing a request no connection answered", timeout=self.timeout)
                request.result.set_result(request.refusal)

        request.deadline = asyncio.get_running_loop().call_later(self.timeout, refuse)
