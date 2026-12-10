"""What a session keeps for the connection it is attached to, or the next one.

Sessions outlive their connection (``DETACHED_SESSIONS.md``): a running turn goes on
while no client is attached. Two things bridge the gap:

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

    def __init__(self, *, timeout: float = DEFAULT_REQUEST_TIMEOUT) -> None:
        self.timeout = timeout
        """Seconds a request may wait while no connection is attached."""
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

    def _start(self, request: _Request, handler: AgentPoolACPAgent) -> None:
        request.handler = handler
        request.attempt = asyncio.create_task(self._attempt(request, handler))

    async def _attempt(self, request: _Request, handler: AgentPoolACPAgent) -> None:
        try:
            answer = await request.send(handler)
        except ConnectionError:  # The connection is gone: the next one gets the request
            logger.debug("Connection lost while a request waited for the user")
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
