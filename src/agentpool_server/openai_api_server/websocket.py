"""Open Responses over a WebSocket: ``response.create`` messages at ``/v1/responses``.

A connection runs one response at a time, in the order its ``response.create`` messages
arrive; each streams the same events as an HTTP stream, one JSON message per event.
Requests and continuations work as over HTTP (``previous_response_id``, client tool
results), with one addition: the connection keeps the conversation of its most recent
response if that was ``store: false``, so it can be continued on this connection (and only
here: it is stored nowhere). A continuation that fails forgets it. A ``store: false`` turn
belongs to its connection: only it continues the turn's client tool calls, and closing it
cancels them.

The connection is read all the time (messages queue up while a response streams), so a
client that goes away stops its response at once. Failures before a response starts are
error envelopes (``{"type": "error", "status": ..., "error": {...}}``); a connection ends
after ``limit`` seconds with ``websocket_connection_limit_reached``.
"""

import asyncio
from contextlib import aclosing, suppress
from dataclasses import dataclass
import json
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError
from starlette.websockets import WebSocketDisconnect

from agentpool.log import get_logger
from agentpool_server.openai_api_server.conversations import ContextMessage, as_context
from agentpool_server.openai_api_server.errors import ApiError
from agentpool_server.openai_api_server.open_responses.models import (
    FunctionCall,
    WebSocketErrorEvent,
    WebSocketErrorEventError,
    WebSocketResponseCreateEvent,
)
from agentpool_server.openai_api_server.responses.items import dump


if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastapi import WebSocket
    from pydantic_ai import UserContent

    from agentpool_server.openai_api_server.live_turns import LiveTurn
    from agentpool_server.openai_api_server.server import OpenAIAPIServer, PreparedResponse


logger = get_logger(__name__)

CONNECTION_LIMIT = 3600.0
"""Seconds a connection lasts (the spec's 60 minutes)."""

POLICY_VIOLATION = 1008
"""WebSocket close code of a connection refused (origin, authentication)."""


class _ClosedError(Exception):
    """The client closed the connection."""


@dataclass(frozen=True)
class _Unstored:
    """The connection's most recent response (``store: false``), and its conversation."""

    response_id: str
    conversation: list[ContextMessage]


def error_envelope(error: ApiError) -> dict[str, Any]:
    """``error`` as a WebSocket error envelope (its code defaults to its type)."""
    payload = WebSocketErrorEventError(
        type=error.error_type,
        code=error.code or error.error_type,
        message=error.message,
        param=error.param,
    )
    envelope: dict[str, Any] = dump(WebSocketErrorEvent(status=error.status_code, error=payload))
    envelope["error"]["param"] = error.param  # Always sent, as over HTTP
    return envelope


def _prompt_text(prompt: Sequence[UserContent]) -> str:
    """The text of a prompt (its images and files are left out of the conversation)."""
    return "\n".join(part for part in prompt if isinstance(part, str))


def _request_error(error: ValidationError) -> ApiError:
    first = error.errors()[0]
    param = ".".join(str(part) for part in first["loc"]) or None
    message = f"{param}: {first['msg']}" if param else first["msg"]
    return ApiError(400, message, param=param)


def _referenced(payload: dict[str, Any]) -> str | None:
    """The ``previous_response_id`` of a message, even one that isn't a valid request."""
    match payload.get("previous_response_id"):
        case str(response_id):
            return response_id
        case _:
            return None


class ResponsesSocket:
    """One WebSocket connection: its responses, one at a time."""

    def __init__(
        self, server: OpenAIAPIServer, websocket: WebSocket, *, limit: float = CONNECTION_LIMIT
    ) -> None:
        """Serve Open Responses on ``websocket``.

        Args:
            server: The server whose agent and conversations the responses use
            websocket: The connection (not accepted yet)
            limit: Seconds the connection lasts
        """
        self.server = server
        self.websocket = websocket
        self.limit = limit
        self._inbox: asyncio.Queue[str | bytes] = asyncio.Queue()
        self._closed = asyncio.Event()
        self._unstored: _Unstored | None = None
        self._conversations: dict[LiveTurn, list[ContextMessage]] = {}
        """The conversation so far of each ``store: false`` turn of this connection."""

    async def run(self) -> None:
        """Accept the connection and serve its requests until it closes or expires."""
        websocket = self.websocket
        await websocket.accept()
        reader = asyncio.create_task(self._read(), name="responses-socket-reader")
        try:
            self.server.verify_api_key(websocket.headers.get("authorization"))
        except ApiError as e:
            with suppress(_ClosedError):
                await self._send(error_envelope(e))
                await self._close(POLICY_VIOLATION)
            reader.cancel()
            return
        try:
            await self._serve()
        except _ClosedError:
            pass  # The client went away (a response it cut off is cancelled)
        finally:
            reader.cancel()
            await self._release()

    async def _serve(self) -> None:
        """Serve requests until the client closes the connection or it reaches its limit."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.limit
        while loop.time() < deadline:
            try:
                async with asyncio.timeout_at(deadline):
                    message = await self._next()
            except TimeoutError:
                break
            await self._handle(message)
        msg = f"The connection reached its limit of {self.limit:g}s: open a new one"
        limit = ApiError(400, msg, code="websocket_connection_limit_reached")
        await self._send(error_envelope(limit))
        await self._close()

    async def _read(self) -> None:
        """Read the connection all the time: messages into the inbox, until it closes."""
        try:
            while True:
                message = await self.websocket.receive()
                match message:
                    case {"type": "websocket.receive", "text": str(text)}:
                        self._inbox.put_nowait(text)
                    case {"type": "websocket.receive", "bytes": bytes(data)}:
                        self._inbox.put_nowait(data)
                    case _:  # websocket.disconnect
                        return
        except WebSocketDisconnect:
            pass
        finally:
            self._closed.set()

    async def _next(self) -> str | bytes:
        """The next client message.

        Raises:
            _ClosedError: The client closed the connection
        """
        if not self._inbox.empty():
            return self._inbox.get_nowait()
        get = asyncio.ensure_future(self._inbox.get())
        closed = asyncio.ensure_future(self._closed.wait())
        try:
            await asyncio.wait({get, closed}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            get.cancel()
            closed.cancel()
        if get.done() and not get.cancelled():
            return get.result()
        raise _ClosedError

    async def _handle(self, message: str | bytes) -> None:
        """Serve one client message: a ``response.create`` (anything else is an error)."""
        try:
            payload = json.loads(message)
        except ValueError:
            await self._send(error_envelope(ApiError(400, "Messages must be JSON objects")))
            return
        match payload:
            case {"type": "response.create"}:
                pass
            case _:
                msg = "Unknown message: send {'type': 'response.create', ...}"
                await self._send(error_envelope(ApiError(400, msg, param="type")))
                return
        try:
            body = WebSocketResponseCreateEvent.model_validate(payload)
        except ValidationError as e:
            self._forget(_referenced(payload))  # A continuation that failed
            await self._send(error_envelope(_request_error(e)))
            return
        await self._respond(body)

    async def _respond(self, body: WebSocketResponseCreateEvent) -> None:
        self._prune()
        previous = body.previous_response_id
        unstored = self._unstored
        earlier = None
        if unstored is not None and previous is not None and previous == unstored.response_id:
            earlier = unstored.conversation
        try:
            prepared = await self.server.prepare_response(
                body, self.websocket.headers, earlier=earlier, connection=self
            )
        except ApiError as e:
            self._forget(previous)
            await self._send(error_envelope(e))
            return
        except Exception as e:  # As over HTTP, a 500: the connection stays open
            logger.exception("Error starting a response")
            self._forget(previous)
            await self._send(error_envelope(ApiError(500, str(e))))
            return
        if not prepared.live.turn.store:
            try:
                await self._track(prepared, stored_before=earlier is None)
            except Exception as e:  # The turn runs already: nobody would read it
                logger.exception("Error keeping a store: false conversation")
                await self.server.live_turns.cancel(prepared.live)
                self._conversations.pop(prepared.live, None)
                self._forget(previous)
                await self._send(error_envelope(ApiError(500, str(e))))
                return
        completed = await self._stream(prepared) == "response.completed"
        live = prepared.live
        if not completed:
            self._conversations.pop(live, None)
            self._forget(previous)
            return
        if self.server.live_turns.for_response(prepared.builder.response_id) is not None:
            self._paused(prepared)  # The turn goes on in a later response
            return
        self._remember(prepared)

    async def _track(self, prepared: PreparedResponse, *, stored_before: bool) -> None:
        """Keep the conversation of a ``store: false`` turn (to continue it here).

        Args:
            prepared: The response
            stored_before: Whether the conversation before it, if any, is stored (not the
                connection's): a new turn continuing a stored response starts with that
                history
        """
        live = prepared.live
        if prepared.resumed:
            conversation = self._conversations.setdefault(live, [])
            for call_id, output in prepared.request_input.tool_outputs.items():
                text = f"[result of {call_id}]\n{output}"
                conversation.append(ContextMessage(role="user", text=text))
            return
        history: list[ContextMessage] = []
        previous = prepared.builder.request.previous_response_id
        if stored_before and previous is not None:
            history = as_context(await self.server.conversations.messages_until(previous))
        asked = ContextMessage(role="user", text=_prompt_text(prepared.request_input.prompt))
        self._conversations[live] = [*history, *prepared.request_input.context, asked]

    async def _stream(self, prepared: PreparedResponse) -> str | None:
        """Send the response's events; the type of its last one.

        The client closing the connection meanwhile cuts the response off (its turn is
        cancelled), even while no event comes.

        Raises:
            _ClosedError: The client closed the connection
        """
        terminal: str | None = None

        async def send_all() -> None:
            nonlocal terminal
            events = self.server.response_events(prepared.live, prepared.builder)
            async with aclosing(events) as stream:
                async for event in stream:
                    await self._send(event)
                    terminal = event["type"]

        sending = asyncio.ensure_future(send_all())
        closed = asyncio.ensure_future(self._closed.wait())
        try:
            await asyncio.wait({sending, closed}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            closed.cancel()
            if not sending.done():
                sending.cancel()
                with suppress(asyncio.CancelledError):
                    await sending
        if sending.cancelled():
            raise _ClosedError
        sending.result()  # Its error, if it failed
        return terminal

    def _paused(self, prepared: PreparedResponse) -> None:
        """A ``store: false`` turn waits for client tool results: note the calls."""
        conversation = self._conversations.get(prepared.live)
        if conversation is None:
            return
        for item in prepared.builder.output:
            if isinstance(item, FunctionCall):
                text = f"[called {item.name}({item.arguments}), call {item.call_id}]"
                conversation.append(ContextMessage(role="assistant", text=text))

    def _remember(self, prepared: PreparedResponse) -> None:
        """Keep the most recent response's conversation if it was ``store: false``.

        A stored response replaces it: it is continued from storage, as over HTTP.
        """
        conversation = self._conversations.pop(prepared.live, None)
        if conversation is None:
            self._unstored = None
            return
        answer = ContextMessage(role="assistant", text=prepared.builder.final_text or "")
        self._unstored = _Unstored(prepared.builder.response_id, [*conversation, answer])

    def _forget(self, response_id: str | None) -> None:
        """Forget the ``store: false`` response a failed continuation referenced."""
        if self._unstored is not None and self._unstored.response_id == response_id:
            self._unstored = None

    def _prune(self) -> None:
        """Drop the conversations of turns that ended without a response (timed out)."""
        for live in [live for live in self._conversations if live.done]:
            del self._conversations[live]

    async def _release(self) -> None:
        """Cancel this connection's ``store: false`` turns still waiting for the client."""
        for live in list(self._conversations):
            await self.server.live_turns.cancel(live)
        self._conversations.clear()

    async def _send(self, message: dict[str, Any]) -> None:
        """Send ``message``.

        Raises:
            _ClosedError: The client closed the connection
        """
        if self._closed.is_set():
            raise _ClosedError
        try:
            await self.websocket.send_text(json.dumps(message, ensure_ascii=False))
        except WebSocketDisconnect as e:
            raise _ClosedError from e

    async def _close(self, code: int = 1000) -> None:
        if not self._closed.is_set():
            with suppress(WebSocketDisconnect, RuntimeError):
                await self.websocket.close(code=code)
