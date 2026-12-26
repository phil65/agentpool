"""OpenAI-compatible API server for AgentPool."""

import asyncio
from contextlib import AsyncExitStack, aclosing
from dataclasses import dataclass, replace
from datetime import datetime
import hmac
from typing import TYPE_CHECKING, Annotated, Any
from uuid import uuid4

# FastAPI resolves the endpoint annotations at runtime (``from __future__ import
# annotations``): Header, the response classes and the request body models must be
# runtime imports, or FastAPI reads them from the query string.
from fastapi import Header, Request, WebSocket
from fastapi.responses import JSONResponse, Response, StreamingResponse
from openai.pagination import SyncPage
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from pydantic_ai import RunUsage
from starlette.background import BackgroundTask

from agentpool.agents.native_agent import Agent
from agentpool.log import get_logger
from agentpool_server import BaseServer
from agentpool_server.base import is_loopback_host
from agentpool_server.openai_api_server.answer import answer_text
from agentpool_server.openai_api_server.compaction import compact_context
from agentpool_server.openai_api_server.completions.helpers import (
    completion_usage,
    stream_response,
)
from agentpool_server.openai_api_server.completions.models import (
    ChatCompletionRequest,
    OpenAIModelInfo,
    parse_messages,
)
from agentpool_server.openai_api_server.errors import ApiError, install_error_handlers
from agentpool_server.openai_api_server.model_choices import ModelChoices, UnknownModelError
from agentpool_server.openai_api_server.open_responses.models import (
    CompactionBody,
    CompactResource,
    CompactResponseMethodPublicBody,
    CreateResponseBody,
    TextResponseFormat,
)
from agentpool_server.openai_api_server.responses.builder import ResponseBuilder, sse, usage_of
from agentpool_server.openai_api_server.responses.inputs import (
    InputError,
    encode_compaction,
    parse_compaction_input,
    parse_input,
)
from agentpool_server.openai_api_server.responses.items import dump, tool_item_style
from agentpool_server.openai_api_server.websocket import (
    CONNECTION_LIMIT as WEBSOCKET_LIMIT,
    POLICY_VIOLATION,
    ResponsesSocket,
)
from agentpool_server.served_turns.client_tools import (
    ClientToolError,
    ClientTools,
    ClientToolSchemaError,
)
from agentpool_server.served_turns.conversations import (
    ContextMessage,
    ConversationConflictError,
    Conversations,
    ResponseNotFoundError,
    as_context,
)
from agentpool_server.served_turns.live_turns import (
    DEFAULT_TIMEOUT as DEFAULT_CLIENT_TOOL_TIMEOUT,
    CallsWaiting,
    LiveTurn,
    LiveTurns,
    TurnEnded,
)


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Coroutine, Mapping, Sequence

    from agentpool import AgentPool
    from agentpool.agents.base_agent import BaseAgent
    from agentpool.resource_providers import ResourceProvider
    from agentpool_server.openai_api_server.responses.builder import Event
    from agentpool_server.served_turns.conversations import RequestInput, Turn

logger = get_logger(__name__)


@dataclass(frozen=True)
class PreparedResponse:
    """A response ready to stream: its turn (running) and its builder."""

    live: LiveTurn
    builder: ResponseBuilder
    request_input: RequestInput
    """The request's input (with the conversation the transport held, if it held one)."""
    resumed: bool
    """Whether the response continues a turn that waited for client tool results."""


def _check_owner(
    live: LiveTurn, connection: ResponsesSocket | None, response_id: str | None
) -> None:
    """Refuse to continue a turn that belongs to another connection.

    Raises:
        ApiError: ``live`` is a ``store: false`` turn of another WebSocket connection
    """
    if live.owner is not None and live.owner is not connection:
        msg = f"Response {response_id!r} not found (it belongs to another connection)"
        raise ApiError(404, msg, code="previous_response_not_found", param="previous_response_id")


def _check_chat_supported(request: ChatCompletionRequest) -> None:
    """Reject chat completion options that would change the answer but can't be honored.

    Raises:
        ApiError: An unsupported option
    """
    if request.n is not None and request.n != 1:
        raise ApiError(400, "Only one choice per request is supported (n=1)", param="n")
    if request.response_format is not None and request.response_format.get("type") != "text":
        msg = "Only text output is supported: the agent decides its output type"
        raise ApiError(400, msg, param="response_format")
    if request.tools:
        msg = "Chat Completions runs the agent's own tools only: send client tools to /v1/responses"
        raise ApiError(400, msg, param="tools")


def _check_supported(body: CreateResponseBody) -> None:
    """Reject request options the server can't honor that would change the answer.

    Sampling settings (``temperature``, ``top_p``, ``max_output_tokens``, ...) are
    accepted and ignored: clients send them by default, and the agent's model settings
    apply.

    Raises:
        ApiError: An unsupported option
    """
    if body.background:
        raise ApiError(400, "background responses are not supported", param="background")
    if body.text is not None and not isinstance(body.text.format, TextResponseFormat | None):
        msg = "Only text output is supported: the agent decides its output type"
        raise ApiError(400, msg, param="text.format")
    if body.tool_choice not in (None, "auto"):
        msg = "Only tool_choice 'auto' is supported: the agent decides which tools it calls"
        raise ApiError(400, msg, param="tool_choice")


async def _unless_client_leaves[T](request: Request, answer: Coroutine[Any, Any, T]) -> T | None:
    """The result of ``answer``, or None if the client disconnects first (it is cancelled then).

    A plain (not streamed) response isn't cancelled by the server framework: the turn would
    go on for nobody, beside the one the client starts when it tries again.
    """

    async def client_left() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    answering = asyncio.ensure_future(answer)
    leaving = asyncio.ensure_future(client_left())
    try:
        await asyncio.wait({answering, leaving}, return_when=asyncio.FIRST_COMPLETED)
        return await answering if answering.done() else None
    finally:
        for task in (answering, leaving):
            task.cancel()
        await asyncio.wait({answering, leaving})


CLIENT_LEFT = 499
"""Status of a response nobody receives (nginx's "client closed request"), for access logs."""


class OpenAIAPIServer(BaseServer):
    """OpenAI-compatible API server for one agent, with a session per conversation.

    The agent is fixed at startup (the pool's main agent); ``/v1/models`` lists its
    model choices, and a request's ``model`` picks one for its turn. ``/v1/responses``
    keeps conversations as sessions (``previous_response_id`` continues or forks one);
    ``/v1/chat/completions`` is stateless (the client sends the conversation).
    """

    def __init__(
        self,
        pool: AgentPool,
        *,
        name: str | None = None,
        host: str = "localhost",
        port: int = 8000,
        cors_origins: Sequence[str] = (),
        api_key: str | None = None,
        raise_exceptions: bool = False,
        log_level: str = "info",
        client_tool_timeout: float = DEFAULT_CLIENT_TOOL_TIMEOUT,
        websocket_limit: float = WEBSOCKET_LIMIT,
    ) -> None:
        """Initialize OpenAI-compatible server.

        Args:
            pool: AgentPool with a main agent to serve
            name: Optional Server name (auto-generated if None)
            host: Host to bind server to. A non-loopback host requires ``api_key``.
            port: Port to bind server to
            cors_origins: Browser origins allowed to call the API (CORS). Empty
                (default): no CORS, browsers on other origins cannot call it.
                ``"*"`` (any origin) requires ``api_key``.
            api_key: API key clients must send as ``Authorization: Bearer <key>``.
                None: no authentication (only allowed on a loopback host).
            raise_exceptions: Whether to raise exceptions during server start
            log_level: uvicorn's log level
            client_tool_timeout: Seconds a turn waits for the results of its client tool
                calls before it is cancelled
            websocket_limit: Seconds a WebSocket connection lasts (the spec's 60 minutes)

        Raises:
            ValueError: A non-loopback host or ``"*"`` origin without an API key
        """
        from fastapi import Depends, FastAPI
        import logfire

        if api_key is None and not is_loopback_host(host):
            msg = f"OpenAIAPIServer on non-loopback host {host!r} requires an api_key"
            raise ValueError(msg)
        if api_key is None and "*" in cors_origins:
            msg = "OpenAIAPIServer with CORS origin '*' requires an api_key"
            raise ValueError(msg)
        super().__init__(pool, name=name, raise_exceptions=raise_exceptions)
        self.host = host
        self.port = port
        self.log_level = log_level
        self.api_key = api_key
        self.app = FastAPI()
        self._agent = pool.main_agent
        self.models = ModelChoices(self._agent)
        """The agent's model choices (what ``model`` may name)."""
        self.conversations = Conversations(pool, self._agent, self.models.configured_model)
        """The sessions requests run in."""
        self.live_turns = LiveTurns(timeout=client_tool_timeout)
        """Turns waiting for the results of client tool calls."""
        self.cors_origins = tuple(cors_origins)
        self.websocket_limit = websocket_limit
        logfire.instrument_fastapi(self.app)

        if cors_origins:
            from fastapi.middleware.cors import CORSMiddleware

            # Auth is a bearer header, not cookies: no credentials mode
            self.app.add_middleware(
                CORSMiddleware,
                allow_origins=list(cors_origins),
                allow_credentials=False,
                allow_methods=["GET", "POST"],
                allow_headers=["Authorization", "Content-Type"],
            )

        # Add routes with authentication dependency
        dep = Depends(self.verify_api_key)
        self.app.get("/v1/models", dependencies=[dep])(self.list_models)
        self.app.post("/v1/chat/completions", dependencies=[dep], response_model=None)(
            self.create_chat_completion
        )
        self.app.post("/v1/responses", dependencies=[dep], response_model=None)(
            self.create_response
        )
        self.app.post("/v1/responses/compact", dependencies=[dep], response_model=None)(
            self.compact_response
        )
        # Authenticated in the handler: a refused WebSocket gets an error envelope
        self.app.websocket("/v1/responses")(self.responses_socket)
        install_error_handlers(self.app)

    @property
    def agent(self) -> BaseAgent[Any, Any]:
        """The served agent (fixed at startup: the pool's main agent)."""
        return self._agent

    def verify_api_key(self, authorization: Annotated[str | None, Header()] = None) -> None:
        """Verify the bearer token if an API key is configured (no-op otherwise).

        Raises:
            ApiError: A missing, malformed or wrong key
        """
        if self.api_key is None:
            return
        if not authorization:
            raise ApiError(401, "Missing API key", code="invalid_api_key")
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise ApiError(401, "Invalid authorization format", code="invalid_api_key")
        if not hmac.compare_digest(token.strip().encode(), self.api_key.encode()):
            raise ApiError(401, "Invalid API key", code="invalid_api_key")

    def origin_allowed(self, origin: str | None) -> bool:
        """Whether a WebSocket from ``origin`` may connect.

        Browsers don't apply CORS to WebSockets: without this, any page could drive a
        server without an API key. Clients that are no browser send no ``Origin``.
        """
        return origin is None or "*" in self.cors_origins or origin in self.cors_origins

    async def responses_socket(self, websocket: WebSocket) -> None:
        """Open Responses over a WebSocket (``response.create`` messages)."""
        if not self.origin_allowed(websocket.headers.get("origin")):
            await websocket.close(code=POLICY_VIOLATION)
            return
        await ResponsesSocket(self, websocket, limit=self.websocket_limit).run()

    async def list_models(self) -> SyncPage[OpenAIModelInfo]:
        """The served agent (its configured model), then its model choices."""
        models = [
            OpenAIModelInfo(
                id=choice.id,
                created=0,
                description=choice.description,
                object="model",
                owned_by=choice.owned_by,
            )
            for choice in await self.models.all()
        ]
        return SyncPage[OpenAIModelInfo](data=models, object="list")

    async def _open_turn(
        self,
        stack: AsyncExitStack,
        request_input: RequestInput,
        *,
        model: str | None,
        previous_response_id: str | None = None,
        store: bool,
        providers: Sequence[ResourceProvider] = (),
    ) -> Turn:
        """Enter the request's turn on ``stack``; request errors become API errors."""
        try:
            target = await self.models.resolve(model)
            turn = self.conversations.turn(
                previous_response_id,
                model=target,
                instructions=request_input.instructions,
                store=store,
                context=request_input.context,
                providers=providers,
            )
            return await stack.enter_async_context(turn)
        except UnknownModelError as e:
            raise ApiError(400, str(e), code="model_not_found", param="model") from e
        except ResponseNotFoundError as e:
            raise ApiError(
                404, str(e), code="previous_response_not_found", param="previous_response_id"
            ) from e
        except ConversationConflictError as e:
            raise ApiError(409, str(e), param="previous_response_id") from e

    async def create_chat_completion(
        self, request: ChatCompletionRequest, http_request: Request
    ) -> Response:
        """Handle chat completion requests (stateless: the client sends the conversation)."""
        _check_chat_supported(request)
        try:
            request_input = parse_messages(request)
        except ValueError as e:
            raise ApiError(400, str(e), param="messages") from e
        stack = AsyncExitStack()
        turn = await self._open_turn(stack, request_input, model=request.model, store=False)
        if request.stream:

            async def _stream() -> AsyncGenerator[str]:
                async with stack:
                    async for line in stream_response(
                        turn,
                        request_input.prompt,
                        request.model,
                        include_usage=request.include_usage,
                    ):
                        yield line

            return StreamingResponse(
                _stream(),
                media_type="text/event-stream",
                background=BackgroundTask(stack.aclose),  # If the stream never ran
            )
        try:
            async with stack:
                answer = turn.final_message(request_input.prompt)
                response = await _unless_client_leaves(http_request, answer)
        except Exception as e:
            self.log.exception("Error processing chat completion")
            raise ApiError(500, f"Error: {e!s}", error_type="model_error") from e
        if response is None:
            return Response(status_code=CLIENT_LEFT)
        message = ChatCompletionMessage(role="assistant", content=answer_text(response.content))
        completion_response = ChatCompletion(
            id=f"chatcmpl-{response.message_id}",
            object="chat.completion",
            created=int(response.timestamp.timestamp()),
            model=request.model,
            choices=[Choice(index=0, message=message, finish_reason="stop")],
            usage=completion_usage(response.usage),
        )
        return Response(
            content=completion_response.model_dump_json(), media_type="application/json"
        )

    async def create_response(self, body: CreateResponseBody, request: Request) -> Response:
        """Handle response creation requests (Open Responses over HTTP)."""
        prepared = await self.prepare_response(body, request.headers)
        live, builder = prepared.live, prepared.builder
        if body.stream:
            return StreamingResponse(self._sse(live, builder), media_type="text/event-stream")
        completed = await _unless_client_leaves(request, self._plain(live, builder))
        return completed or Response(status_code=CLIENT_LEFT)

    async def prepare_response(
        self,
        body: CreateResponseBody,
        headers: Mapping[str, str],
        *,
        earlier: Sequence[ContextMessage] | None = None,
        connection: ResponsesSocket | None = None,
    ) -> PreparedResponse:
        """The turn and builder of a response, for any transport.

        ``previous_response_id`` continues the conversation of that response: in its
        session if it is the latest, else in a fork of it (see ``conversations``). With
        the results of client tool calls a turn waits for (``function_call_output``), the
        response is the rest of that turn.

        Args:
            body: The request
            headers: The request's headers (which tool items the client gets)
            earlier: The conversation before ``input``, held by the transport (a
                WebSocket's ``store: false`` responses); ``previous_response_id`` then
                names it and is not looked up.
            connection: The WebSocket connection of the request, if it came over one: its
                ``store: false`` turns belong to it (no other request continues them).

        Raises:
            ApiError: The request can't start or continue a response
        """
        try:
            request_input = parse_input(body)
        except InputError as e:
            raise ApiError(400, str(e), param=e.param) from e
        _check_supported(body)
        if (live := self._waiting_turn(body, request_input, connection)) is not None:
            self._resume(live, request_input)
            builder = self._builder(body, live.turn, headers, live.client_tools)
            return PreparedResponse(live, builder, request_input, resumed=True)
        previous = body.previous_response_id
        if previous is not None and (waiting := self.live_turns.for_response(previous)):
            _check_owner(waiting, connection, previous)
            msg = "The response waits for the results of its function calls (function_call_output)"
            raise ApiError(409, msg, param="input")
        if not request_input.prompt:
            calls = ", ".join(sorted(request_input.tool_outputs))
            msg = f"No turn waits for the results of these calls: {calls}"
            raise ApiError(400, msg, param="input")
        if earlier is not None:
            request_input = replace(request_input, context=[*earlier, *request_input.context])
        client_tools = None
        if body.tools:
            if not self.agent.capabilities.session_tools:
                msg = f"{self.agent.name} can't call the client's tools"
                raise ApiError(400, msg, param="tools")
            try:
                client_tools = ClientTools(body.tools)
            except ClientToolSchemaError as e:
                raise ApiError(400, str(e), param="tools") from e
        stack = AsyncExitStack()
        turn = await self._open_turn(
            stack,
            request_input,
            model=body.model,
            previous_response_id=body.previous_response_id if earlier is None else None,
            store=True if body.store is None else body.store,
            providers=[client_tools.provider] if client_tools else [],
        )
        if client_tools is not None:
            turn.part = 1  # It may span responses: one per wait for the client
        live = LiveTurn(turn, stack, request_input.prompt, client_tools)
        if connection is not None and not turn.store:
            live.owner = connection  # Its conversation is the connection's only
        if client_tools is not None:
            client_tools.bind(live.calls_waiting)
        live.start()
        builder = self._builder(body, turn, headers, client_tools)
        return PreparedResponse(live, builder, request_input, resumed=False)

    def _waiting_turn(
        self,
        body: CreateResponseBody,
        request_input: RequestInput,
        connection: ResponsesSocket | None,
    ) -> LiveTurn | None:
        """The live turn the request's function call results are for, if any.

        Raises:
            ApiError: The results are for a waiting turn, but don't fit it
        """
        if not request_input.tool_outputs:
            return None
        live = self.live_turns.for_calls(list(request_input.tool_outputs))
        previous = body.previous_response_id
        waiting_since = self.live_turns.for_response(previous) if previous else None
        if live is None and waiting_since is None:
            return None  # Results of earlier calls: context of a new turn
        if live is None or (previous is not None and waiting_since is not live):
            msg = "These function call results are not the ones the response waits for"
            raise ApiError(400, msg, param="input")
        _check_owner(live, connection, previous)
        if request_input.prompt:
            msg = "Send the function call results alone: the turn goes on with them"
            raise ApiError(400, msg, param="input")
        return live

    def _resume(self, live: LiveTurn, request_input: RequestInput) -> None:
        """Hand the client's results to the waiting turn (its next response streams on).

        Raises:
            ApiError: The results don't answer every waiting call
        """
        assert live.client_tools is not None
        try:
            live.client_tools.resolve(request_input.tool_outputs)
        except ClientToolError as e:
            raise ApiError(400, str(e), param="input") from e
        self.live_turns.resumed(live)
        live.turn.part = (live.turn.part or 1) + 1

    def _builder(
        self,
        body: CreateResponseBody,
        turn: Turn,
        headers: Mapping[str, str],
        client_tools: ClientTools | None,
    ) -> ResponseBuilder:
        """The builder of a response of ``turn``.

        Its client tools are the turn's, which a continuation request need not send again.
        """
        return ResponseBuilder(
            body,
            response_id=turn.response_id,
            model=body.model or self.agent.name,
            tool_items=tool_item_style(headers),
            client_tools=client_tools.names if client_tools else frozenset(),
        )

    async def _sse(self, live: LiveTurn, builder: ResponseBuilder) -> AsyncGenerator[str]:
        """The response's events as a stream.

        Closed with it (a client gone stops the turn now, not once the generator is collected).
        """
        async with aclosing(self.response_events(live, builder)) as events:
            async for event in events:
                yield sse(event)

    async def _plain(self, live: LiveTurn, builder: ResponseBuilder) -> Response:
        """The whole response, once it is complete.

        Raises:
            ApiError: The turn failed
        """
        async with aclosing(self.response_events(live, builder)) as stream:
            events = [event async for event in stream]
        if (
            failed := next((e for e in events if e["type"] == "response.failed"), None)
        ) is not None:
            message = failed["response"]["error"]["message"]
            raise ApiError(500, message, error_type="model_error")
        return JSONResponse(builder.resource("completed"))

    async def response_events(
        self, live: LiveTurn, builder: ResponseBuilder
    ) -> AsyncGenerator[Event]:
        """The response's events: until its turn ends, or waits for the client.

        A response cut off before (the client went away) stops the turn.
        """
        finished = False
        try:
            for event in builder.start():
                yield event
            async for item in live.items():
                match item:
                    case CallsWaiting():
                        pass
                    case TurnEnded(error=None):
                        finished = True
                        for event in builder.complete():
                            yield event
                        return
                    case TurnEnded(error=error):
                        finished = True
                        for event in builder.fail(str(error), code="model_error"):
                            yield event
                        return
                    case _:
                        for event in builder.handle(item):
                            yield event
                tools = live.client_tools
                pending = set(tools.pending) if tools else set()
                if tools is not None and builder.waits_for(pending, tools.step_calls):
                    finished = True
                    self.live_turns.waiting(builder.response_id, live, sorted(pending))
                    for event in builder.pause():
                        yield event
                    return
        finally:
            if not finished:
                live.cancel()

    async def compact_response(self, body: CompactResponseMethodPublicBody) -> Response:
        """Compact a conversation into a window to continue from (``/responses/compact``).

        The window is one ``compaction`` item; sent back as ``input``, it is the
        conversation the next response continues.
        """
        try:
            context, _instructions = parse_compaction_input(body)
        except InputError as e:
            raise ApiError(400, str(e), param=e.param) from e
        if not isinstance(self.agent, Agent):
            msg = f"{self.agent.name} keeps its conversation in its backend: it can't compact here"
            raise ApiError(400, msg)
        try:
            target = await self.models.resolve(body.model)
        except UnknownModelError as e:
            raise ApiError(400, str(e), code="model_not_found", param="model") from e
        earlier: list[ContextMessage] = []
        if body.previous_response_id is not None:
            try:
                messages = await self.conversations.messages_until(body.previous_response_id)
            except ResponseNotFoundError as e:
                raise ApiError(
                    404, str(e), code="previous_response_not_found", param="previous_response_id"
                ) from e
            earlier = as_context(messages)
        model = target or self.models.configured_model
        if not model:
            raise ApiError(400, f"{self.agent.name} has no model to compact with", param="model")
        try:
            compacted = await compact_context([*earlier, *context], model)
        except Exception as e:
            self.log.exception("Error compacting")
            raise ApiError(500, str(e), error_type="model_error") from e
        item = CompactionBody(
            id=f"cmp_{uuid4().hex}",
            encrypted_content=encode_compaction(compacted),
            created_by=self.agent.name,
        )
        resource = CompactResource(
            id=f"resp_{uuid4().hex}",
            output=[item],
            created_at=int(datetime.now().timestamp()),
            usage=usage_of(RunUsage()),
        )
        return JSONResponse(dump(resource))

    async def shutdown(self) -> None:
        """Cancel the turns waiting for their clients, then shut down."""
        await self.live_turns.close()
        await super().shutdown()

    async def _start_async(self) -> None:
        """Start the server (blocking async - runs until stopped)."""
        import uvicorn

        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level=self.log_level,
            ws="websockets-sansio",
        )
        server = uvicorn.Server(config)
        await server.serve()
