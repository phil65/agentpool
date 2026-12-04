"""OpenAI-compatible API server for AgentPool."""

from contextlib import AsyncExitStack
from datetime import datetime
import hmac
from typing import TYPE_CHECKING, Annotated, Any
from uuid import uuid4

import anyenv

# FastAPI resolves the endpoint annotations at runtime (``from __future__ import
# annotations``): Header, the response classes and the request body models must be
# runtime imports, or FastAPI reads them from the query string.
from fastapi import Header, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from openai.pagination import SyncPage
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.completion_usage import CompletionUsage
from starlette.background import BackgroundTask

from agentpool.agents.native_agent import Agent
from agentpool.log import get_logger
from agentpool_server import BaseServer
from agentpool_server.base import is_loopback_host
from agentpool_server.openai_api_server.compaction import compact_context
from agentpool_server.openai_api_server.completions.helpers import stream_response
from agentpool_server.openai_api_server.completions.models import (
    ChatCompletionRequest,
    OpenAIModelInfo,
    parse_messages,
)
from agentpool_server.openai_api_server.conversations import (
    ContextMessage,
    ConversationConflictError,
    Conversations,
    ResponseNotFoundError,
    as_context,
)
from agentpool_server.openai_api_server.errors import ApiError, install_error_handlers
from agentpool_server.openai_api_server.model_choices import ModelChoices, UnknownModelError
from agentpool_server.openai_api_server.open_responses.models import (
    CompactionBody,
    CompactResource,
    CompactResponseMethodPublicBody,
    CreateResponseBody,
    InputTokensDetails,
    OutputTokensDetails,
    TextResponseFormat,
    Usage,
)
from agentpool_server.openai_api_server.responses.builder import ResponseBuilder, sse
from agentpool_server.openai_api_server.responses.inputs import (
    InputError,
    encode_compaction,
    parse_compaction_input,
    parse_input,
)
from agentpool_server.openai_api_server.responses.items import dump, tool_item_style


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from agentpool import AgentPool
    from agentpool.agents.base_agent import BaseAgent
    from agentpool_server.openai_api_server.conversations import RequestInput, Turn

logger = get_logger(__name__)


def _check_supported(body: CreateResponseBody) -> None:
    """Reject request options the server can't honor (instead of silently ignoring them).

    Raises:
        ApiError: An unsupported option
    """
    if body.background:
        raise ApiError(400, "background responses are not supported", param="background")
    if body.text is not None and not isinstance(body.text.format, TextResponseFormat | None):
        msg = "Only text output is supported: the agent decides its output type"
        raise ApiError(400, msg, param="text.format")
    if body.tools:
        msg = "Function tools are not supported yet: the agent runs its own tools"
        raise ApiError(400, msg, param="tools")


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
        install_error_handlers(self.app)

    @property
    def agent(self) -> BaseAgent[Any, Any]:
        """The served agent (fixed at startup: the pool's main agent)."""
        return self._agent

    def verify_api_key(self, authorization: Annotated[str | None, Header()] = None) -> None:
        """Verify the bearer token if an API key is configured (no-op otherwise)."""
        if self.api_key is None:
            return
        if not authorization:
            raise ApiError(401, "Missing API key", code="invalid_api_key")
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise ApiError(401, "Invalid authorization format", code="invalid_api_key")
        if not hmac.compare_digest(token.strip().encode(), self.api_key.encode()):
            raise ApiError(401, "Invalid API key", code="invalid_api_key")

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
            )
            return await stack.enter_async_context(turn)
        except UnknownModelError as e:
            raise ApiError(400, str(e), code="model_not_found", param="model") from e
        except ResponseNotFoundError as e:
            raise ApiError(404, str(e), param="previous_response_id") from e
        except ConversationConflictError as e:
            raise ApiError(409, str(e), param="previous_response_id") from e

    async def create_chat_completion(self, request: ChatCompletionRequest) -> Response:
        """Handle chat completion requests (stateless: the client sends the conversation)."""
        try:
            request_input = parse_messages(request)
        except ValueError as e:
            raise ApiError(400, str(e), param="messages") from e
        stack = AsyncExitStack()
        turn = await self._open_turn(stack, request_input, model=request.model, store=False)
        if request.stream:

            async def _stream() -> AsyncGenerator[str]:
                async with stack:
                    async for line in stream_response(turn, request_input.prompt, request.model):
                        yield line

            return StreamingResponse(
                _stream(),
                media_type="text/event-stream",
                background=BackgroundTask(stack.aclose),  # If the stream never ran
            )
        try:
            async with stack:
                response = await turn.final_message(request_input.prompt)
        except Exception as e:
            self.log.exception("Error processing chat completion")
            raise ApiError(500, f"Error: {e!s}", error_type="model_error") from e
        message = ChatCompletionMessage(role="assistant", content=str(response.content))
        usage = CompletionUsage(
            prompt_tokens=response.usage.input_tokens,
            completion_tokens=response.usage.output_tokens,
            total_tokens=response.usage.total_tokens,
        )
        completion_response = ChatCompletion(
            id=f"chatcmpl-{response.message_id}",
            object="chat.completion",
            created=int(response.timestamp.timestamp()),
            model=request.model,
            choices=[Choice(index=0, message=message, finish_reason="stop")],
            usage=usage,
        )
        return Response(
            content=completion_response.model_dump_json(), media_type="application/json"
        )

    async def create_response(self, body: CreateResponseBody, request: Request) -> Response:
        """Handle response creation requests (Open Responses).

        ``previous_response_id`` continues the conversation of that response: in its
        session if it is the latest, else in a fork of it (see ``conversations``).
        """
        try:
            request_input = parse_input(body)
        except InputError as e:
            raise ApiError(400, str(e), param=e.param) from e
        _check_supported(body)
        stack = AsyncExitStack()
        turn = await self._open_turn(
            stack,
            request_input,
            model=body.model,
            previous_response_id=body.previous_response_id,
            store=True if body.store is None else body.store,
        )
        builder = ResponseBuilder(
            body,
            response_id=turn.response_id,
            model=body.model or self.agent.name,
            tool_items=tool_item_style(request.headers),
        )
        if body.stream:

            async def _stream() -> AsyncGenerator[str]:
                async with stack:
                    for event in builder.start():
                        yield sse(event)
                    try:
                        async for agent_event in turn.run_stream(request_input.prompt):
                            for event in builder.handle(agent_event):
                                yield sse(event)
                    except Exception as e:
                        self.log.exception("Error streaming response")
                        for event in builder.fail(str(e), code="model_error"):
                            yield sse(event)
                        return
                    for event in builder.complete():
                        yield sse(event)

            return StreamingResponse(
                _stream(),
                media_type="text/event-stream",
                background=BackgroundTask(stack.aclose),  # If the stream never ran
            )
        try:
            async with stack:
                async for agent_event in turn.run_stream(request_input.prompt):
                    builder.handle(agent_event)
        except Exception as e:
            self.log.exception("Error processing response")
            raise ApiError(500, str(e), error_type="model_error") from e
        builder.complete()
        return JSONResponse(builder.resource("completed"))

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
                raise ApiError(404, str(e), param="previous_response_id") from e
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
            usage=Usage(
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
                input_tokens_details=InputTokensDetails(cached_tokens=0),
                output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
            ),
        )
        return JSONResponse(dump(resource))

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


if __name__ == "__main__":
    import anyio
    import httpx2

    from agentpool import Agent, AgentPool

    async def test_completions() -> None:
        """Test the chat completions API."""
        async with httpx2.AsyncClient() as client:
            response = await client.post(
                "http://localhost:8000/v1/chat/completions",
                headers={"Authorization": "Bearer dummy"},
                json={
                    "model": "gpt-5-mini",
                    "messages": [{"role": "user", "content": "Tell me a joke"}],
                    "stream": True,
                },
                timeout=30.0,
            )

            if response.is_success:
                for line in response.iter_lines():
                    if line.startswith("data: "):
                        data = line[6:]  # Remove "data: " prefix
                        if data == "[DONE]":
                            break
                        chunk = anyenv.load_json(data, return_type=dict)
                        delta = chunk["choices"][0]["delta"]
                        if "content" in delta:
                            print(delta["content"], end="", flush=True)
                print("\n")
            else:
                print("Completions error:", response.text)

    async def test_responses() -> None:
        """Test the responses API."""
        timeout = httpx2.Timeout(30.0, connect=5.0)
        async with httpx2.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                "http://localhost:8000/v1/responses",
                headers={"Authorization": "Bearer dummy"},
                json={
                    "model": "gpt-5-mini",
                    "input": "Tell me a three sentence bedtime story about a unicorn.",
                },
            )
            print("Responses result:", response.text)

            if not response.is_success:
                print("Responses error:", response.text)

    async def main() -> None:
        """Run server and test both endpoints."""
        pool = AgentPool()
        agent = Agent(name="gpt-5-mini", model="openai:gpt-5-mini")
        await pool.add_agent(agent)
        async with (
            OpenAIAPIServer(pool, port=8000) as server,
            server.run_context(),
        ):
            await anyio.sleep(1)  # Wait for server to start
            print("Testing completions endpoint...")
            await test_completions()
            print("\nTesting responses endpoint...")
            await test_responses()

    anyio.run(main)
