"""OpenAI-compatible API server for AgentPool."""

from contextlib import AsyncExitStack
import hmac
from typing import TYPE_CHECKING, Annotated, Any

import anyenv

# FastAPI resolves the endpoint annotations at runtime (``from __future__ import
# annotations``): Header, the response classes and the request body models must be
# runtime imports, or FastAPI reads them from the query string.
from fastapi import Header
from fastapi.responses import Response, StreamingResponse
from openai.pagination import SyncPage
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.completion_usage import CompletionUsage
from starlette.background import BackgroundTask

from agentpool.log import get_logger
from agentpool_server import BaseServer
from agentpool_server.base import is_loopback_host
from agentpool_server.openai_api_server.completions.helpers import stream_response
from agentpool_server.openai_api_server.completions.models import (
    ChatCompletionRequest,
    OpenAIModelInfo,
    parse_messages,
)
from agentpool_server.openai_api_server.conversations import (
    ConversationConflictError,
    Conversations,
    ResponseNotFoundError,
)
from agentpool_server.openai_api_server.model_choices import ModelChoices, UnknownModelError
from agentpool_server.openai_api_server.responses.helpers import final_message, handle_request
from agentpool_server.openai_api_server.responses.models import (
    ResponseRequest,
    parse_input,
)


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from openai.types.responses import Response as ResponsesResponse

    from agentpool import AgentPool
    from agentpool.agents.base_agent import BaseAgent
    from agentpool_server.openai_api_server.conversations import RequestInput, Turn

logger = get_logger(__name__)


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

    @property
    def agent(self) -> BaseAgent[Any, Any]:
        """The served agent (fixed at startup: the pool's main agent)."""
        return self._agent

    def verify_api_key(self, authorization: Annotated[str | None, Header()] = None) -> None:
        """Verify the bearer token if an API key is configured (no-op otherwise)."""
        from fastapi import HTTPException

        if self.api_key is None:
            return
        if not authorization:
            raise HTTPException(401, "Missing API key")
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise HTTPException(401, "Invalid authorization format")
        if not hmac.compare_digest(token.strip().encode(), self.api_key.encode()):
            raise HTTPException(401, "Invalid API key")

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
        """Enter the request's turn on ``stack``; request errors become HTTP errors."""
        from fastapi import HTTPException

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
            raise HTTPException(400, str(e)) from e
        except ResponseNotFoundError as e:
            raise HTTPException(404, str(e)) from e
        except ConversationConflictError as e:
            raise HTTPException(409, str(e)) from e

    async def create_chat_completion(self, request: ChatCompletionRequest) -> Response:
        """Handle chat completion requests (stateless: the client sends the conversation)."""
        from fastapi import HTTPException

        try:
            request_input = parse_messages(request)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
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
                response = await final_message(turn, request_input.prompt)
        except Exception as e:
            self.log.exception("Error processing chat completion")
            raise HTTPException(500, f"Error: {e!s}") from e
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

    async def create_response(
        self,
        req_body: ResponseRequest,
    ) -> ResponsesResponse | StreamingResponse:
        """Handle response creation requests.

        ``previous_response_id`` continues the conversation of that response: in its
        session if it is the latest, else in a fork of it (see ``conversations``).
        """
        from fastapi import HTTPException

        try:
            request_input = parse_input(req_body)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        model = req_body.model or self.agent.name
        stack = AsyncExitStack()
        turn = await self._open_turn(
            stack,
            request_input,
            model=req_body.model,
            previous_response_id=req_body.previous_response_id,
            store=req_body.store,
        )
        if req_body.stream:
            from agentpool_server.openai_api_server.responses.stream_adapter import (
                ResponsesStreamAdapter,
                stream_responses,
            )

            adapter = ResponsesStreamAdapter(req_body, model=model, response_id=turn.response_id)

            async def _stream() -> AsyncGenerator[str]:
                async with stack:
                    async for line in stream_responses(turn, request_input.prompt, adapter):
                        yield line

            return StreamingResponse(
                _stream(),
                media_type="text/event-stream",
                background=BackgroundTask(stack.aclose),  # If the stream never ran
            )
        try:
            async with stack:
                return await handle_request(req_body, turn, request_input.prompt, model)
        except Exception as e:
            self.log.exception("Error processing response")
            raise HTTPException(500, str(e)) from e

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
