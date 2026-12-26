import asyncio
import base64
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
import json
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit
import uuid

import anyio
from fasta2a.applications import FastA2A  # type: ignore[import-untyped]
from fasta2a.broker import InMemoryBroker  # type: ignore[import-untyped]
from fasta2a.schema import Artifact, Message, Part  # type: ignore[import-untyped]
from fasta2a.storage import InMemoryStorage  # type: ignore[import-untyped]
from fasta2a.worker import Worker  # type: ignore[import-untyped]
from pydantic import TypeAdapter
from pydantic_ai import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ToolCallPart,
    UserPromptPart,
    VideoUrl,
)

from agentpool.agents.events import StreamCompleteEvent
from agentpool.log import get_logger
from agentpool.mime_utils import guess_type
from agentpool.sessions.session import Session
from agentpool.utils.pydantic_ai_helpers import url_from_mime_type


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from fasta2a.broker import Broker
    from fasta2a.schema import AgentProvider, Skill, TaskIdParams, TaskSendParams
    from fasta2a.storage import Storage
    from pydantic_ai import ModelRequestPart, ModelResponsePart, UserContent
    from starlette.middleware import Middleware
    from starlette.routing import Route
    from starlette.types import ExceptionHandler, Lifespan

    from agentpool.agents.base_agent import BaseAgent
    from agentpool.messaging import ChatMessage


logger = get_logger(__name__)

FINAL_STATES = frozenset({"completed", "canceled", "failed", "rejected"})
"""Task states a cancel leaves alone."""


@asynccontextmanager
async def worker_lifespan(
    app: FastA2A, worker: Worker, agent: BaseAgent | None
) -> AsyncGenerator[None]:
    """Custom lifespan that runs the worker during application startup.

    This ensures the worker is started and ready to process tasks as soon as the application
    starts. ``agent`` is entered too unless it is None (its pool owns its lifecycle).
    """
    async with AsyncExitStack() as stack:
        await stack.enter_async_context(app.task_manager)
        if agent is not None:
            await stack.enter_async_context(agent)
        await stack.enter_async_context(worker.run())
        yield


def agent_to_a2a(
    agent: BaseAgent,
    *,
    storage: Storage | None = None,
    broker: Broker | None = None,
    # Agent card
    name: str | None = None,
    url: str = "http://localhost:8000",
    version: str = "1.0.0",
    description: str | None = None,
    provider: AgentProvider | None = None,
    skills: list[Skill] | None = None,
    # Starlette
    debug: bool = False,
    routes: Sequence[Route] | None = None,
    middleware: Sequence[Middleware] | None = None,
    exception_handlers: dict[Any, ExceptionHandler] | None = None,
    lifespan: Lifespan[FastA2A] | None = None,
) -> FastA2A:
    """Create a FastA2A server from an agent."""
    storage = storage or InMemoryStorage()
    broker = broker or InMemoryBroker()
    worker = AgentWorker(agent=agent, broker=broker, storage=storage)
    lifespan = lifespan or partial(worker_lifespan, worker=worker, agent=agent)
    return FastA2A(
        storage=storage,
        broker=broker,
        name=name or agent.name,
        url=url,
        version=version,
        description=description or agent.description,
        provider=provider,
        skills=skills,
        debug=debug,
        routes=routes,
        middleware=middleware,
        exception_handlers=exception_handlers,
        lifespan=lifespan,
    )


@dataclass
class AgentWorker[WorkerOutputT, AgentDepsT](Worker[Session]):  # type: ignore[misc]
    """A worker that uses an agent to execute tasks.

    Each A2A context is a :class:`Session` of the agent (kept as the storage's context, and
    registered in the pool's session registry when the agent has a pool): a task's messages
    are the prompt of a turn in that session, which holds the earlier turns' history.
    """

    agent: BaseAgent[AgentDepsT, WorkerOutputT]
    _runs: dict[str, asyncio.Task[tuple[ChatMessage[WorkerOutputT], str]]] = field(
        default_factory=dict, init=False, repr=False
    )
    """The agent runs of the tasks running now, by task id."""
    _active: set[str] = field(default_factory=set, init=False, repr=False)
    """Tasks being worked on, also before their agent run starts and after it ended."""
    _canceled: set[str] = field(default_factory=set, init=False, repr=False)
    """Running tasks a cancel was asked for (an agent may end a canceled run with a result)."""
    _context_locks: dict[str, asyncio.Lock] = field(default_factory=dict, init=False, repr=False)
    """One lock per active context: its tasks are turns of one session, run one after another."""
    _context_waiters: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    """Active/queued task counts per context, used to evict idle locks."""

    async def _loop(self) -> None:
        """Handle task operations as they come: a cancel reaches a task while it runs.

        (The base worker awaits each operation before taking the next one.)
        """
        async with anyio.create_task_group() as tg:
            async for task_operation in self.broker.receive_task_operations():
                if task_operation["operation"] == "cancel":
                    await self._handle_task_operation(task_operation)
                else:
                    tg.start_soon(self._handle_task_operation, task_operation)

    async def run_task(self, params: TaskSendParams) -> None:
        task = await self.storage.load_task(params["id"])
        if task is None:
            raise ValueError(f"Task {params['id']} not found")  # pragma: no cover
        context_id = task["context_id"]
        lock = self._context_locks.setdefault(context_id, asyncio.Lock())
        self._context_waiters[context_id] = self._context_waiters.get(context_id, 0) + 1
        try:
            async with lock:
                self._active.add(params["id"])
                await self._run_task(params, context_id)
        finally:
            self._active.discard(params["id"])
            self._canceled.discard(params["id"])
            remaining = self._context_waiters[context_id] - 1
            if remaining <= 0:
                self._context_waiters.pop(context_id, None)
                self._context_locks.pop(context_id, None)
            else:
                self._context_waiters[context_id] = remaining

    async def _execute_stream(
        self,
        prompts: list[UserContent],
        session: Session,
        task_id: str,
        context_id: str,
        artifact_id: str,
    ) -> tuple[ChatMessage[WorkerOutputT], str]:
        """Run the agent, publishing its text as chunks of the artifact as it comes.

        Returns the final message and the text that was streamed.
        """
        streamed = ""
        final_message: ChatMessage[WorkerOutputT] | None = None
        async for event in self.agent.run_stream(*prompts, session=session):
            match event:
                case (
                    PartStartEvent(part=TextPart(content=text))
                    | PartDeltaEvent(delta=TextPartDelta(content_delta=text))
                ) if text:
                    chunk = Artifact(
                        artifact_id=artifact_id, name="result", parts=[Part(text=text)]
                    )
                    await self.publish_artifact(
                        task_id, context_id, chunk, append=bool(streamed), last_chunk=False
                    )
                    streamed += text
                case StreamCompleteEvent(message=message):
                    final_message = message
        if final_message is None:
            raise RuntimeError("No final message received from stream")
        return final_message, streamed

    async def _run_task(self, params: TaskSendParams, context_id: str) -> None:
        task_id = params["id"]
        task = await self.storage.load_task(task_id)
        if task is None:
            raise ValueError(f"Task {task_id} not found")  # pragma: no cover
        match task["status"]["state"]:
            case "canceled":  # Canceled while it waited for its turn
                return
            case "submitted":
                pass
            case state:  # pragma: no cover
                raise ValueError(f"Task {task_id} has already been processed (state: {state})")

        await self.storage.update_task(task_id, state="working")
        await self.publish_status(task_id, context_id, "working")
        session = await self.storage.load_context(context_id)
        if session is None:
            session = self._create_session(context_id)
            await self.storage.update_context(context_id, session)
        prompts = [
            content
            for part in _request_parts_from_a2a(params["message"]["parts"])
            for content in _prompt_contents(part)
        ]
        if task_id in self._canceled:  # Canceled since it was loaded, before there was a run
            await self.storage.update_task(task_id, state="canceled")
            return
        artifact_id = str(uuid.uuid4())
        run = asyncio.create_task(
            self._execute_stream(prompts, session, task_id, context_id, artifact_id),
            name=f"a2a-{task_id}",
        )
        self._runs[task_id] = run
        try:
            # ``wait`` doesn't raise when ``run`` is cancelled, only when this task is
            await asyncio.wait({run})
        except asyncio.CancelledError:
            run.cancel()
            raise
        finally:
            del self._runs[task_id]
        if run.cancelled() or task_id in self._canceled:
            logger.info("A2A task canceled", task_id=task_id)
            await self.storage.update_task(task_id, state="canceled")
            return
        try:
            result, streamed = run.result()
            a2a_messages = _collect_response_messages(result)
            artifacts = self.build_artifacts(result.content, artifact_id=artifact_id)
            await self._publish_result(task_id, context_id, artifacts[0], result.content, streamed)
        except Exception:
            await self.storage.update_task(task_id, state="failed")
            raise
        if task_id not in self._canceled:  # Canceled while the result was published
            await self.storage.update_task(
                task_id, state="completed", new_artifacts=artifacts, new_messages=a2a_messages
            )

    async def _publish_result(
        self,
        task_id: str,
        context_id: str,
        artifact: Artifact,
        content: WorkerOutputT,
        streamed: str,
    ) -> None:
        """End the streamed artifact so that a client ends up with the stored one.

        If the streamed text is the result, an empty last chunk closes it. Otherwise (text
        before a tool call, structured output, nothing streamed) the result replaces it:
        without ``append``, an artifact takes the place of the one with the same id.
        """
        if complete := bool(streamed) and streamed == content:
            artifact = Artifact(
                artifact_id=artifact["artifact_id"], name="result", parts=[Part(text="")]
            )
        await self.publish_artifact(task_id, context_id, artifact, append=complete, last_chunk=True)

    def _create_session(self, context_id: str) -> Session:
        if (pool := self.agent.agent_pool) is not None:
            return pool.sessions.create(self.agent.name, session_id=context_id)
        return Session.create(self.agent.name, session_id=context_id)

    async def cancel_task(self, params: TaskIdParams) -> None:
        """Cancel a task: stop its agent run, or keep it from starting.

        A task that already ended keeps its state.
        """
        task_id = params["id"]
        if task_id in self._active:
            self._canceled.add(task_id)
            if (run := self._runs.get(task_id)) is not None:
                run.cancel()  # Its ``run_task`` marks it canceled
                return
            # Before or after the run ``run_task`` may be waiting for a slow stream client:
            # the state is stored here, and it keeps it.
        task = await self.storage.load_task(task_id)
        if task is not None and task["status"]["state"] not in FINAL_STATES:
            await self.storage.update_task(task_id, state="canceled")

    def build_artifacts(
        self, result: WorkerOutputT, *, artifact_id: str | None = None
    ) -> list[Artifact]:
        """Build artifacts from agent result.

        All agent outputs become artifacts to mark them as durable task outputs.
        For string results, we use a text part. For structured data, we use a data part.
        Metadata is included to preserve type information.
        """
        artifact_id = artifact_id or str(uuid.uuid4())
        part = self._convert_result_to_part(result)
        return [Artifact(artifact_id=artifact_id, name="result", parts=[part])]

    def _convert_result_to_part(self, result: WorkerOutputT) -> Part:
        """Convert agent result to a text or data Part.

        For string results, returns a text part.
        For structured data, returns a data part with properly serialized data.
        """
        if isinstance(result, str):
            return Part(text=result)
        output_type = type(result)
        type_adapter = TypeAdapter(output_type)
        data = type_adapter.dump_python(result, mode="json")
        json_schema = type_adapter.json_schema(mode="serialization")
        return Part(data={"result": data}, metadata={"json_schema": json_schema})

    def build_message_history(self, history: list[Message]) -> list[ModelMessage]:
        model_messages: list[ModelMessage] = []
        for message in history:
            if message["role"] == "user":
                model_messages.append(ModelRequest(parts=_request_parts_from_a2a(message["parts"])))
            else:
                model_messages.append(
                    ModelResponse(parts=_response_parts_from_a2a(message["parts"]))
                )
        return model_messages


def _collect_response_messages(result: ChatMessage[Any]) -> list[Message]:
    """Convert an agent's final response messages into A2A history messages."""
    a2a_messages: list[Message] = []
    for message in result.messages:
        if isinstance(message, ModelRequest):
            continue
        a2a_parts = _response_parts_to_a2a(message.parts)
        if a2a_parts:
            msg = Message(role="agent", parts=a2a_parts, message_id=str(uuid.uuid4()))
            a2a_messages.append(msg)
    if not a2a_messages and isinstance(result.content, str):
        # Backends without pydantic-ai messages (callbacks, external agents)
        msg = Message(role="agent", parts=[Part(text=result.content)], message_id=str(uuid.uuid4()))
        a2a_messages.append(msg)
    return a2a_messages


def _request_parts_from_a2a(parts: list[Part]) -> list[ModelRequestPart]:
    """Convert A2A Part objects to pydantic-ai ModelRequestPart objects.

    This handles the conversion from A2A protocol parts (text, file, data) to
    pydantic-ai's internal request parts (UserPromptPart with various content types).

    Args:
        parts: List of A2A Part objects from incoming messages

    Returns:
        List of ModelRequestPart objects for the pydantic-ai agent
    """
    model_parts: list[ModelRequestPart] = []
    for part in parts:
        if "text" in part:
            model_parts.append(UserPromptPart(content=part["text"]))
        elif "raw" in part:
            data = base64.b64decode(part["raw"])
            mime_type = part.get("media_type", "application/octet-stream")
            content: UserContent = BinaryContent(data=data, media_type=mime_type)
            model_parts.append(UserPromptPart(content=[content]))
        elif "url" in part:
            model_parts.append(UserPromptPart(content=[_url_content(part)]))
        elif "data" in part:
            model_parts.append(UserPromptPart(content=json.dumps(part["data"])))
        else:  # pragma: no cover
            raise ValueError(f"Unsupported part: {part}")
    return model_parts


def _url_content(part: Part) -> UserContent:
    """The file at the URL of a part, as the kind of content it is."""
    url = part["url"]
    given = part.get("media_type")
    if given and given != "application/octet-stream":
        return url_from_mime_type(url, given)
    if guessed := guess_type(part.get("filename", "")) or guess_type(urlsplit(url).path):
        return url_from_mime_type(url, guessed)
    if (video := VideoUrl(url=url)).is_youtube:
        return video
    raise ValueError(f"Unknown type of the file, a media type is needed: {url}")


def _prompt_contents(part: ModelRequestPart) -> list[UserContent]:
    """The user contents of a request part, as prompts for ``agent.run``."""
    if not isinstance(part, UserPromptPart):
        return []
    if isinstance(part.content, str):
        return [part.content]
    return list(part.content)


def _response_parts_from_a2a(parts: list[Part]) -> list[ModelResponsePart]:
    """Convert A2A Part objects to pydantic-ai ModelResponsePart objects.

    This handles the conversion from A2A protocol parts (text, file, data) to
    pydantic-ai's internal response parts. Currently only supports text parts
    as agent responses in A2A are expected to be text-based.

    Args:
        parts: List of A2A Part objects from stored agent messages

    Returns:
        List of ModelResponsePart objects for message history
    """
    model_parts: list[ModelResponsePart] = []
    for part in parts:
        if "text" in part:
            model_parts.append(TextPart(content=part["text"]))
        elif "raw" in part or "url" in part:  # pragma: no cover
            raise NotImplementedError("File parts are not supported yet.")
        elif "data" in part:
            model_parts.append(TextPart(content=json.dumps(part["data"])))
        else:  # pragma: no cover
            raise ValueError(f"Unsupported part: {part}")
    return model_parts


def _response_parts_to_a2a(parts: Sequence[ModelResponsePart]) -> list[Part]:
    """Convert pydantic-ai ModelResponsePart objects to A2A Part objects.

    This handles the conversion from pydantic-ai's internal response parts to
    A2A protocol parts. Different part types are handled as follows:
    - TextPart: Converted directly to an A2A text part
    - ThinkingPart: Converted to a text part with metadata indicating it's thinking
    - ToolCallPart: Skipped (internal to agent execution)

    Args:
        parts: List of ModelResponsePart objects from agent response

    Returns:
        List of A2A Part objects suitable for sending via A2A protocol
    """
    a2a_parts: list[Part] = []
    for part in parts:
        match part:
            case TextPart(content=content):
                a2a_parts.append(Part(text=content))
            case ThinkingPart(content=content, id=thinking_id, signature=signature):
                meta = {"type": "thinking", "thinking_id": thinking_id, "signature": signature}
                a2a_parts.append(Part(text=content, metadata=meta))
            case ToolCallPart():
                pass
    return a2a_parts
