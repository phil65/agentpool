"""The function tools of a request: the model calls them, the client runs them.

A call waits in the running turn for the client's result, like a tool confirmation waits
for the user: the session is ``requires_action`` meanwhile. The response ends with the
call as a ``function_call`` item; the client sends the result as ``function_call_output``
in its next request, which hands it to the waiting call and streams the rest of the turn.
A result that doesn't come within the timeout fails the call (the model sees an error).
"""

import asyncio
from dataclasses import dataclass, field
import json
from typing import TYPE_CHECKING, Any

from pydantic_ai import RunContext
from schemez import FunctionSchema

from agentpool.agents.context import AgentContext
from agentpool.resource_providers import StaticResourceProvider
from agentpool.tools.base import FunctionTool
from agentpool.utils.signatures import create_modified_signature


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from agentpool_server.openai_api_server.open_responses.models import FunctionToolParam


DEFAULT_TIMEOUT = 600.0
"""Seconds a call waits for the client's result."""


class ClientToolError(LookupError):
    """A result for a call that isn't waiting."""


@dataclass
class PendingCall:
    """A call of a client tool, waiting for the client's result."""

    call_id: str
    name: str
    arguments: str
    """The arguments, as JSON."""
    result: asyncio.Future[str] = field(repr=False)


class ClientTools:
    """The function tools of a turn's requests, and their calls waiting for the client."""

    def __init__(
        self,
        tools: Sequence[FunctionToolParam],
        *,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        """Offer ``tools`` to the turn.

        Args:
            tools: The request's function tools
            timeout: Seconds a call waits for its result
        """
        self.names = frozenset(tool.name for tool in tools)
        self.pending: dict[str, PendingCall] = {}
        """Calls waiting for their result, by call id."""
        self._on_waiting: Callable[[], None] | None = None
        self._timeout = timeout
        self.provider = StaticResourceProvider(
            name="client-tools", tools=[self._tool(tool) for tool in tools]
        )
        """The tools, as a provider of the turn's session environment."""

    def bind(self, on_waiting: Callable[[], None]) -> None:
        """Call ``on_waiting`` when a call starts waiting.

        The turn's stream checks then whether its response ends, waiting for the client.
        """
        self._on_waiting = on_waiting

    def resolve(self, outputs: dict[str, str]) -> None:
        """Hand the client's results to the calls waiting for them.

        Raises:
            ClientToolError: A result for a call that isn't waiting, or a waiting call
                without a result (all calls of a response are answered at once)
        """
        if unknown := set(outputs) - set(self.pending):
            msg = f"No call waits for these results: {', '.join(sorted(unknown))}"
            raise ClientToolError(msg)
        if missing := set(self.pending) - set(outputs):
            msg = f"Results missing for calls: {', '.join(sorted(missing))}"
            raise ClientToolError(msg)
        for call_id, output in outputs.items():
            call = self.pending[call_id]
            if not call.result.done():
                call.result.set_result(output)

    def _tool(self, tool: FunctionToolParam) -> FunctionTool[str]:
        name = tool.name
        parameters = tool.parameters or {"type": "object", "properties": {}}

        async def call(ctx: RunContext[Any], agent_ctx: AgentContext[Any], **kwargs: Any) -> str:
            call_id = agent_ctx.tool_call_id or ctx.tool_call_id or ""
            return await self._wait(agent_ctx, call_id, name, kwargs)

        schema = {"name": name, "description": tool.description or "", "parameters": parameters}
        function_schema = FunctionSchema.from_dict(schema)
        call.__signature__ = create_modified_signature(  # type: ignore[attr-defined]  # ty:ignore[missing-attribute]
            function_schema.to_python_signature(),
            inject={"ctx": RunContext, "agent_ctx": AgentContext},
        )
        call.__name__ = name
        call.__doc__ = tool.description or ""
        annotations = function_schema.get_annotations()
        call.__annotations__ = {
            **annotations,
            "ctx": RunContext,
            "agent_ctx": AgentContext,
            "return": str,
        }
        return FunctionTool.from_callable(
            call, description_override=tool.description or "", source="client"
        )

    async def _wait(
        self, agent_ctx: AgentContext[Any], call_id: str, name: str, arguments: dict[str, Any]
    ) -> str:
        loop = asyncio.get_running_loop()
        call = PendingCall(call_id, name, json.dumps(arguments), loop.create_future())
        self.pending[call_id] = call
        if self._on_waiting is not None:
            self._on_waiting()
        try:
            with agent_ctx.agent.awaiting_user(agent_ctx.turn_session_id):
                return await asyncio.wait_for(call.result, self._timeout)
        except TimeoutError:
            return f"Error: the client returned no result for {name} within {self._timeout:g}s"
        finally:
            del self.pending[call_id]
