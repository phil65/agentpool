"""The function tools of a request: the model calls them, the client runs them.

A call waits in the running turn for the client's result, like a tool confirmation waits
for the user: the session is ``requires_action`` meanwhile. The response ends with the
call (OpenAI: a ``function_call`` item; AG-UI: a tool call without a result); the client
sends the result with its next request, which hands it to the waiting call and streams the
rest of the turn.
A turn whose results don't come in time is cancelled (``live_turns``).
"""

import asyncio
from dataclasses import dataclass, field
import inspect
import json
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import BaseModel
from pydantic_ai import ModelResponse, RunContext, ToolCallPart
from schemez.functionschema.typedefs import ToolParameters

from agentpool.agents.context import AgentContext
from agentpool.resource_providers import StaticResourceProvider
from agentpool.tools.base import FunctionTool


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from pydantic_ai import UserContent
    from schemez import OpenAIFunctionDefinition

    type ClientResult = str | list[UserContent]


AGENT_CTX_PARAM = "_agentpool_agent_ctx"
"""Where the tool gets its agent context (a name client schemas can't use)."""


class ClientTool(Protocol):
    """A tool a request offers."""

    @property
    def name(self) -> str:
        """Its name."""
        ...

    @property
    def description(self) -> str | None:
        """What it does."""
        ...

    @property
    def parameters(self) -> Any:
        """The JSON schema of its parameters (None: it takes none)."""
        ...


class ClientToolError(LookupError):
    """Results that don't fit the calls waiting for them."""


class ClientToolSchemaError(ValueError):
    """A client tool's schema can't be offered."""


@dataclass
class PendingCall:
    """A call of a client tool, waiting for the client's result."""

    call_id: str
    name: str
    arguments: str
    """The arguments, as JSON."""
    result: asyncio.Future[ClientResult] = field(repr=False)


def _parameters(tool_name: str, schema: Any) -> ToolParameters:
    """The parameters of a client tool (an object schema).

    Raises:
        ClientToolSchemaError: Not an object schema, or a reserved parameter name
    """
    if isinstance(schema, BaseModel):  # Open Responses: a class that allows anything
        schema = schema.model_dump()
    if not isinstance(schema, dict) or schema.get("type", "object") != "object":
        msg = f"Tool {tool_name!r}: parameters must be an object schema"
        raise ClientToolSchemaError(msg)
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        msg = f"Tool {tool_name!r}: properties must be an object"
        raise ClientToolSchemaError(msg)
    if AGENT_CTX_PARAM in properties:
        msg = f"Tool {tool_name!r}: the parameter name {AGENT_CTX_PARAM!r} is reserved"
        raise ClientToolSchemaError(msg)
    parameters = ToolParameters(type="object", properties=dict(properties))
    if isinstance(required := schema.get("required"), list):
        parameters["required"] = [str(name) for name in required]
    if isinstance(definitions := schema.get("$defs"), dict):
        parameters["$defs"] = dict(definitions)
    return parameters


class ClientTools:
    """The function tools of a turn's requests, and their calls waiting for the client."""

    def __init__(self, tools: Sequence[ClientTool]) -> None:
        """Offer ``tools`` to the turn.

        Args:
            tools: The request's function tools
        """
        self.names = frozenset(tool.name for tool in tools)
        self.pending: dict[str, PendingCall] = {}
        """Calls waiting for their result, by call id."""
        self.step_calls: set[str] = set()
        """Ids of all tool calls (client and server) of the model step a call waits in."""
        self._on_waiting: Callable[[], None] | None = None
        self.provider = StaticResourceProvider(
            name="client-tools", tools=[self._tool(tool) for tool in tools]
        )
        """The tools, as a provider of the turn's session environment."""

    def bind(self, on_waiting: Callable[[], None]) -> None:
        """Call ``on_waiting`` when a call starts waiting.

        The turn's stream checks then whether its response ends, waiting for the client.
        """
        self._on_waiting = on_waiting

    def resolve(self, outputs: Mapping[str, ClientResult]) -> None:
        """Hand the client's results to the calls waiting for them.

        Results of other calls (earlier rounds, a client replaying its conversation) are
        left alone.

        Raises:
            ClientToolError: A waiting call without a result (all calls of a response are
                answered at once)
        """
        outputs = {call_id: out for call_id, out in outputs.items() if call_id in self.pending}
        if missing := set(self.pending) - set(outputs):
            msg = f"Results missing for calls: {', '.join(sorted(missing))}"
            raise ClientToolError(msg)
        for call_id, output in outputs.items():
            # At once: until the call goes on, it would count as waiting for the client
            call = self.pending.pop(call_id)
            if not call.result.done():
                call.result.set_result(output)

    def _tool(self, tool: ClientTool) -> FunctionTool[Any]:
        name = tool.name
        parameters = _parameters(name, tool.parameters or {})

        # The client's schema is the tool's (any property names, even ones that are no
        # Python identifiers): the arguments arrive as they are, in ``kwargs``
        async def call(ctx: RunContext[Any], /, **kwargs: Any) -> ClientResult:
            agent_ctx = kwargs.pop(AGENT_CTX_PARAM)
            assert isinstance(agent_ctx, AgentContext)
            return await self._wait(ctx, agent_ctx, ctx.tool_call_id or "", name, kwargs)

        signature = inspect.Signature(
            [
                inspect.Parameter("ctx", inspect.Parameter.POSITIONAL_ONLY, annotation=RunContext),
                inspect.Parameter(
                    AGENT_CTX_PARAM, inspect.Parameter.KEYWORD_ONLY, annotation=AgentContext
                ),
                inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD, annotation=Any),
            ],
            return_annotation=str,
        )
        call.__signature__ = signature  # type: ignore[attr-defined]  # ty:ignore[missing-attribute]
        call.__annotations__ = {
            "ctx": RunContext,
            AGENT_CTX_PARAM: AgentContext,
            "kwargs": Any,
            "return": str,
        }
        schema: OpenAIFunctionDefinition = {
            "name": name,
            "description": tool.description or "",
            "parameters": parameters,
        }
        return FunctionTool.from_callable(
            call,
            name_override=name,
            description_override=tool.description or "",
            schema_override=schema,
            source="client",
        )

    async def _wait(
        self,
        ctx: RunContext[Any],
        agent_ctx: AgentContext[Any],
        call_id: str,
        name: str,
        arguments: dict[str, Any],
    ) -> ClientResult:
        loop = asyncio.get_running_loop()
        call = PendingCall(call_id, name, json.dumps(arguments), loop.create_future())
        # Every call of this model step: the response ends only once all of them wait for
        # the client or are done (server tools of the step run meanwhile)
        if ctx.messages and isinstance(step := ctx.messages[-1], ModelResponse):
            self.step_calls = {p.tool_call_id for p in step.parts if isinstance(p, ToolCallPart)}
        self.step_calls.add(call_id)
        self.pending[call_id] = call
        if self._on_waiting is not None:
            self._on_waiting()
        try:
            with agent_ctx.agent.awaiting_user(agent_ctx.turn_session_id):
                return await call.result
        finally:
            self.pending.pop(call_id, None)
