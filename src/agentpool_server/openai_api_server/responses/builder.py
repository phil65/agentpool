"""A response, built from the agent's turn: its output items and streaming events.

Streamed and plain responses come from the same builder, so they can't differ: a plain
response is the ``resource`` of a turn whose events nobody streamed.
"""

from dataclasses import dataclass, field
from datetime import datetime
import json
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from pydantic_ai import (
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
)

from agentpool.agents.events import (
    CompactionEvent,
    StreamCompleteEvent,
    ToolCallCompleteEvent,
    ToolCallStartEvent,
)
from agentpool_server.openai_api_server.answer import answer_text
from agentpool_server.openai_api_server.open_responses.models import (
    AllowedToolChoice,
    AllowedToolsParam,
    Error,
    FunctionCall,
    FunctionTool,
    FunctionToolChoice,
    InputTokensDetails,
    Message,
    OutputTextContent,
    OutputTokensDetails,
    ReasoningBody,
    ReasoningTextContent,
    ResponseResource,
    SpecificFunctionParam,
    TextField,
    TextResponseFormat,
    Usage,
)
from agentpool_server.openai_api_server.responses.items import dump, tool_call_item


if TYPE_CHECKING:
    from pydantic_ai import RunUsage

    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool_server.openai_api_server.open_responses.models import CreateResponseBody
    from agentpool_server.openai_api_server.responses.items import (
        AgentToolCall,
        OpenAIMcpCall,
        ToolItemStyle,
    )

    type ResponseStatus = Literal["in_progress", "completed", "failed", "incomplete"]
    type OutputItem = Message | ReasoningBody | FunctionCall | AgentToolCall | OpenAIMcpCall

type Event = dict[str, Any]


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


def _tool_choice(
    request: CreateResponseBody,
) -> FunctionToolChoice | Literal["none", "auto", "required"] | AllowedToolChoice:
    match request.tool_choice:
        case None:
            return "auto"
        case SpecificFunctionParam(name=name):
            return FunctionToolChoice(name=name)
        case AllowedToolsParam(tools=tools, mode=mode):
            choices = [FunctionToolChoice(name=tool.name) for tool in tools]
            return AllowedToolChoice(tools=choices, mode=mode or "auto")
        case str() as literal:
            return literal


class CacheInputTokensDetails(InputTokensDetails):
    """Input token details with ``cache_write_tokens`` (an allowed extension field).

    OpenAI's API sends it, and its SDKs' types require it.
    """

    cache_write_tokens: int = 0


def usage_of(usage: RunUsage) -> Usage:
    """The usage of a turn."""
    details = CacheInputTokensDetails(
        cached_tokens=usage.cache_read_tokens, cache_write_tokens=usage.cache_write_tokens
    )
    return Usage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.input_tokens + usage.output_tokens,
        input_tokens_details=details,
        output_tokens_details=OutputTokensDetails(reasoning_tokens=usage.output_reasoning_tokens),
    )


def _arguments(raw: dict[str, Any]) -> str:
    return json.dumps(raw, ensure_ascii=False)


@dataclass
class _OpenMessage:
    item_id: str
    output_index: int
    text: list[str] = field(default_factory=list)


@dataclass
class _OpenReasoning:
    item_id: str
    output_index: int
    text: list[str] = field(default_factory=list)


@dataclass
class ResponseBuilder:
    """The response of one turn, as its events arrive."""

    request: CreateResponseBody
    response_id: str
    model: str
    """What the response names as its model (the request's, else the agent's name)."""
    tool_items: ToolItemStyle
    client_tools: frozenset[str] = frozenset()
    """Names of the request's function tools: their calls are ``function_call`` items."""
    created_at: int = field(default_factory=lambda: int(datetime.now().timestamp()))
    completed_at: int | None = None
    output: list[OutputItem] = field(default_factory=list)
    usage: Usage | None = None
    final_text: str | None = None
    """The turn's final message, if it ended in this response."""
    _sequence: int = 0
    _text_streamed: bool = False
    """Whether any text was streamed in this response (the final answer may be none)."""
    _message: _OpenMessage | None = None
    _reasoning: _OpenReasoning | None = None
    _tool_calls: dict[str, int] = field(default_factory=dict)
    """Output index of each tool call, by its id."""
    _client_calls: dict[str, FunctionCall] = field(default_factory=dict)
    """Calls for the client, by id: items of the response once the turn waits for them."""
    _running: set[str] = field(default_factory=set)
    """Ids of the tool calls started in this response and not completed yet."""
    _completed: set[str] = field(default_factory=set)
    """Ids of the tool calls completed in this response."""

    def resource(self, status: ResponseStatus, error: Error | None = None) -> dict[str, Any]:
        """The response object as it stands."""
        request = self.request
        text = TextField(format=TextResponseFormat())
        if request.text is not None and request.text.verbosity is not None:
            text = TextField(format=TextResponseFormat(), verbosity=request.text.verbosity)
        resource = ResponseResource(
            id=self.response_id,
            created_at=self.created_at,
            completed_at=self.completed_at,
            status=status,
            incomplete_details=None,
            model=self.model,
            previous_response_id=request.previous_response_id,
            instructions=request.instructions,
            output=[],
            error=error,
            tools=[
                FunctionTool(
                    name=tool.name,
                    description=tool.description,
                    parameters=tool.parameters.model_dump() if tool.parameters else None,
                    strict=tool.strict,
                )
                for tool in request.tools or []
            ],
            tool_choice=_tool_choice(request),
            truncation=request.truncation or "disabled",
            parallel_tool_calls=(
                True if request.parallel_tool_calls is None else request.parallel_tool_calls
            ),
            text=text,
            top_p=1.0 if request.top_p is None else request.top_p,
            presence_penalty=request.presence_penalty or 0.0,
            frequency_penalty=request.frequency_penalty or 0.0,
            top_logprobs=request.top_logprobs or 0,
            temperature=1.0 if request.temperature is None else request.temperature,
            reasoning=None,
            usage=self.usage,
            max_output_tokens=request.max_output_tokens,
            max_tool_calls=request.max_tool_calls,
            store=True if request.store is None else request.store,
            background=False,
            service_tier=request.service_tier or "default",
            metadata=request.metadata or {},
            safety_identifier=request.safety_identifier,
            prompt_cache_key=request.prompt_cache_key,
        )
        payload: dict[str, Any] = dump(resource)
        payload["output"] = [dump(item) for item in self.output]
        return payload

    # --- events -------------------------------------------------------------------------

    def _event(self, event_type: str, **fields: Any) -> Event:
        self._sequence += 1
        return {"type": event_type, "sequence_number": self._sequence, **fields}

    def start(self) -> list[Event]:
        """The events opening the stream."""
        return [
            self._event("response.created", response=self.resource("in_progress")),
            self._event("response.in_progress", response=self.resource("in_progress")),
        ]

    def handle(self, event: RichAgentStreamEvent[Any]) -> list[Event]:  # noqa: PLR0911
        """The events of one agent event (none for those a response doesn't show)."""
        match event:
            case PartStartEvent(part=TextPart(content=text)) if text:
                return self._text(text)
            case PartDeltaEvent(delta=TextPartDelta(content_delta=text)) if text:
                return self._text(text)
            case PartStartEvent(part=ThinkingPart(content=text)) if text:
                return self._thinking(text)
            case PartDeltaEvent(delta=ThinkingPartDelta(content_delta=str(text))) if text:
                return self._thinking(text)
            case ToolCallStartEvent(tool_call_id=call_id, tool_name=name, raw_input=raw) if (
                call_id not in self._tool_calls and call_id not in self._client_calls
            ):
                return self._tool_started(call_id, name, raw)
            case ToolCallCompleteEvent(tool_call_id=call_id) if call_id in self._tool_calls:
                return self._tool_completed(event)
            case ToolCallCompleteEvent(tool_call_id=call_id) if call_id in self._client_calls:
                # Failed before the turn waited for it (invalid arguments): the client never sees it
                del self._client_calls[call_id]
                self._running.discard(call_id)
                self._completed.add(call_id)
                return []
            case CompactionEvent(phase=phase):
                # An extension event (ignorable): the agent compacted its context
                return [self._event("agentpool:compaction", phase=phase)]
            case StreamCompleteEvent(message=message):
                self.usage = usage_of(message.usage)
                self.final_text = answer_text(message.content)
                # A structured answer never arrives as text events: it is sent here, as JSON
                if isinstance(message.content, str) or self._text_streamed:
                    return []
                return self._text(self.final_text)
            case _:
                return []

    def complete(self) -> list[Event]:
        """The events closing a turn that ended."""
        events = self._close_open_items()
        self.completed_at = int(datetime.now().timestamp())
        events.append(self._event("response.completed", response=self.resource("completed")))
        return events

    def waits_for(self, pending: set[str], step_calls: set[str]) -> bool:
        """Whether the turn waits for the client only.

        Every call of the model step (``step_calls``) either waits for the client
        (``pending``, and its start was streamed) or is done (a server tool's, streamed),
        and no other started tool call is still running.
        """
        if not pending or self._running != pending:
            return False
        return step_calls <= pending | self._completed

    def pause(self) -> list[Event]:
        """The events closing the response while its turn waits for the client's results.

        The response is complete (its ``function_call`` items are what the client acts
        on); the turn goes on in the response the client's results start.
        """
        events = self._close_open_items()
        for call in self._client_calls.values():
            position = {"output_index": len(self.output)}
            self.output.append(call)
            added = call.model_copy(update={"status": "in_progress"})
            events += [
                self._event("response.output_item.added", **position, item=dump(added)),
                self._event("response.output_item.done", **position, item=dump(call)),
            ]
        return [*events, *self.complete()]

    def fail(self, message: str, *, code: str = "server_error") -> list[Event]:
        """The events of a turn that failed: an error, then the failed response."""
        events = self._close_open_items()
        events.append(
            self._event(
                "error",
                error={"type": "server_error", "code": code, "message": message, "param": None},
            )
        )
        error = Error(code=code, message=message)
        events.append(self._event("response.failed", response=self.resource("failed", error)))
        return events

    # --- items --------------------------------------------------------------------------

    def _text(self, text: str) -> list[Event]:
        self._text_streamed = True
        events = self._close_reasoning()
        if self._message is None:
            self._message = _OpenMessage(_new_id("msg"), len(self.output))
            self.output.append(
                Message(
                    id=self._message.item_id, status="in_progress", role="assistant", content=[]
                )
            )
            item = dump(self.output[-1])
            part = dump(OutputTextContent(text="", annotations=[]))
            events += [
                self._event(
                    "response.output_item.added",
                    output_index=self._message.output_index,
                    item=item,
                ),
                self._event(
                    "response.content_part.added",
                    item_id=self._message.item_id,
                    output_index=self._message.output_index,
                    content_index=0,
                    part=part,
                ),
            ]
        self._message.text.append(text)
        events.append(
            self._event(
                "response.output_text.delta",
                item_id=self._message.item_id,
                output_index=self._message.output_index,
                content_index=0,
                delta=text,
            )
        )
        return events

    def _thinking(self, text: str) -> list[Event]:
        events = self._close_message()
        if self._reasoning is None:
            self._reasoning = _OpenReasoning(_new_id("rs"), len(self.output))
            self.output.append(ReasoningBody(id=self._reasoning.item_id, summary=[], content=[]))
            events.append(
                self._event(
                    "response.output_item.added",
                    output_index=self._reasoning.output_index,
                    item=dump(self.output[-1]),
                )
            )
        self._reasoning.text.append(text)
        events.append(
            self._event(
                "response.reasoning.delta",
                item_id=self._reasoning.item_id,
                output_index=self._reasoning.output_index,
                content_index=0,
                delta=text,
            )
        )
        return events

    def _tool_started(self, call_id: str, name: str, raw: dict[str, Any]) -> list[Event]:
        events = self._close_open_items()
        self._running.add(call_id)
        if name in self.client_tools:  # The client runs it: a function call to act on
            self._client_calls[call_id] = FunctionCall(
                id=f"fc_{call_id}",
                call_id=call_id,
                name=name,
                arguments=_arguments(raw),
                status="completed",
            )
            return events
        self._tool_calls[call_id] = len(self.output)
        item = tool_call_item(
            self.tool_items,
            call_id=call_id,
            status="in_progress",
            name=name,
            arguments=_arguments(raw),
        )
        self.output.append(item)
        events.append(
            self._event(
                "response.output_item.added",
                output_index=self._tool_calls[call_id],
                item=dump(item),
            )
        )
        return events

    def _tool_completed(self, event: ToolCallCompleteEvent) -> list[Event]:
        self._running.discard(event.tool_call_id)
        self._completed.add(event.tool_call_id)
        index = self._tool_calls[event.tool_call_id]
        started = self.output[index]
        assert not isinstance(started, Message | ReasoningBody | FunctionCall)
        failed = event.error is not None
        item = tool_call_item(
            self.tool_items,
            call_id=event.tool_call_id,
            status="failed" if failed else "completed",
            name=started.name,
            arguments=started.arguments,
            output=None if failed else str(event.tool_result),
            error=event.error,
        )
        self.output[index] = item
        return [self._event("response.output_item.done", output_index=index, item=dump(item))]

    def _close_open_items(self) -> list[Event]:
        return [*self._close_reasoning(), *self._close_message()]

    def _close_message(self) -> list[Event]:
        if (message := self._message) is None:
            return []
        self._message = None
        text = "".join(message.text)
        part = OutputTextContent(text=text, annotations=[])
        done = Message(id=message.item_id, status="completed", role="assistant", content=[part])
        self.output[message.output_index] = done
        position = {"item_id": message.item_id, "output_index": message.output_index}
        return [
            self._event("response.output_text.done", **position, content_index=0, text=text),
            self._event("response.content_part.done", **position, content_index=0, part=dump(part)),
            self._event(
                "response.output_item.done", output_index=message.output_index, item=dump(done)
            ),
        ]

    def _close_reasoning(self) -> list[Event]:
        if (reasoning := self._reasoning) is None:
            return []
        self._reasoning = None
        text = "".join(reasoning.text)
        done = ReasoningBody(
            id=reasoning.item_id, summary=[], content=[ReasoningTextContent(text=text)]
        )
        self.output[reasoning.output_index] = done
        return [
            self._event(
                "response.reasoning.done",
                item_id=reasoning.item_id,
                output_index=reasoning.output_index,
                content_index=0,
                text=text,
            ),
            self._event(
                "response.output_item.done", output_index=reasoning.output_index, item=dump(done)
            ),
        ]


def sse(event: Event) -> str:
    """``event`` as a server-sent event."""
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
