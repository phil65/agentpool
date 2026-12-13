"""A scripted AG-UI agent, reached over an in-process HTTP transport."""

import json
from typing import TYPE_CHECKING, Any

import httpx2


if TYPE_CHECKING:
    from collections.abc import Callable

    from agentpool.agents.agui_agent import AGUIAgent

    type Event = dict[str, Any]
    type Reply = list[Event]


def text(message_id: str, content: str, **fields: Any) -> list[Event]:
    """A text message (of the agent, unless ``fields`` say otherwise)."""
    return [
        {"type": "TEXT_MESSAGE_START", "messageId": message_id, "role": "assistant", **fields},
        {"type": "TEXT_MESSAGE_CONTENT", "messageId": message_id, "delta": content},
        {"type": "TEXT_MESSAGE_END", "messageId": message_id},
    ]


def call(call_id: str, name: str, arguments: str = "{}", **fields: Any) -> list[Event]:
    """A tool call."""
    return [
        {"type": "TOOL_CALL_START", "toolCallId": call_id, "toolCallName": name, **fields},
        {"type": "TOOL_CALL_ARGS", "toolCallId": call_id, "delta": arguments},
        {"type": "TOOL_CALL_END", "toolCallId": call_id},
    ]


def result(call_id: str, content: Any, message_id: str = "r1") -> Event:
    """The agent's own result of a call."""
    return {
        "type": "TOOL_CALL_RESULT",
        "messageId": message_id,
        "toolCallId": call_id,
        "content": content,
    }


START: Event = {"type": "RUN_STARTED", "threadId": "t", "runId": "r", "protocolVersion": "1.0"}
FINISH: Event = {"type": "RUN_FINISHED", "threadId": "t", "runId": "r"}


def run(*events: Event, **finish: Any) -> Reply:
    """A run that ends properly, with the ``finish`` fields (``outcome``, ``usage``)."""
    return [START, *events, {**FINISH, **finish}]


class Producer:
    """Answers each request with the next reply, and keeps the requests."""

    def __init__(self, *replies: Reply | Callable[[httpx2.Request], httpx2.Response]) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        reply = self.replies.pop(0)
        if not isinstance(reply, list):
            return reply(request)
        stream = "".join(f"data: {json.dumps(event)}\n\n" for event in reply)
        return httpx2.Response(
            200, content=stream.encode(), headers={"Content-Type": "text/event-stream"}
        )

    def connect(self, agent: AGUIAgent) -> None:
        """Make ``agent`` talk to this producer."""
        agent._client = httpx2.AsyncClient(transport=httpx2.MockTransport(self._handle))

    def roles(self, request: int) -> list[str]:
        """The roles of the messages of a request."""
        return [message["role"] for message in self.requests[request]["messages"]]
