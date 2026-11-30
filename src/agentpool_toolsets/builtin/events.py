"""Toolset to publish custom events (served by ``serve-mcp`` as ``pool.event``)."""

from typing import Any

from pydantic_ai import ModelRetry
from pydantic_core import to_json

from agentpool.agents.context import AgentContext  # noqa: TC001
from agentpool.resource_providers import StaticResourceProvider


MAX_DATA_BYTES = 16 * 1024
"""Largest ``data`` (as JSON) an event may carry: events announce, they don't transport."""


async def publish_event(ctx: AgentContext, topic: str, data: dict[str, Any] | None = None) -> str:
    """Publish an event that subscribers of this pool receive (MCP event ``pool.event``).

    Keep it small: what happened and the IDs needed to look things up, not whole documents.

    Args:
        ctx: Agent context.
        topic: What happened, as a dotted name such as ``review.done`` or ``deploy.requested``.
        data: Details as a JSON object (at most 16 KiB).
    """
    if ctx.pool is None:
        raise ModelRetry("Events need an agent pool; this agent runs outside of one.")
    if not (topic := topic.strip()):
        raise ModelRetry("The topic must not be empty.")
    size = len(to_json(data or {}, fallback=str))
    if size > MAX_DATA_BYTES:
        msg = f"data is {size} bytes as JSON, at most {MAX_DATA_BYTES}: publish IDs, not content."
        raise ModelRetry(msg)
    ctx.pool.activity.event(topic, data, agent=ctx.agent.name, session_id=ctx.turn_session_id)
    return f"Published event {topic!r}."


class EventsTools(StaticResourceProvider):
    """Provider of the ``publish_event`` tool."""

    def __init__(self, name: str = "events") -> None:
        super().__init__(name=name)
        self._tools = [self.create_tool(publish_event, category="other")]
