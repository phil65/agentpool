"""Tests for the pydantic-ai tool wrapping of native agents."""

import annotationlib
import inspect

from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults

from agentpool import Agent
from agentpool.agents.native_agent.tool_wrapping import ToolGate, approval_handler


async def test_approval_handler_annotations_resolve_at_runtime() -> None:
    """The approval handler's annotations evaluate (pydantic-ai inspects its signature).

    Regression test for https://github.com/phil65/agentpool/issues/67: with PEP 649 an
    annotation naming a TYPE_CHECKING-only import raised NameError once pydantic-ai called
    ``inspect.signature`` on the handler.
    """
    async with Agent(name="approver", model="test") as agent:
        handler = approval_handler(ToolGate(agent.get_context(), {})).handler

    hints = annotationlib.get_annotations(handler, format=annotationlib.Format.VALUE)
    assert hints["requests"] is DeferredToolRequests
    assert hints["return"] is DeferredToolResults
    assert list(inspect.signature(handler).parameters) == ["ctx", "requests"]
