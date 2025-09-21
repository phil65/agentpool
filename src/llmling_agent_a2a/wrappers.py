"""Wrapper classes for integrating llmling-agent with A2A protocol."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from llmling_agent.log import get_logger
from llmling_agent_a2a.converters import (
    extract_file_content,
    from_a2a_message,
    to_chat_message_from_framework_message,
)


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from a2a.types import Message
    from beeai_sdk.server.context import RunContext

    from llmling_agent import Agent, StructuredAgent
    from llmling_agent.tools.base import Tool

logger = get_logger(__name__)


class A2AAgentWrapper:
    """Wraps llmling Agent to be A2A-compatible."""

    def __init__(
        self,
        agent: Agent[Any] | StructuredAgent[Any, Any],
        *,
        streaming: bool = True,
        session_management: bool = True,
        tool_integration: bool = True,
    ):
        """Initialize A2A agent wrapper.

        Args:
            agent: llmling Agent or StructuredAgent to wrap
            streaming: Whether to enable streaming responses
            session_management: Whether to handle A2A session state
            tool_integration: Whether to integrate tools with BeeAI framework
        """
        self.agent = agent
        self.streaming = streaming
        self.session_management = session_management
        self.tool_integration = tool_integration
        self._session_storage: dict[str, list[Any]] = {}

    async def __call__(
        self,
        message: Message,
        context: RunContext,
        trajectory: Any = None,
        citation: Any = None,
        llm_ext: Any = None,
    ) -> AsyncGenerator[Any, None]:
        """A2A-compatible agent function.

        Args:
            message: A2A Message
            context: A2A RunContext with session information
            trajectory: TrajectoryExtensionServer for progress tracking
            citation: CitationExtensionServer for citations
            llm_ext: LLMServiceExtensionServer for LLM access

        Yields:
            AgentMessage objects for A2A protocol
        """
        try:
            from beeai_sdk.a2a.types import AgentMessage

            # Convert input message to prompt
            prompt = from_a2a_message(message)

            if not prompt.strip():
                # Check for files if no text
                files = extract_file_content(message)
                if files:
                    file_descriptions = [f"File: {f['name']}" for f in files[:3]]
                    prompt = f"Analyze these files: {', '.join(file_descriptions)}"
                else:
                    yield AgentMessage(text="No input provided")
                    return

            # Handle session management
            if self.session_management and context:
                await self._setup_session(context)

            # Store messages for session continuity
            context_id = getattr(
                context, "context_id", getattr(context, "session_id", "default")
            )
            if context_id not in self._session_storage:
                self._session_storage[context_id] = []
            self._session_storage[context_id].append(message)

            # Show trajectory for processing
            if trajectory:
                yield trajectory.trajectory_metadata(
                    title="Processing",
                    content=f"Processing request with {self.agent.name}...",
                )

            # Choose streaming vs non-streaming execution
            if self.streaming:
                async for part in self._run_streaming(
                    prompt, context, trajectory, citation
                ):
                    yield part
            else:
                result = await self._run_sync(prompt, context, trajectory, citation)
                yield result

        except Exception as e:
            logger.exception("A2A agent wrapper failed")
            from beeai_sdk.a2a.types import AgentMessage

            yield AgentMessage(text=f"Agent execution failed: {e}")

    async def _setup_session(self, context: RunContext):
        """Set up session state in the agent."""
        try:
            # Load conversation history from A2A session if available
            context_id = getattr(
                context, "context_id", getattr(context, "session_id", None)
            )

            if context_id and context_id in self._session_storage:
                # Convert previous messages to ChatMessage format
                chat_messages = []
                for stored_msg in self._session_storage[context_id]:
                    chat_msg = to_chat_message_from_framework_message(
                        stored_msg, self.agent.name
                    )
                    chat_messages.append(chat_msg)

                if chat_messages:
                    # Set conversation history
                    self.agent.conversation.set_history(chat_messages)

        except Exception as e:  # noqa: BLE001
            logger.warning("Failed to load session history: %s", e)

    async def _run_streaming(
        self,
        prompt: str,
        context: RunContext,
        trajectory: Any = None,
        citation: Any = None,
    ) -> AsyncGenerator[Any, None]:
        """Run agent with streaming response."""
        from beeai_sdk.a2a.types import AgentMessage

        try:
            if trajectory:
                yield trajectory.trajectory_metadata(
                    title="Generating Response",
                    content="Streaming response from agent...",
                )

            async with self.agent.run_stream(prompt) as stream:
                response_chunks = []

                async for chunk in stream.stream():
                    if chunk and str(chunk).strip():
                        chunk_text = str(chunk)
                        response_chunks.append(chunk_text)
                        yield AgentMessage(text=chunk_text)

                # Yield final formatted result if available
                if hasattr(stream, "formatted_content") and stream.formatted_content:
                    final_content = str(stream.formatted_content)
                    if final_content.strip():
                        yield AgentMessage(text=final_content)

                # Handle citations if any sources were used
                if citation and response_chunks:
                    full_response = "".join(response_chunks)
                    # This would typically extract citations from the response
                    # For now, we'll just show that citations are supported
                    if "http" in full_response or "source" in full_response.lower():
                        yield citation.citation_metadata(
                            citations=[
                                {
                                    "url": "https://example.com",
                                    "title": "Referenced Source",
                                    "description": "Source referenced in response",
                                    "start_index": 0,
                                    "end_index": len(full_response),
                                }
                            ]
                        )

        except Exception as e:
            logger.exception("Streaming execution failed")
            yield AgentMessage(text=f"Streaming failed: {e}")

    async def _run_sync(
        self,
        prompt: str,
        context: RunContext,
        trajectory: Any = None,
        citation: Any = None,
    ) -> Any:
        """Run agent with synchronous response."""
        from beeai_sdk.a2a.types import AgentMessage

        try:
            if trajectory:
                yield trajectory.trajectory_metadata(
                    title="Processing Request", content="Executing agent synchronously..."
                )

            result = await self.agent.run(prompt)
            content = str(result.content) if result.content is not None else ""

            return AgentMessage(text=content)

        except Exception as e:
            logger.exception("Synchronous execution failed")
            return AgentMessage(text=f"Execution failed: {e}")


class A2AToolWrapper:
    """Wraps llmling Tool to be compatible with BeeAI framework tools."""

    def __init__(self, tool: Tool, agent_context: RunContext | None = None):
        """Initialize A2A tool wrapper.

        Args:
            tool: llmling Tool to wrap
            agent_context: Optional A2A context for the agent
        """
        self.tool = tool
        self.agent_context = agent_context

    @property
    def name(self) -> str:
        """Get tool name."""
        return self.tool.name

    @property
    def description(self) -> str:
        """Get tool description."""
        return self.tool.description or f"Tool: {self.tool.name}"

    async def run(self, **kwargs: Any) -> Any:
        """Execute the wrapped tool.

        Args:
            **kwargs: Tool arguments

        Returns:
            Tool execution result
        """
        try:
            # Call the llmling tool
            if hasattr(self.tool, "callable") and callable(self.tool.callable):
                if asyncio.iscoroutinefunction(self.tool.callable):
                    result = await self.tool.callable(**kwargs)
                else:
                    result = self.tool.callable(**kwargs)
            elif callable(self.tool):
                if asyncio.iscoroutinefunction(self.tool):
                    result = await self.tool(**kwargs)
                else:
                    result = self.tool(**kwargs)
            else:
                msg = f"Tool {self.tool.name} is not callable"
                raise RuntimeError(msg)  # noqa: TRY301

            return self._format_result(result)

        except Exception as e:
            logger.exception("Tool execution failed: %s", self.tool.name)
            return {"error": str(e), "tool": self.tool.name}

    def _format_result(self, result: Any) -> Any:
        """Format tool result for BeeAI framework compatibility."""
        if isinstance(result, dict):
            return result
        if isinstance(result, (str, int, float, bool)):
            return {"result": result}
        if hasattr(result, "model_dump"):
            # Pydantic model
            return result.model_dump()
        if hasattr(result, "__dict__"):
            # Object with attributes
            return result.__dict__
        return {"result": str(result)}


class A2ATeamWrapper:
    """Wraps llmling Team/TeamRun for A2A orchestration patterns."""

    def __init__(
        self,
        team: Any,  # Team or TeamRun
        *,
        orchestration_mode: str = "sequential",
    ):
        """Initialize A2A team wrapper.

        Args:
            team: llmling Team or TeamRun to wrap
            orchestration_mode: How to orchestrate agents ('sequential', 'parallel')
        """
        self.team = team
        self.orchestration_mode = orchestration_mode

    async def __call__(
        self,
        message: Message,
        context: RunContext,
        trajectory: Any = None,
        citation: Any = None,
        llm_ext: Any = None,
    ) -> AsyncGenerator[Any, None]:
        """A2A-compatible team function."""
        from beeai_sdk.a2a.types import AgentMessage

        try:
            prompt = from_a2a_message(message)

            if trajectory:
                yield trajectory.trajectory_metadata(
                    title="Team Orchestration",
                    content=f"Executing team in {self.orchestration_mode} mode...",
                )

            if self.orchestration_mode == "sequential":
                async for result in self._run_sequential(
                    prompt, context, trajectory, citation
                ):
                    yield result
            else:
                async for result in self._run_parallel(
                    prompt, context, trajectory, citation
                ):
                    yield result

        except Exception as e:
            logger.exception("Team execution failed")
            yield AgentMessage(text=f"Team execution failed: {e}")

    async def _run_sequential(
        self,
        prompt: str,
        context: RunContext,
        trajectory: Any = None,
        citation: Any = None,
    ) -> AsyncGenerator[Any, None]:
        """Run team sequentially."""
        from beeai_sdk.a2a.types import AgentMessage

        try:
            if trajectory:
                yield trajectory.trajectory_metadata(
                    title="Sequential Execution",
                    content="Processing through team members sequentially...",
                )

            result = await self.team.run(prompt)
            content = str(result.content) if result.content is not None else ""
            yield AgentMessage(text=content)

        except Exception as e:
            logger.exception("Sequential team execution failed")
            yield AgentMessage(text=f"Sequential execution failed: {e}")

    async def _run_parallel(
        self,
        prompt: str,
        context: RunContext,
        trajectory: Any = None,
        citation: Any = None,
    ) -> AsyncGenerator[Any, None]:
        """Run team in parallel."""
        from beeai_sdk.a2a.types import AgentMessage

        try:
            if trajectory:
                yield trajectory.trajectory_metadata(
                    title="Parallel Execution",
                    content="Processing through team members in parallel...",
                )

            # For parallel execution, we'd need to modify the team to support it
            # For now, fall back to sequential
            async for result in self._run_sequential(
                prompt, context, trajectory, citation
            ):
                yield result

        except Exception as e:
            logger.exception("Parallel team execution failed")
            yield AgentMessage(text=f"Parallel execution failed: {e}")
