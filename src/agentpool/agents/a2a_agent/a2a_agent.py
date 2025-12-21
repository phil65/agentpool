"""A2A (Agent-to-Agent) protocol agent implementation.

This module provides a BaseAgent adapter that connects to remote A2A protocol agents,
enabling integration of any A2A compatible agent into the agentpool.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self
from uuid import uuid4

import httpx

from agentpool.agents.a2a_agent.a2a_converters import (
    convert_a2a_event,
    convert_a2a_message,
    extract_text_content,
)
from agentpool.agents.base_agent import BaseAgent
from agentpool.agents.events import RunErrorEvent, RunStartedEvent, StreamCompleteEvent
from agentpool.log import get_logger
from agentpool.messaging import ChatMessage
from agentpool.talk.stats import MessageStats


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from types import TracebackType

    from a2a.client import Client
    from a2a.types import AgentCard
    from evented.configs import EventConfig

    from agentpool.agents.base_agent import ToolConfirmationMode
    from agentpool.agents.context import AgentContext
    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.common_types import BuiltinEventHandlerType, IndividualEventHandler
    from agentpool.delegation import AgentPool
    from agentpool.models.a2a_agents import A2AAgentConfig
    from agentpool.ui.base import InputProvider
    from agentpool_config.mcp_server import MCPServerConfig


logger = get_logger(__name__)


class A2AInputRequiredError(Exception):
    """Raised when A2A agent requires input but no InputProvider is configured."""

    def __init__(self, message: str, task_id: str, context_id: str):
        super().__init__(message)
        self.task_id = task_id
        self.context_id = context_id


class A2AAgent[TDeps = None, TResult = str](BaseAgent[TDeps, TResult]):
    """Agent that wraps a remote A2A (Agent-to-Agent) protocol server.

    Connects to A2A compatible endpoints and provides the same interface as native
    agents, enabling composition with other nodes via connections, teams, etc.

    The agent manages:
    - HTTP client lifecycle
    - A2A protocol communication via JSON-RPC/SSE
    - Event conversion to native agentpool events
    - Conversation continuity via shared context_id
    - Transparent input_required handling via InputProvider

    Example:
        ```python
        # Basic usage
        async with A2AAgent(url="https://example.com/agent") as agent:
            result = await agent.run("Hello, what can you do?")
            print(result.content)

        # Streaming
        async with A2AAgent(url="https://example.com/agent") as agent:
            async for event in agent.run_stream("Analyze this"):
                print(event)

        # Structured output
        async with A2AAgent[None, MyModel](
            url="https://example.com/agent",
            output_type=MyModel,
        ) as agent:
            result = await agent.run("Get structured data")
            print(result.content.field)  # Typed as MyModel

        # With input provider for interactive agents
        async with A2AAgent(
            url="https://example.com/agent",
            input_provider=my_input_provider,
        ) as agent:
            result = await agent.run("Start interactive session")
        ```
    """

    def __init__(
        self,
        url: str | None = None,
        *,
        config: A2AAgentConfig | None = None,
        agent_card: AgentCard | None = None,
        agent_card_path: str | None = None,
        name: str | None = None,
        description: str | None = None,
        display_name: str | None = None,
        output_type: type[TResult] = str,  # type: ignore[assignment]
        deps_type: type[TDeps] | None = None,
        input_provider: InputProvider | None = None,
        tool_confirmation_mode: ToolConfirmationMode = "never",
        event_handlers: Sequence[IndividualEventHandler | BuiltinEventHandlerType] | None = None,
        event_configs: Sequence[EventConfig] | None = None,
        mcp_servers: Sequence[str | MCPServerConfig] | None = None,
        agent_pool: AgentPool[Any] | None = None,
        enable_logging: bool = True,
        httpx_client: httpx.AsyncClient | None = None,
        timeout: float = 300.0,
    ) -> None:
        """Initialize A2A agent client.

        Args:
            url: URL of the A2A agent (fetches AgentCard from .well-known/)
            config: Configuration object (alternative to url)
            agent_card: Pre-fetched AgentCard (skips discovery)
            agent_card_path: Custom path for agent card discovery
            name: Agent name (defaults to AgentCard.name)
            description: Agent description (defaults to AgentCard.description)
            display_name: Human-readable display name
            output_type: Expected output type (str or BaseModel subclass)
            deps_type: Dependency type (for type checking)
            input_provider: Provider for handling input_required state
            tool_confirmation_mode: Tool confirmation mode
            event_handlers: Event handlers for this agent
            event_configs: Event trigger configurations
            mcp_servers: MCP server configurations
            agent_pool: Agent pool for coordination
            enable_logging: Whether to enable database logging
            httpx_client: Custom HTTP client (optional)
            timeout: Request timeout in seconds
        """
        # Resolve URL from config or direct parameter
        if config is not None:
            resolved_url = config.url
            resolved_timeout = config.timeout
            resolved_name = config.name
            resolved_description = config.description
            resolved_card_path = config.agent_card_path
        elif url is not None:
            resolved_url = url
            resolved_timeout = timeout
            resolved_name = name
            resolved_description = description
            resolved_card_path = agent_card_path
        else:
            msg = "Either 'url' or 'config' must be provided"
            raise ValueError(msg)

        # A2A specific configuration - must be set BEFORE super().__init__()
        # because the name property getter is called during parent init
        self._url = resolved_url
        self._timeout = resolved_timeout
        self._agent_card = agent_card
        self._agent_card_path = resolved_card_path
        self._name_override = resolved_name
        self._description_override = resolved_description

        # Use provided name/description or defer to AgentCard
        super().__init__(
            name=resolved_name or "a2a-agent",
            description=resolved_description,
            display_name=display_name,
            mcp_servers=mcp_servers,
            agent_pool=agent_pool,
            enable_logging=enable_logging,
            event_configs=event_configs,
            input_provider=input_provider,
            output_type=output_type,
            tool_confirmation_mode=tool_confirmation_mode,
            event_handlers=event_handlers,
        )

        # Client state
        self._client: Client | None = None
        self._httpx_client = httpx_client
        self._owns_httpx_client = httpx_client is None

        # Conversation state
        self._context_id: str = str(uuid4())

    @property
    def name(self) -> str:
        """Get agent name from override or AgentCard."""
        if self._name_override:
            return self._name_override
        if self._agent_card:
            return self._agent_card.name
        return self._name

    @name.setter
    def name(self, value: str) -> None:
        """Set agent name."""
        self._name = value

    @property
    def description(self) -> str | None:
        """Get agent description.

        Returns the configured description (from YAML or constructor).
        For the description from the AgentCard, use `agent_card_description`.
        """
        return self._description

    @description.setter
    def description(self, value: str | None) -> None:
        """Set agent description."""
        self._description = value

    @property
    def agent_card_description(self) -> str | None:
        """Get description from the fetched AgentCard.

        This is the description advertised by the remote A2A agent.
        Returns None if AgentCard hasn't been fetched yet.
        """
        if self._agent_card:
            return self._agent_card.description
        return None

    @property
    def context_id(self) -> str:
        """Get the conversation context ID shared across runs."""
        return self._context_id

    @property
    def model_name(self) -> str | None:
        """Get model name (returns AgentCard info or 'a2a')."""
        if self._agent_card:
            return f"a2a:{self._agent_card.name}"
        return "a2a"

    @property
    def context(self) -> AgentContext[Any]:
        """Get agent context."""
        from agentpool.agents.context import AgentContext
        from agentpool.models.a2a_agents import A2AAgentConfig
        from agentpool.models.manifest import AgentsManifest

        cfg = A2AAgentConfig(
            name=self.name,
            description=self.description,
            display_name=self.display_name,
            url=self._url,
            timeout=self._timeout,
        )
        defn = self.agent_pool.manifest if self.agent_pool else AgentsManifest()
        return AgentContext(node=self, pool=self.agent_pool, config=cfg, definition=defn)

    def reset_context(self) -> None:
        """Start a new conversation context.

        Call this to begin a fresh conversation without shared history.
        """
        self._context_id = str(uuid4())
        self.log.debug("Context reset", new_context_id=self._context_id)

    async def _fetch_agent_card(self) -> AgentCard:
        """Fetch AgentCard from the A2A agent.

        Tries multiple common paths for agent card discovery:
        1. Custom path if specified via agent_card_path
        2. /.well-known/agent-card.json (A2A spec standard)
        3. /agent-card.json (common alternative)
        4. /.well-known/agent.json (older convention)
        """
        from a2a.client.card_resolver import A2ACardResolver

        assert self._httpx_client is not None  # Set in __aenter__ before this is called

        # Build list of paths to try
        paths_to_try: list[str] = []
        if self._agent_card_path:
            paths_to_try.append(self._agent_card_path)
        paths_to_try.extend([
            "/.well-known/agent-card.json",  # A2A spec standard
            "/agent-card.json",  # Common alternative
            "/.well-known/agent.json",  # Older convention
        ])

        last_error: Exception | None = None
        for path in paths_to_try:
            try:
                resolver = A2ACardResolver(
                    httpx_client=self._httpx_client,
                    base_url=self._url,
                    agent_card_path=path,
                )
                card = await resolver.get_agent_card()
                self.log.debug("Fetched AgentCard", name=card.name, url=self._url, path=path)
                return card
            except Exception as e:
                last_error = e
                self.log.debug("Agent card not found at path", path=path, error=str(e))
                continue

        # All paths failed
        msg = f"Failed to fetch agent card from {self._url}. Tried paths: {paths_to_try}"
        raise RuntimeError(msg) from last_error

    def _normalize_agent_card(self, card: AgentCard) -> AgentCard:
        """Normalize agent card for SDK compatibility.

        Handles common mismatches between real-world agent cards and the SDK:
        - Transport names: "REST" -> "HTTP+JSON", "JSONRPC" normalization
        - Missing transport defaults to JSONRPC
        """
        from a2a.types import TransportProtocol

        # Map common transport aliases to SDK TransportProtocol enum values
        transport_aliases: dict[str, TransportProtocol] = {
            "REST": TransportProtocol.http_json,
            "rest": TransportProtocol.http_json,
            "HTTP": TransportProtocol.http_json,
            "http": TransportProtocol.http_json,
            "http+json": TransportProtocol.http_json,
            "JSON-RPC": TransportProtocol.jsonrpc,
            "json-rpc": TransportProtocol.jsonrpc,
            "jsonrpc": TransportProtocol.jsonrpc,
            "JSONRPC": TransportProtocol.jsonrpc,
        }

        # Normalize preferred_transport if it's a non-standard value
        transport_str = str(card.preferred_transport) if card.preferred_transport else None

        if transport_str and transport_str in transport_aliases:
            normalized = transport_aliases[transport_str]
            self.log.debug(
                "Normalized transport",
                original=transport_str,
                normalized=normalized.value,
            )
            # Create a new card with normalized transport
            return card.model_copy(update={"preferred_transport": normalized})

        return card

    async def __aenter__(self) -> Self:
        """Enter async context - initialize client."""
        await super().__aenter__()

        # Create httpx client if not provided
        if self._httpx_client is None:
            self._httpx_client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout),
            )
            self._owns_httpx_client = True

        # Fetch AgentCard if not provided
        if self._agent_card is None:
            self._agent_card = await self._fetch_agent_card()

        # Normalize agent card for SDK compatibility
        self._agent_card = self._normalize_agent_card(self._agent_card)

        # Update name from card if not overridden
        if not self._name_override:
            self._name = self._agent_card.name

        # Create A2A client using the normalized card directly
        from a2a.client import ClientConfig, ClientFactory
        from a2a.types import TransportProtocol

        # Support all common transports
        supported_transports = [
            TransportProtocol.jsonrpc,
            TransportProtocol.http_json,
        ]

        self._client = await ClientFactory.connect(
            self._agent_card,  # Pass card directly to skip re-fetching
            client_config=ClientConfig(
                streaming=True,
                supported_transports=supported_transports,
            ),
        )

        self.log.debug(
            "A2A client initialized",
            url=self._url,
            agent_name=self.name,
            context_id=self._context_id,
        )
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit async context - cleanup resources."""
        self._client = None

        if self._owns_httpx_client and self._httpx_client:
            await self._httpx_client.aclose()
            self._httpx_client = None

        self.log.debug("A2A client closed")
        await super().__aexit__(exc_type, exc_val, exc_tb)

    def _build_a2a_message(
        self,
        prompts: tuple[str | ChatMessage[Any], ...],
    ) -> Any:  # Returns a2a.Message
        """Convert prompts to A2A Message format.

        Args:
            prompts: Input prompts (strings or ChatMessages)

        Returns:
            A2A Message object
        """
        from a2a.types import Message, Part, Role, TextPart

        parts: list[Part] = []
        for prompt in prompts:
            if isinstance(prompt, str):
                parts.append(Part(TextPart(text=prompt)))
            elif isinstance(prompt, ChatMessage):
                # Extract text content from ChatMessage
                if isinstance(prompt.content, str):
                    parts.append(Part(TextPart(text=prompt.content)))
                else:
                    # For structured content, serialize to JSON
                    from a2a.types import DataPart

                    if hasattr(prompt.content, "model_dump"):
                        data = prompt.content.model_dump()
                        parts.append(Part(DataPart(data=data)))
                    else:
                        parts.append(Part(TextPart(text=str(prompt.content))))

        return Message(
            role=Role.user,
            parts=parts,
            message_id=str(uuid4()),
            context_id=self._context_id,
        )

    async def _handle_input_required(self, task: Any) -> str:
        """Handle A2A input_required state via InputProvider.

        Args:
            task: A2A Task object with input_required status

        Returns:
            User input string

        Raises:
            A2AInputRequiredError: If no InputProvider is configured
        """
        # Extract text from status.message (which is a Message object, not a string)
        status_message_text: str | None = None
        if task.status.message is not None:
            status_message_text = extract_text_content(task.status.message.parts)

        if not self._input_provider:
            raise A2AInputRequiredError(
                f"Agent requires input but no InputProvider configured. "
                f"Task: {task.id}, Message: {status_message_text}",
                task_id=task.id,
                context_id=task.context_id,
            )

        prompt = status_message_text or "Agent requires additional input"

        response = await self._input_provider.get_input(
            prompt=prompt,
            context={"task_id": task.id, "context_id": task.context_id},
        )

        return response

    async def run(
        self,
        *prompts: str | ChatMessage[Any],
        message_id: str | None = None,
        **kwargs: Any,
    ) -> ChatMessage[TResult]:
        """Execute prompt against A2A agent.

        Sends the prompt and accumulates all streaming events, returning
        the final ChatMessage when complete.

        Args:
            prompts: Input prompts
            message_id: Optional message ID for the response
            **kwargs: Additional arguments (for compatibility)

        Returns:
            ChatMessage containing the agent's response
        """
        final_message: ChatMessage[TResult] | None = None

        async for event in self.run_stream(*prompts, message_id=message_id, **kwargs):
            if isinstance(event, StreamCompleteEvent):
                final_message = event.message

        if final_message is None:
            msg = "No final message received from A2A agent"
            raise RuntimeError(msg)

        return final_message

    async def run_stream(
        self,
        *prompts: str | ChatMessage[Any],
        message_id: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[RichAgentStreamEvent[TResult]]:
        """Execute prompt with streaming events.

        Sends prompts to the A2A agent and streams events as they arrive.
        Handles input_required state transparently via InputProvider.

        Args:
            prompts: Input prompts
            message_id: Optional message ID
            **kwargs: Additional arguments (for compatibility)

        Yields:
            AgentPool streaming events
        """
        from a2a.types import (
            Message,
            MessageSendConfiguration,
            Role,
            Task,
            TaskState,
        )

        if not self._client:
            msg = "Agent not initialized - use async context manager"
            raise RuntimeError(msg)

        # Build initial A2A message
        message = self._build_a2a_message(prompts)
        task_id: str | None = None
        task: Task | None = None
        run_id = str(uuid4())

        # Emit RunStartedEvent
        run_started = RunStartedEvent(
            thread_id=self._context_id,
            run_id=run_id,
            agent_name=self.name,
        )
        for handler in self.event_handler._wrapped_handlers:
            await handler(None, run_started)
        yield run_started

        # Main loop - handles input_required by continuing with user input
        while True:
            # Build configuration (include task_id if continuing)
            config = MessageSendConfiguration(task_id=task_id) if task_id else None

            try:
                async for event in self._client.send_message(message, configuration=config):
                    # Event is (Task, UpdateEvent | None) tuple
                    task, update = event
                    task_id = task.id

                    # Convert update event if present
                    if update is not None:
                        converted = convert_a2a_event(
                            update,
                            agent_name=self.name,
                            run_id=run_id,
                            context_id=self._context_id,
                            output_type=self._output_type,
                        )
                        if converted is not None:
                            for handler in self.event_handler._wrapped_handlers:
                                await handler(None, converted)
                            yield converted

            except Exception as e:
                error_event = RunErrorEvent(
                    message=str(e),
                    run_id=run_id,
                    agent_name=self.name,
                )
                for handler in self.event_handler._wrapped_handlers:
                    await handler(None, error_event)
                yield error_event
                raise

            # Check final task state
            if task is None:
                msg = "No task received from A2A agent"
                raise RuntimeError(msg)

            state = task.status.state

            if state == TaskState.input_required:
                # Get input and continue the loop
                user_input = await self._handle_input_required(task)
                from a2a.types import Part, TextPart

                message = Message(
                    role=Role.user,
                    parts=[Part(TextPart(text=user_input))],
                    message_id=str(uuid4()),
                    context_id=self._context_id,
                )
                self.log.debug("Continuing with user input", task_id=task_id)
                continue

            if state == TaskState.auth_required:
                # For now, treat auth_required same as input_required
                # A more sophisticated implementation could handle OAuth flows
                user_input = await self._handle_input_required(task)
                from a2a.types import Part, TextPart

                message = Message(
                    role=Role.user,
                    parts=[Part(TextPart(text=user_input))],
                    message_id=str(uuid4()),
                    context_id=self._context_id,
                )
                continue

            # Terminal state - exit loop
            break

        # Build final ChatMessage from task
        final_message = self._build_final_message(task, message_id)

        # Emit StreamCompleteEvent
        complete_event: StreamCompleteEvent[TResult] = StreamCompleteEvent(message=final_message)
        for handler in self.event_handler._wrapped_handlers:
            await handler(None, complete_event)
        yield complete_event

        # Record to conversation history
        user_msg = ChatMessage[str](
            content=" ".join(str(p) if isinstance(p, str) else str(p.content) for p in prompts),
            role="user",
            conversation_id=self._context_id,
        )
        self.conversation.add_chat_messages([user_msg, final_message])

    def _build_final_message(
        self,
        task: Any,  # a2a.Task
        message_id: str | None = None,
    ) -> ChatMessage[TResult]:
        """Build final ChatMessage from completed A2A task.

        Args:
            task: Completed A2A Task
            message_id: Optional message ID

        Returns:
            ChatMessage with final content
        """
        # Get the last agent message from task history
        if task.history:
            from a2a.types import Role

            for msg in reversed(task.history):
                if msg.role == Role.agent:
                    return convert_a2a_message(
                        msg,
                        output_type=self._output_type,
                        context_id=self._context_id,
                    )

        # Fallback: extract from artifacts or status
        content: Any
        if self._output_type is str:
            # Try to get text from artifacts
            if task.artifacts:
                texts = []
                for artifact in task.artifacts:
                    texts.append(extract_text_content(artifact.parts))
                content = "\n".join(texts)
            elif task.status.message is not None:
                # status.message is a Message object, extract text from it
                content = extract_text_content(task.status.message.parts)
            else:
                content = ""
        # For structured output, try artifacts first
        elif task.artifacts:
            from a2a.types import DataPart

            for artifact in task.artifacts:
                for part in artifact.parts:
                    if isinstance(part.root, DataPart):
                        content = self._output_type.model_validate(part.root.data)
                        break
                else:
                    continue
                break
            else:
                # No DataPart found, try parsing text
                text = extract_text_content(task.artifacts[0].parts) if task.artifacts else ""
                content = self._output_type.model_validate_json(text)
        else:
            msg = f"No artifacts found for structured output type {self._output_type}"
            raise ValueError(msg)

        return ChatMessage(
            content=content,
            role="assistant",
            name=self.name,
            message_id=message_id or str(uuid4()),
            conversation_id=self._context_id,
        )

    async def run_iter(
        self,
        *prompt_groups: Sequence[str | ChatMessage[Any]],
        message_id: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatMessage[TResult]]:
        """Execute multiple prompt groups sequentially.

        Args:
            prompt_groups: Groups of prompts to execute
            message_id: Optional message ID base
            **kwargs: Additional arguments (for compatibility)

        Yields:
            ChatMessage for each completed prompt group
        """
        for i, prompts in enumerate(prompt_groups):
            mid = f"{message_id or 'msg'}_{i}" if message_id else None
            yield await self.run(*prompts, message_id=mid)

    async def get_stats(self) -> MessageStats:
        """Get message statistics for this agent.

        Returns:
            MessageStats with current conversation stats
        """
        return MessageStats()


if __name__ == "__main__":
    import asyncio

    async def main() -> None:
        """Example usage."""
        url = "http://localhost:8000"

        async with A2AAgent(url=url) as agent:
            print(f"Connected to: {agent.name}")

            # Simple run
            result = await agent.run("Hello, what can you do?")
            print(f"Result: {result.content}")

            # Streaming
            print("\nStreaming:")
            async for event in agent.run_stream("Tell me a joke"):
                print(f"Event: {event}")

    asyncio.run(main())
