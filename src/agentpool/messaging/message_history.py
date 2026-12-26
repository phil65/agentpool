"""Conversation management for AgentPool."""

import asyncio
from collections import deque
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, Self

from pydantic_ai import ModelRequest, UserPromptPart
from upathtools import list_files, read_path, to_upath

from agentpool.log import get_logger
from agentpool.messaging.spoken import content_text, spoken
from agentpool.storage import StorageManager
from agentpool_config.session import SessionQuery


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Coroutine, Sequence

    from pydantic_ai import UserContent
    from upathtools import JoinablePathLike, UPath

    from agentpool.common_types import PromptCompatible
    from agentpool.messaging import ChatMessage
    from agentpool.prompts.conversion_manager import ConversionManager
    from agentpool.prompts.prompts import PromptType
    from agentpool_config.knowledge import Knowledge
    from agentpool_config.session import MemoryConfig

logger = get_logger(__name__)


async def _matching_files(path: UPath) -> list[UPath]:
    """The files that match a path with wildcards, sorted."""
    base = path
    while "*" in base.path:
        base = base.parent
    pattern = path.path.removeprefix(base.path).lstrip("/")
    files: list[UPath] = await list_files(base, pattern=pattern)
    if not files:
        raise FileNotFoundError(f"No files match {str(path)!r}")
    return sorted(files, key=str)


class MessageHistory:
    """Manages conversation state and system prompts."""

    def __init__(
        self,
        storage: StorageManager | None = None,
        converter: ConversionManager | None = None,
        *,
        messages: list[ChatMessage[Any]] | None = None,
        session_config: MemoryConfig | None = None,
        resources: Sequence[PromptType | str] = (),
        knowledge: Knowledge | None = None,
    ) -> None:
        """Initialize conversation manager.

        Args:
            storage: Storage manager for persistence
            converter: Content converter for file processing
            messages: Optional list of initial messages
            session_config: Optional MemoryConfig
            resources: Optional paths to load as context
            knowledge: Sources to load once for new sessions of this agent
        """
        from agentpool.messaging import ChatMessageList
        from agentpool.prompts.conversion_manager import ConversionManager
        from agentpool_config.storage import MemoryStorageConfig, StorageConfig

        storage_cfg = StorageConfig(providers=[MemoryStorageConfig()])
        self._storage = storage or StorageManager(config=storage_cfg)
        self._converter = converter or ConversionManager([])
        self.chat_messages = ChatMessageList()
        self.chat_messages.extend(messages or [])
        self._last_messages: list[ChatMessage[Any]] = []
        self._pending_parts: deque[UserContent] = deque()
        self._config = session_config
        self._knowledge = knowledge
        self.knowledge_parts: tuple[UserContent, ...] = ()
        self._resources = list(resources)  # Store for async loading
        self._session_query = session_config.session if session_config else None
        """The stored session to recover (loaded with the initialization tasks)."""

    @property
    def storage(self) -> StorageManager:
        return self._storage

    def get_initialization_tasks(self) -> list[Coroutine[Any, Any, Any]]:
        """Get all initialization coroutines."""
        tasks: list[Coroutine[Any, Any, Any]] = [
            self.load_context_source(source) for source in self._resources
        ]
        self._resources = []  # Clear so we dont load again on async init
        if self._knowledge is not None or self._session_query is not None:
            tasks.append(self._load_initial_context(self._knowledge, self._session_query))
            self._knowledge = None
            self._session_query = None
        return tasks

    async def _load_initial_context(
        self, knowledge: Knowledge | None, query: SessionQuery | None
    ) -> None:
        if query is not None:
            await self._recover_session(query)
        if knowledge is None:
            return
        # Keep per-turn context out of the snapshot shared with other sessions.
        context = MessageHistory(storage=self._storage, converter=self._converter)
        for source in knowledge.get_resources():
            await context.load_context_source(source, convert_to_md=knowledge.convert_to_markdown)
        self.knowledge_parts = tuple(context.get_pending_parts())
        # What the recovered messages have already is not sent again. A limited query may have
        # left it out, and a source may have changed since.
        known = [said.text for said in spoken(self.chat_messages) if said.role == "user"]
        # A prompt with a message of its own has the knowledge only in its request
        known += [
            content_text(part.content)
            for message in self.chat_messages
            for request in message.messages
            if isinstance(request, ModelRequest)
            for part in request.parts
            if isinstance(part, UserPromptPart)
        ]
        self.queue_knowledge([
            part
            for part in self.knowledge_parts
            if not isinstance(part, str) or not any(part in text for text in known)
        ])

    def queue_knowledge(self, parts: Sequence[UserContent]) -> None:
        """Stage the agent's loaded knowledge for this session's first request."""
        self._pending_parts.extend(parts)

    async def _recover_session(self, query: SessionQuery) -> None:
        """Put the stored messages of ``query``'s session before the history's own."""
        recovered = await self.storage.filter_messages(query)
        self.set_history([*recovered, *self.chat_messages])

    async def __aenter__(self) -> Self:
        """Initialize when used standalone."""
        if tasks := self.get_initialization_tasks():
            await asyncio.gather(*tasks)
        return self

    async def __aexit__(self, *args: object) -> None:
        """Clean up any pending parts."""
        self._pending_parts.clear()

    def __contains__(self, item: Any) -> bool:
        """Check if item is in history."""
        return item in self.chat_messages

    def __len__(self) -> int:
        """Get length of history."""
        return len(self.chat_messages)

    async def format_history(
        self,
        *,
        max_tokens: int | None = None,
        format_template: str | None = None,
        num_messages: int | None = None,
    ) -> str:
        """Format conversation history as a single context message.

        Args:
            max_tokens: Optional limit to include only last N tokens
            format_template: Optional custom format (defaults to agent/message pairs)
            num_messages: Optional limit to include only last N messages

        Note:
            System prompts are stored as metadata (ModelRequest.instructions),
            not as separate messages with role="system". ChatMessage.role only
            supports "user" and "assistant".
        """
        template = format_template or "Agent {agent}: {content}\n"
        messages: list[str] = []
        token_count = 0

        # Get messages, optionally limited
        history = spoken(self.chat_messages)
        if num_messages:
            history = history[-num_messages:]

        if max_tokens:
            history = list(reversed(history))  # Start from newest when token limited

        for said in history:
            stored_prompt = said.request is not None
            name = (None if stored_prompt else said.message.name) or said.role.title()
            formatted = template.format(agent=name, content=said.text)

            if max_tokens:
                # Count tokens in this message (an answer's include its prompt)
                msg_tokens = 0 if stored_prompt else said.message.get_token_count()
                if token_count + msg_tokens > max_tokens:
                    break
                token_count += msg_tokens
                # Add to front since we're going backwards
                messages.insert(0, formatted)
            else:
                messages.append(formatted)

        return "\n".join(messages)

    async def load_context_source(
        self, source: PromptType | str, *, convert_to_md: bool = False
    ) -> None:
        """Load context from a single source."""
        from agentpool.prompts.prompts import BasePrompt

        try:
            match source:
                case str():
                    await self.add_context_from_path(source, convert_to_md=convert_to_md)
                case BasePrompt():
                    await self.add_context_from_prompt(source)
        except Exception:
            source = "file" if isinstance(source, str) else source.type
            logger.exception("Failed to load context", source=source)

    def get_history(self) -> list[ChatMessage[Any]]:
        """Get conversation history in chronological order."""
        return list(self.chat_messages)

    def get_pending_parts(self) -> list[UserContent]:
        """Get and clear pending content parts for the next interaction.

        Returns:
            List of pending UserContent parts, clearing the internal queue.
        """
        parts = list(self._pending_parts)
        self._pending_parts.clear()
        return parts

    def set_history(self, history: list[ChatMessage[Any]]) -> None:
        """Update conversation history after run."""
        self.chat_messages.clear()
        self.chat_messages.extend(history)

    async def clear(self) -> None:
        """Clear conversation history and prompts."""
        from agentpool.messaging import ChatMessageList

        self.chat_messages = ChatMessageList()
        self._last_messages = []

    @asynccontextmanager
    async def temporary_state(
        self,
        history: Sequence[PromptCompatible] | SessionQuery | None = None,
        *,
        replace_history: bool = False,
    ) -> AsyncGenerator[Self]:
        """Temporarily set conversation history.

        Args:
            history: Optional sequence of prompts to use as temporary history.
            replace_history: If True, only use provided history. If False, append
                    to existing history.
        """
        from agentpool.messaging import ChatMessage, ChatMessageList
        from agentpool.prompts.convert import convert_prompts

        old_history = ChatMessageList(self.chat_messages)
        messages: Sequence[ChatMessage[Any]] = ChatMessageList()
        try:
            if history is not None:
                if isinstance(history, SessionQuery):
                    messages = await self.storage.filter_messages(history)
                else:
                    messages = [
                        ChatMessage.user_prompt(
                            message=prompt if isinstance(prompt, str) else [prompt]
                        )
                        for prompt in await convert_prompts(history)
                        if prompt
                    ]

            if replace_history:
                self.chat_messages = ChatMessageList(messages)
            else:
                self.chat_messages.extend(messages)

            yield self

        finally:
            self.chat_messages = old_history

    def add_chat_messages(self, messages: Sequence[ChatMessage[Any]]) -> None:
        """Add new messages to history and update last_messages."""
        self._last_messages = list(messages)
        self.chat_messages.extend(messages)

    @property
    def last_run_messages(self) -> list[ChatMessage[Any]]:
        """Get messages from the last run converted to our format."""
        return self._last_messages

    def add_context_message(self, content: str, source: str | None = None, **metadata: Any) -> None:
        """Add a text context message.

        Args:
            content: Text content to add
            source: Description of content source
            **metadata: Additional metadata to include with the message
        """
        meta_str = ""
        if metadata:
            meta_str = "\n".join(f"{k}: {v}" for k, v in metadata.items())
            meta_str = f"\nMetadata:\n{meta_str}\n"

        header = f"Content from {source}:" if source else "Additional context:"
        formatted = f"{header}{meta_str}\n{content}\n"
        self._pending_parts.append(formatted)

    async def add_context_from_path(
        self,
        path: JoinablePathLike,
        *,
        convert_to_md: bool = False,
        **metadata: Any,
    ) -> None:
        """Add file or URL content as context message.

        Args:
            path: Any UPath-supported path. With wildcards (``docs/**/*.md``): each file
                that matches, in the order of their names
            convert_to_md: Whether to convert content to markdown, if a converter supports it
            **metadata: Additional metadata to include with the message

        Raises:
            ValueError: If content cannot be loaded or converted
            FileNotFoundError: If the file doesn't exist, or no file matches
        """
        path_obj = to_upath(path)
        if "*" in path_obj.path and path_obj.protocol not in ("http", "https"):
            for file in await _matching_files(path_obj):
                await self.add_context_from_path(file, convert_to_md=convert_to_md, **metadata)
            return
        if convert_to_md and self._converter.supports_file(path):
            content = await self._converter.convert_file(path)
            source = f"markdown:{path_obj.name}"
        else:
            content = await read_path(path)
            source = f"{path_obj.protocol}:{path_obj.name}"
        self.add_context_message(content, source=source, **metadata)

    async def add_context_from_prompt(
        self,
        prompt: PromptType,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Add rendered prompt content as context message.

        Args:
            prompt: AgentPool prompt (static, dynamic, or file-based)
            metadata: Additional metadata to include with the message
            kwargs: Optional kwargs for prompt formatting
        """
        try:
            messages = await prompt.format(kwargs)
            # Extract text content from all messages
            content = "\n\n".join(msg.get_text_content() for msg in messages)
            self.add_context_message(
                content,
                source=f"prompt:{prompt.name or prompt.type}",
                prompt_args=kwargs,
                **(metadata or {}),
            )
        except Exception as e:
            raise ValueError(f"Failed to format prompt: {e}") from e

    def get_last_message_id(self) -> str | None:
        """Get the message_id of the last message in history."""
        return msgs[-1].message_id if (msgs := self.chat_messages) else None


if __name__ == "__main__":
    import anyio

    from agentpool import Agent

    async def main() -> None:
        async with Agent(model="openai:gpt-6-luna") as agent:
            print(agent.conversation.get_history())

    anyio.run(main)
