"""System prompt management."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

from llmling_agent_config.storage import SQLStorageConfig
from llmling_agent_storage.sql_provider import SQLModelProvider


if TYPE_CHECKING:
    from llmling_agent import ChatMessage


class Thread:
    """Message Thread."""

    @abstractmethod
    async def list_messages(self) -> list[ChatMessage]:
        """List messages in the thread."""
        raise NotImplementedError

    @abstractmethod
    async def add_message(self, message: ChatMessage) -> None:
        """Add a message to the thread."""
        raise NotImplementedError


@dataclass
class InMemoryThread(Thread):
    """In-memory message thread."""

    messages: list[ChatMessage]

    async def list_messages(self) -> list[ChatMessage]:
        """List messages in the thread."""
        return self.messages

    async def add_message(self, message: ChatMessage) -> None:
        """Add a message to the thread."""
        self.messages.append(message)


class SqlBackend(Thread):
    """In-memory message thread."""

    def __init__(self, config=SQLStorageConfig):
        provider = SQLModelProvider(config)

    async def list_messages(self) -> list[ChatMessage]:
        """List messages in the thread."""
        return self.messages

    async def add_message(self, message: ChatMessage) -> None:
        """Add a message to the thread."""
        self.messages.append(message)
