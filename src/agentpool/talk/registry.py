"""Manages message flow between agents/groups."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from anyenv.signals import Signal

from agentpool.log import get_logger
from agentpool.talk.talk import Talk
from agentpool.utils.baseregistry import AgentPoolError, BaseRegistry


if TYPE_CHECKING:
    from agentpool import MessageNode
    from agentpool.messaging import ChatMessage
    from agentpool.talk.stats import TalkStats
    from agentpool_config.conditions import ConnectionCondition


logger = get_logger(__name__)


class ConnectionRegistryError(AgentPoolError):
    """Errors related to connection registration."""


@dataclass(frozen=True)
class EventContext[TMessageContent]:
    """Base context for all condition/event operations."""

    message: ChatMessage[TMessageContent]
    """The message being processed."""

    target: MessageNode[Any, Any]
    """The target node this message is being sent to."""

    stats: TalkStats
    """Statistics for the current connection."""

    registry: ConnectionRegistry | None
    """Registry of all named connections."""

    talk: Talk
    """The Talk instance handling this message flow."""


@dataclass(frozen=True)
class TriggerContext[TMessageContent](EventContext[TMessageContent]):
    """Context for trigger events, extending base context with event information."""

    event_type: Literal["condition_met", "message_processed", "disconnected"]
    """Type of event that triggered this call."""

    condition: ConnectionCondition
    """The condition that was triggered (if event_type is condition_met)."""


class ConnectionRegistry(BaseRegistry[str, Talk]):
    """Registry for managing named connections.

    Allows looking up Talk instances by their name. Only named
    connections get registered.
    """

    message_flow = Signal[Talk.ConnectionProcessed]()

    def register(self, key: str, item: Talk | Any, replace: bool = False) -> None:
        """Register a talk and forward its message flow."""
        old = self._items.get(key)
        super().register(key, item, replace=replace)
        if old is not None:
            old.connection_processed.disconnect(self._handle_message_flow)
        self._items[key].connection_processed.connect(self._handle_message_flow)

    def __delitem__(self, key: str) -> None:
        talk = self._items.get(key)
        super().__delitem__(key)
        if talk is not None:
            talk.connection_processed.disconnect(self._handle_message_flow)

    def reset(self) -> None:
        """Remove all talks and stop forwarding their message flow."""
        for name in list(self._items):
            del self[name]
        super().reset()

    async def _handle_message_flow(self, event: Talk.ConnectionProcessed) -> None:
        """Forward message flow to global stream."""
        await self.message_flow.emit(event)

    @property
    def _error_class(self) -> type[ConnectionRegistryError]:
        return ConnectionRegistryError

    def _validate_item(self, item: Any) -> Talk:
        """Ensure only Talk instances can be registered."""
        if not isinstance(item, Talk):
            msg = f"Expected Talk instance, got {type(item)}"
            raise self._error_class(msg)

        return item

    def register_auto(self, talk: Talk[Any], base_name: str | None = None) -> str:
        """Register talk with auto-generated unique name.

        Args:
            talk: Talk instance to register
            base_name: Optional base name to use (defaults to talk.name)

        Returns:
            The actual name used for registration
        """
        base = base_name or talk.name
        counter = 1
        name = base

        while name in self:
            name = f"{base}_{counter}"
            counter += 1
        talk.name = name
        self.register(name, talk)
        return name
