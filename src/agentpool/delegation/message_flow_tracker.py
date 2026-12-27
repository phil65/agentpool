"""Agent pool management for collaboration."""

from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from agentpool.messaging import ChatMessage, MessageNode
    from agentpool.talk import Talk


class MessageFlowTracker:
    """Class for tracking message flow in conversations.

    Every node runs in its own session, so a chain is followed over ``parent_id``: an answer
    points to its node's prompt, and that prompt to the message forwarded to the node. The
    connections only report answers; the prompts come from the targets' ``message_received``.
    """

    def __init__(self) -> None:
        self.events: list[Talk.ConnectionProcessed] = []
        self._forwarded: dict[str, ChatMessage[Any]] = {}
        self._prompts: dict[str, ChatMessage[Any]] = {}
        self._receivers: set[MessageNode[Any, Any]] = set()

    def track(self, event: Talk.ConnectionProcessed) -> None:
        """Record a connection's event (emitted before its targets run)."""
        from agentpool.delegation.base_team import BaseTeam

        self.events.append(event)
        self._forwarded[event.message.message_id] = event.message
        for target in event.targets:
            # A team hands the parent_id on to its members
            nodes = target.iter_agents() if isinstance(target, BaseTeam) else [target]
            for node in nodes:
                if node not in self._receivers:
                    self._receivers.add(node)
                    node.message_received.connect(self._track_prompt)

    def close(self) -> None:
        """Stop listening to the nodes that received messages."""
        for node in self._receivers:
            node.message_received.disconnect(self._track_prompt)
        self._receivers.clear()

    def _track_prompt(self, prompt: ChatMessage[Any]) -> None:
        self._prompts[prompt.message_id] = prompt

    def _origin_session(self, message: ChatMessage[Any]) -> str | None:
        """The session in which the chain leading to ``message`` started."""
        while (
            (prompt := self._prompts.get(message.parent_id or "")) is not None
            and (source := self._forwarded.get(prompt.parent_id or "")) is not None
            # Same session: not forwarded, the prompt just follows the node's last answer
            and source.session_id != prompt.session_id
        ):
            message = source
        return message.session_id

    def _conversation_events(self, message: ChatMessage[Any]) -> list[Talk.ConnectionProcessed]:
        origin = self._origin_session(message)
        return [e for e in self.events if self._origin_session(e.message) == origin]

    def filter(self, message: ChatMessage[Any]) -> list[ChatMessage[Any]]:
        """Filter events for specific conversation."""
        return [e.message for e in self._conversation_events(message)]

    def visualize(self, message: ChatMessage[Any]) -> str:
        """Get flow visualization for specific conversation."""
        lines = ["flowchart LR"]
        for event in self._conversation_events(message):
            source = event.message.name
            for target in event.targets:
                lines.append(f"    {source}-->{target.name}")  # noqa: PERF401
        return "\n".join(lines)
