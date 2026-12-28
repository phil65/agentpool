"""Turns an agent's backend starts itself, run as turns of the session they belong to.

Codex goes on by itself with a thread's goal and answers what the user says in a voice call,
Claude Code reacts to the end of a background task. Such a turn runs through
``SessionRuntime.run_stream(backend_turn=...)`` like one of ours, so approvals, interrupts,
steering and the history work as for any other. Nobody iterates that run: its events go out as
``BaseAgent.background_event``, marked as ``own_turn``.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from agentpool.agents.events import RunStartedEvent, StreamCompleteEvent
from agentpool.agents.runtime import RunRecord
from agentpool.messaging import ChatMessage
from agentpool.sessions.environment import use_session_environment
from agentpool.utils.streams.helpers import closing


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from agentpool.agents.base_agent import BaseAgent
    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.sessions import Session
    from agentpool.sessions.environment import SessionEnvironment
    from agentpool.ui.base import InputProvider


@dataclass
class TurnOwner:
    """Whose turns run on a backend conversation, for those the backend starts there itself."""

    session: Session | None
    """None: the agent's default session."""
    environment: SessionEnvironment | None
    input_provider: InputProvider | None = None
    deps: Any = None


async def run_backend_turn(
    agent: BaseAgent[Any, Any],
    owner: TurnOwner,
    turn: Any,
    *prompts: str,
    user_message_id: str | None = None,
    cleanup: Callable[[], Awaitable[None]],
) -> None:
    """Run ``turn``, which the agent's backend started for ``prompts`` (none: by itself).

    The agent gets it from ``SessionRuntime.take_backend_turn``, once it is its turn.
    ``cleanup`` runs before the turn is reported as over, however it ended: it stops what the
    agent didn't follow to the end.
    """
    runtime = agent.runtime(owner.session)
    record: RunRecord[Any] = RunRecord()
    started = completed = False

    async def emit(event: RichAgentStreamEvent[Any]) -> None:
        session_id = agent.session_id if owner.session is None else owner.session.session_id
        await agent.background_event.emit(
            agent.BackgroundEvent(
                agent_name=agent.name, session_id=session_id, event=event, own_turn=True
            )
        )

    try:
        with use_session_environment(owner.environment):
            stream = runtime.run_stream(
                *prompts,
                backend_turn=turn,
                record=record,
                user_message_id=user_message_id,
                input_provider=owner.input_provider,
                deps=owner.deps,
            )
            async with closing(stream) as events:
                async for event in events:
                    if isinstance(event, RunStartedEvent):
                        started, completed = True, False
                    await emit(event)
                    completed = completed or isinstance(event, StreamCompleteEvent)
    finally:
        try:
            await cleanup()
        finally:
            if started and not completed:  # Every start gets its end, also if the turn failed
                message = ChatMessage[Any](content="", role="assistant", name=agent.name)
                await emit(StreamCompleteEvent(message=message, turn=record.turn))
