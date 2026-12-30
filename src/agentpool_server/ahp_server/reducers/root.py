"""Reducer of the root channel (``ahp-root://``)."""

from typing import TYPE_CHECKING

from agentpool_server.ahp_server.models import (
    RootActiveSessionsChangedAction,
    RootAgentsChangedAction,
    RootConfigChangedAction,
    RootTerminalsChangedAction,
)


if TYPE_CHECKING:
    from pydantic import BaseModel

    from agentpool_server.ahp_server.models import RootState


def reduce_root(state: RootState, action: BaseModel) -> RootState:
    """The root state after ``action``."""
    match action:
        case RootAgentsChangedAction(agents=agents):
            return state.model_copy(update={"agents": agents})
        case RootActiveSessionsChangedAction(active_sessions=count):
            return state.model_copy(update={"active_sessions": count})
        case RootTerminalsChangedAction(terminals=terminals):
            return state.model_copy(update={"terminals": terminals})
        case RootConfigChangedAction(config=config, replace=replace):
            if state.config is None:
                return state
            values = config if replace else {**state.config.values, **config}
            changed = state.config.model_copy(update={"values": values})
            return state.model_copy(update={"config": changed})
        case _:
            return state
