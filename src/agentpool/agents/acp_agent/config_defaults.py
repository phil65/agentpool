"""Config option values an ACP node sets on its sessions: node defaults and session picks.

A node configures values two ways (``BaseACPAgentConfig``): ``defaults`` by ACP v2
category (``model``, ``thought_level``, ...) and ``config_options`` by the agent's own
option ID. A session's picker changes (``SessionOverrides.modes``, by option ID) win over
both. Values are validated against the options the agent advertises for the session:
one it doesn't offer is skipped with a warning naming the ones it does.

Why a warning and not an error: the options are the agent's (its model list changes with
its version or account), so a stale default would otherwise make the whole node fail to
start. The warning names the valid values, and the session keeps the agent's own default.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from aclientp.schema.v2 import (
    BooleanSessionConfigOption,
    InitialConfigOptionBoolean,
    InitialConfigOptionId,
    SelectSessionConfigOption,
    SessionConfigSelectOption,
    is_set,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from aclientp.schema.v2 import InitialSessionConfigOption, SessionConfigOption


type ValueOption = SelectSessionConfigOption | BooleanSessionConfigOption
"""A config option with a value to set (select or boolean)."""


def option_values(option: ValueOption) -> list[str]:
    """The values ``option`` accepts (booleans as ``"true"`` / ``"false"``)."""
    match option:
        case BooleanSessionConfigOption():
            return ["true", "false"]
        case SelectSessionConfigOption():
            return [
                choice.value
                for item in option.options
                for choice in (
                    [item] if isinstance(item, SessionConfigSelectOption) else item.options
                )
            ]


def current_value(option: ValueOption) -> str:
    """The value ``option`` has (booleans as ``"true"`` / ``"false"``)."""
    match option:
        case BooleanSessionConfigOption(current_value=flag):
            return "true" if flag else "false"
        case SelectSessionConfigOption(current_value=value):
            return value


def with_value(option: ValueOption, value: str) -> ValueOption:
    """A copy of ``option`` with ``value`` as its current value."""
    match option:
        case BooleanSessionConfigOption():
            return option.model_copy(update={"current_value": value == "true"})
        case SelectSessionConfigOption():
            return option.model_copy(update={"current_value": value})


def value_options(options: Sequence[SessionConfigOption]) -> dict[str, ValueOption]:
    """The options of ``options`` that take a value, by ID."""
    return {
        option.config_id: option
        for option in options
        if isinstance(option, SelectSessionConfigOption | BooleanSessionConfigOption)
    }


def _as_value(value: str | bool) -> str:
    return ("true" if value else "false") if isinstance(value, bool) else value


@dataclass
class ConfigDefaults:
    """The config option values a node sets on each session of its agent."""

    by_category: Mapping[str, str] = field(default_factory=dict)
    """Values by ACP v2 category (the node's ``defaults``)."""

    by_id: Mapping[str, str | bool] = field(default_factory=dict)
    """Values by the agent's option ID (the node's ``config_options``)."""

    def __bool__(self) -> bool:
        return bool(self.by_category or self.by_id)

    def resolve(
        self, options: Sequence[SessionConfigOption], warn: Callable[[str], None]
    ) -> dict[str, str]:
        """The node's values for the options the agent advertises, by option ID.

        Category values resolve to the one option of that category; ``by_id`` values win
        over them for the same option. Values the agent doesn't take are skipped and
        reported through ``warn``.
        """
        by_id = value_options(options)
        resolved: dict[str, str] = {}
        for category, value in self.by_category.items():
            matches = [o for o in by_id.values() if is_set(o.category) and o.category == category]
            match matches:
                case []:
                    offered = sorted({
                        o.category for o in by_id.values() if is_set(o.category) and o.category
                    })
                    warn(
                        f"Default {category}={value!r} skipped: the agent has no config option "
                        f"of category {category!r} (categories: {', '.join(offered) or 'none'})"
                    )
                case [option]:
                    if _valid(option, value, f"Default {category}={value!r}", warn):
                        resolved[option.config_id] = value
                case _:
                    ids = ", ".join(o.config_id for o in matches)
                    warn(
                        f"Default {category}={value!r} skipped: options {ids} all have "
                        f"category {category!r}; set one by ID in config_options"
                    )
        for config_id, raw in self.by_id.items():
            value = _as_value(raw)
            if (option := by_id.get(config_id)) is None:
                warn(
                    f"Config option {config_id}={value!r} skipped: the agent has no such "
                    f"option (options: {', '.join(sorted(by_id)) or 'none'})"
                )
            elif _valid(option, value, f"Config option {config_id}={value!r}", warn):
                resolved[config_id] = value
        return resolved

    def initial_options(
        self,
        template: Sequence[SessionConfigOption] | None,
        picked: Mapping[str, str],
        warn: Callable[[str], None],
    ) -> list[InitialSessionConfigOption]:
        """Initial config options for a session request (``session/new``, ``session/resume``).

        Args:
            template: The options of another session of the agent, to resolve categories
                and validate values with (None before the agent's first session: then
                only values by ID are sent, unchecked; the agent ignores unknown ones)
            picked: Values the session's picker set, by option ID (win over the node's)
            warn: Reports values that are skipped
        """
        values: dict[str, str | bool]
        if template is None:
            values = {**self.by_id, **picked}
            booleans: set[str] = set()
        else:
            values = {**self.resolve(template, warn), **valid_picks(template, picked)}
            by_id = value_options(template)
            booleans = {i for i, o in by_id.items() if isinstance(o, BooleanSessionConfigOption)}
        initial: list[InitialSessionConfigOption] = []
        for config_id, value in values.items():
            if isinstance(value, bool):
                initial.append(InitialConfigOptionBoolean(config_id=config_id, value=value))
            elif config_id in booleans:
                flag = value == "true"
                initial.append(InitialConfigOptionBoolean(config_id=config_id, value=flag))
            else:
                initial.append(InitialConfigOptionId(config_id=config_id, value=value))
        return initial


def valid_picks(
    options: Sequence[SessionConfigOption], picked: Mapping[str, str]
) -> dict[str, str]:
    """The picker values of ``picked`` that the agent's options take.

    Others are dropped without a warning: a session's overrides can hold values of
    another agent the session ran on before.
    """
    by_id = value_options(options)
    return {
        config_id: value
        for config_id, value in picked.items()
        if (option := by_id.get(config_id)) is not None and value in option_values(option)
    }


def _valid(option: ValueOption, value: str, label: str, warn: Callable[[str], None]) -> bool:
    values = option_values(option)
    if value in values:
        return True
    warn(f"{label} skipped: option {option.config_id!r} takes {', '.join(values) or 'nothing'}")
    return False
