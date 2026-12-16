"""pydantic-ai capabilities of native agents, written in pydantic-ai's agent spec format.

An entry names a capability class by its serialization name, in one of the forms of
pydantic-ai's `AgentSpec.capabilities`:

- `Name`: no arguments
- `{Name: value}`: a single positional argument
- `{Name: {key: value, ...}}`: keyword arguments

Names resolve like in `pydantic_ai.Agent.from_spec`, in this order: the classes listed in a
config's `capability_types` (`{Name: "module:Class"}`), the capabilities installed packages
register in the `pydantic_ai.capabilities` entry point group, pydantic-ai's own capabilities,
then those of `pydantic-ai-harness` when it is installed. Nothing is imported until a name is
used.

These are not agentpool's `AgentCapabilities` (`agentpool.agents.capabilities`), which declare
what an agent type supports.
"""

from collections.abc import Iterator, Mapping, Sequence
from functools import cache
import importlib
import importlib.util
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError
from pydantic_ai.agent.spec import (
    CapabilityNamespace,
    CapabilitySpec,
    CapabilitySpecContext,
    capability_spec_context,
    get_capability_registry,
    load_capability_from_nested_spec,
)


if TYPE_CHECKING:
    from pydantic_ai.capabilities import AbstractCapability


type CapabilitySpecEntry = str | dict[str, Any]
"""One capability in pydantic-ai's spec format: `Name`, `{Name: arg}` or `{Name: {kwargs}}`."""

HARNESS_PACKAGE = "pydantic_ai_harness"
"""The import name of pydantic-ai-harness, whose capabilities resolve by name when installed."""

ENTRY_POINT_GROUP = "pydantic_ai.capabilities"
"""The entry point group in which packages register capabilities for pydantic-ai specs."""


@cache
def harness_capability_names() -> frozenset[str]:
    """The names pydantic-ai-harness exports, empty when it is not installed.

    Only the package itself is imported (its exports load lazily), so this doesn't tell
    capabilities from the other classes and constants it exports: those fail when loaded.
    """
    if importlib.util.find_spec(HARNESS_PACKAGE) is None:
        return frozenset()
    exported = vars(importlib.import_module(HARNESS_PACKAGE)).get("__all__", ())
    return frozenset(name for name in exported if isinstance(name, str))


class CapabilityRegistry(Mapping[str, "type[AbstractCapability[Any]]"]):
    """pydantic-ai's capability registry, plus the capabilities of pydantic-ai-harness.

    Iterating lists pydantic-ai's registry (custom types, entry points and built-ins). Names of
    the harness are found by lookup only, as its exports are not all capabilities.
    """

    def __init__(self, custom_types: Mapping[str, str] | None = None) -> None:
        """Create the registry.

        Args:
            custom_types: Own capability classes: their serialization name mapped to the
                `module:Class` import path of the class
        """
        namespace = CapabilityNamespace(
            names=dict(custom_types or {}), entry_points=ENTRY_POINT_GROUP
        )
        self._registry = get_capability_registry(namespace=namespace)

    def __getitem__(self, name: str) -> type[AbstractCapability[Any]]:
        if name in self._registry:
            return self._registry[name]
        if name not in harness_capability_names():
            raise KeyError(name)
        # pydantic-ai's registry imports the class and checks it (a capability, by that name)
        namespace = CapabilityNamespace(names={name: f"{HARNESS_PACKAGE}:{name}"})
        return get_capability_registry(namespace=namespace)[name]

    def __contains__(self, name: object) -> bool:
        # Without importing: a class that fails to load fails when the agent is created
        return isinstance(name, str) and (
            name in self._registry or name in harness_capability_names()
        )

    def __iter__(self) -> Iterator[str]:
        return iter(self._registry)

    def __len__(self) -> int:
        return len(self._registry)


def _unknown_capability_message(name: str, registry: CapabilityRegistry) -> str:
    if harness_capability_names():
        harness_note = "Capabilities of pydantic-ai-harness resolve by their class name too."
    else:
        harness_note = (
            "Capabilities of pydantic-ai-harness need it installed "
            "(`pip install pydantic-ai-harness`, the release matching your pydantic-ai)."
        )
    return (
        f"Unknown capability {name!r}. Available: {', '.join(sorted(registry))}. "
        f"{harness_note} Own capability classes go into `capability_types` "
        "as `{Name: 'module:Class'}`."
    )


def parse_capability_spec(entry: CapabilitySpecEntry) -> CapabilitySpec:
    """Parse one entry of the spec format.

    Raises:
        ValueError: If the entry has none of the spec's forms (a mapping with one key)
    """
    try:
        return CapabilitySpec.model_validate(entry)
    except ValidationError as e:
        msg = (
            f"Invalid capability entry {entry!r}: expected `Name`, `{{Name: argument}}` "
            "or `{Name: {keyword: value, ...}}`"
        )
        raise ValueError(msg) from e


def check_capability_specs(
    entries: Sequence[CapabilitySpecEntry],
    custom_types: Mapping[str, str] | None = None,
) -> None:
    """Check that each entry has the spec's form and names a known capability.

    Nothing is imported or instantiated: wrong arguments, or a class that fails to import,
    fail in `load_capabilities`.

    Raises:
        ValueError: If an entry is malformed or names no known capability
    """
    if entries:  # The registry reads the installed entry points
        _check_names(entries, CapabilityRegistry(custom_types))


def _check_names(entries: Sequence[CapabilitySpecEntry], registry: CapabilityRegistry) -> None:
    for entry in entries:
        spec = parse_capability_spec(entry)
        if spec.name not in registry:
            raise ValueError(_unknown_capability_message(spec.name, registry))


def _instantiate(
    cls: type[AbstractCapability[Any]], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> AbstractCapability[Any]:
    return cls.from_spec(*args, **kwargs)


def load_capabilities(
    entries: Sequence[CapabilitySpecEntry],
    custom_types: Mapping[str, str] | None = None,
) -> list[AbstractCapability[Any]]:
    """Instantiate capabilities from entries in pydantic-ai's spec format.

    Each class builds its instance with its `from_spec`, as in `pydantic_ai.Agent.from_spec`.
    A capability that takes another one as a spec (such as `PrefixTools`) resolves it with the
    same registry.

    Args:
        entries: The capabilities, in pydantic-ai's spec format
        custom_types: Own capability classes: their serialization name mapped to the
            `module:Class` import path of the class

    Raises:
        ValueError: If a name is unknown, a class fails to import or rejects its arguments
    """
    if not entries:
        return []
    registry = CapabilityRegistry(custom_types)
    _check_names(entries, registry)
    token = capability_spec_context.set(CapabilitySpecContext(registry, _instantiate))
    try:
        return [load_capability_from_nested_spec(parse_capability_spec(e)) for e in entries]
    finally:
        capability_spec_context.reset(token)
