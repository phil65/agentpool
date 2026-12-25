"""Serve the pool's prompt library as MCP prompts."""

from typing import TYPE_CHECKING, Any

from fastmcp.prompts.base import Prompt, PromptArgument
from fastmcp.server.providers.base import Provider
from pydantic import PrivateAttr

from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import Sequence

    from agentpool.prompts.manager import PromptManager


logger = get_logger(__name__)

BUILTIN = "builtin"


def prompt_name(provider: str, identifier: str) -> str:
    """The MCP name of a prompt: its own for the library's, ``<provider>.<name>`` for a hub's."""
    return identifier if provider == BUILTIN else f"{provider}.{identifier}"


class _PoolPrompt(Prompt):
    """MCP prompt backed by a ``PromptManager`` entry."""

    _prompts: PromptManager = PrivateAttr()
    _provider: str = PrivateAttr()
    _identifier: str = PrivateAttr()

    def __init__(
        self,
        *,
        prompts: PromptManager,
        provider: str,
        identifier: str,
        name: str,
        description: str,
        arguments: list[PromptArgument] | None = None,
    ) -> None:
        super().__init__(name=name, description=description, arguments=arguments)
        self._prompts = prompts
        self._provider = provider
        self._identifier = identifier

    async def render(self, arguments: dict[str, Any] | None = None) -> str:
        hub = None if self._provider == BUILTIN else self._provider
        return await self._prompts.get_from(
            self._identifier,
            provider=hub,
            variables=arguments or None,
        )


class PoolPromptsProvider(Provider):
    """FastMCP prompt provider serving a pool's prompt library.

    The library's own prompts (``prompts.system_prompts``) keep their names; prompts of
    prompt hubs (``prompts.providers``) are served as ``<provider>.<name>``. Prompts are
    listed when a client asks, and fetched when it gets one, so hub changes show up.
    """

    def __init__(self, prompts: PromptManager, names: Sequence[str] | None = None) -> None:
        """Initialize the provider.

        Args:
            prompts: The pool's prompt manager
            names: Only these prompts (MCP names); all without
        """
        super().__init__()
        self._prompts = prompts
        self._names = set(names) if names is not None else None

    async def _list_prompts(self) -> Sequence[Prompt]:
        builtin = self._prompts.get_builtin_prompts()
        served: list[Prompt] = []
        for provider, identifiers in (await self._prompts.list_prompts()).items():
            for identifier in identifiers:
                name = prompt_name(provider, identifier)
                if self._names is not None and name not in self._names:
                    continue
                arguments: list[PromptArgument] | None = None
                if provider == BUILTIN and (config := builtin.get(identifier)) is not None:
                    description = f"{config.category.capitalize()} prompt from the pool's library"
                    arguments = self._arguments(identifier)
                else:
                    description = f"Prompt {identifier!r} from the {provider} prompt hub"
                served.append(
                    _PoolPrompt(
                        prompts=self._prompts,
                        provider=provider,
                        identifier=identifier,
                        name=name,
                        description=description,
                        arguments=arguments,
                    )
                )
        return served

    def _arguments(self, identifier: str) -> list[PromptArgument]:
        """The variables of a library prompt's template, as required arguments."""
        try:
            variables = self._prompts.get_builtin_prompt_variables(identifier)
        except Exception as e:  # noqa: BLE001  # A broken template: the others are still served
            logger.warning("Prompt has an invalid template", prompt=identifier, error=str(e))
            return []
        return [PromptArgument(name=name, required=True) for name in sorted(variables)]
