"""Builtin prompt provider."""

from typing import TYPE_CHECKING, Any

from agentpool.prompts.base import BasePromptProvider
from agentpool_config.system_prompts import StaticPromptConfig


if TYPE_CHECKING:
    from agentpool_config.system_prompts import StaticPromptConfig


class BuiltinPromptProvider(BasePromptProvider):
    """Default provider using system prompts."""

    supports_variables = True
    name = "builtin"

    def __init__(self, manifest_prompts: dict[str, StaticPromptConfig]) -> None:
        from jinjarope import Environment

        self.prompts = manifest_prompts
        self.env = Environment(autoescape=False, undefined="silent", trim_blocks=False)

    async def get_prompt(
        self,
        name: str,
        version: str | None = None,
        variables: dict[str, Any] | None = None,
    ) -> str:
        """Get prompt content as string."""
        if name not in self.prompts:
            raise KeyError(f"Prompt not found: {name}")

        prompt = self.prompts[name]
        content = prompt.content

        # Parse template to find required variables
        required_vars = self.env._native.undeclared_variables_in_str(content)
        if variables and (unknown_vars := (set(variables) - required_vars)):
            vars_ = ", ".join(unknown_vars)

            raise KeyError(f"Unknown variables for prompt {name}: {vars_}")

        if required_vars:
            if not variables:
                req = ", ".join(required_vars)

                raise KeyError(f"Prompt {name} requires variables: {req}")

            # Check for missing required variables
            missing_vars = required_vars - set(variables or {})
            if missing_vars:
                vars_ = ", ".join(missing_vars)

                raise KeyError(f"Missing required variables for prompt {name}: {vars_}")

            try:
                content = self.env.render_string(content, **variables)
            except Exception as e:
                raise ValueError(f"Failed to render prompt {name}: {e}") from e

        return content

    async def list_prompts(self) -> list[str]:
        """List available prompt identifiers."""
        return list(self.prompts.keys())

    def get_prompt_variables(self, name: str) -> set[str]:
        """Return undeclared template variable names for a builtin prompt."""
        if (prompt := self.prompts.get(name)) is None:
            return set()
        return self.env._native.undeclared_variables_in_str(prompt.content)
