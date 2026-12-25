"""Langfuse prompt provider implementation."""

from typing import TYPE_CHECKING, Any

from langfuse import Langfuse

from agentpool.prompts.base import BasePromptProvider


if TYPE_CHECKING:
    from agentpool_config.prompt_hubs import LangfuseConfig


class LangfusePromptHub(BasePromptProvider):
    """Langfuse prompt provider implementation."""

    name = "langfuse"
    supports_versions = True
    supports_variables = True

    def __init__(self, config: LangfuseConfig) -> None:
        from langfuse.api.client import LangfuseAPI

        self.config = config
        secret = config.secret_key.get_secret_value()
        pub = config.public_key.get_secret_value()
        self._client = Langfuse(secret_key=secret, public_key=pub, host=str(config.host))
        self._api_client = LangfuseAPI(
            base_url=str(config.host),
            x_langfuse_public_key=pub,
            username=pub,
            password=secret,
        )

    async def get_prompt(
        self,
        name: str,
        version: str | None = None,
        variables: dict[str, Any] | None = None,
    ) -> str:
        """Get and optionally compile a prompt from Langfuse."""
        version_num: int | None = None
        label: str | None = None
        if version:
            stripped = version[1:] if version.startswith(("v", "V")) else version
            if stripped.isdigit():
                version_num = int(stripped)
            else:
                label = version
        prompt = self._client.get_prompt(
            name,
            type="text",
            version=version_num,
            label=label,
            cache_ttl_seconds=self.config.cache_ttl_seconds,
            max_retries=self.config.max_retries,
            fetch_timeout_seconds=self.config.fetch_timeout_seconds,
        )
        if variables:
            return prompt.compile(**variables)
        return prompt.prompt

    async def list_prompts(self) -> list[str]:
        """List available prompts from Langfuse."""
        try:
            names: list[str] = []
            page = 1
            while True:
                response = self._api_client.prompts.list(page=page)
                names.extend(prompt_meta.name for prompt_meta in response.data)
                if page >= response.meta.total_pages or not response.data:
                    break
                page += 1
        except Exception:  # noqa: BLE001
            # Fallback to empty list if listing fails
            return []
        else:
            return names


if __name__ == "__main__":
    import anyio
    from pydantic import SecretStr

    from agentpool_config.prompt_hubs import LangfuseConfig

    config = LangfuseConfig(secret_key=SecretStr("test"), public_key=SecretStr(""))
    prompt_hub = LangfusePromptHub(config)

    async def main() -> None:
        print(await prompt_hub.list_prompts())

    anyio.run(main)
