"""Model configurations: the `model` of a native agent.

Import-light on purpose: models are built lazily by `get_model()`.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, cast

from pydantic import ConfigDict, Field, ImportString, SecretStr
from schemez import Schema

from agentpool_config.model_names import (
    AnthropicModelName,
    GoogleModelName,
    ModelId,
    OpenaiModelName,
    OpenrouterModelName,
)


if TYPE_CHECKING:
    from pydantic_ai import ModelSettings as PyAIModelSettings
    from pydantic_ai.models import Model
    from pydantic_ai.models.fallback import FallbackModel
    from pydantic_ai.models.function import FunctionModel


class BaseModelConfig(Schema):
    """Base for model configurations."""

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "Base model"})

    type: str = Field(init=False)
    """Type discriminator for model configs."""

    def get_model(self) -> Model:
        """Create and return actual model instance."""
        msg = f"Model creation not implemented for {self.__class__.__name__}"
        raise NotImplementedError(msg)

    def get_model_settings(self) -> PyAIModelSettings:
        """Return model settings as a dictionary."""
        return {}


def build_nested_model(config: ModelId | str | BaseModelConfig) -> Model:
    """Create the model of a nested config, with that config's settings attached.

    The settings of a top-level config are passed to the agent; nested ones (the models
    of a fallback, delegation or augmented model) would be lost otherwise.
    """
    if not isinstance(config, BaseModelConfig):
        return StringModelConfig(identifier=config).get_model()
    from pydantic_ai.models import Model
    from pydantic_ai.settings import merge_model_settings

    model = config.get_model()
    if isinstance(model, Model) and (settings := config.get_model_settings()):
        model._settings = merge_model_settings(model.settings, settings)
    return model


class FallbackModelConfig(BaseModelConfig):
    """Configuration for fallback strategy."""

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "Fallback model"})

    type: Literal["fallback"] = Field(default="fallback", init=False)
    """Type identifier for fallback model."""

    models: list[ModelId | str | AnyModelConfig] = Field(
        min_length=1,
        title="Fallback models",
        examples=[["openai:gpt-5-nano", "anthropic:claude-sonnet-4-5"]],
    )
    """Ordered list of models to try in sequence."""

    def get_model(self) -> FallbackModel:
        from pydantic_ai.models.fallback import FallbackModel

        return FallbackModel(*[build_nested_model(m) for m in self.models])


class ImportModelConfig(BaseModelConfig):
    """Configuration for importing external models."""

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "Import model"})

    type: Literal["import"] = Field(default="import", init=False)
    """Type identifier for import model."""

    model: ImportString[Any] = Field(
        examples=["my_models.CustomModel"],
        title="Model import path",
    )
    """Import path to the model class or function."""

    kw_args: dict[str, Any] = Field(
        default_factory=dict,
        examples=[{"base_url": "http://localhost:8000", "timeout": 30}],
        title="Model arguments",
    )
    """Keyword arguments to instantiate the imported model class with (any YAML value)."""

    def get_model(self) -> Any:
        return self.model(**self.kw_args) if isinstance(self.model, type) else self.model


GENERIC_SETTINGS = frozenset({
    "cache",
    "citations",
    "extra_body",
    "extra_headers",
    "first_event_timeout",
    "framing_announcement",
    "frequency_penalty",
    "logit_bias",
    "max_retries",
    "max_tokens",
    "parallel_tool_calls",
    "presence_penalty",
    "request_timeout",
    "seed",
    "service_tier",
    "stop_sequences",
    "temperature",
    "thinking",
    "thinking_summary",
    "timeout",
    "tool_choice",
    "top_k",
    "top_p",
})
"""The keys of pydantic-ai's generic `ModelSettings`, which every model config offers."""

CacheRetention = Literal["5m", "30m", "1h", "12h"]
ProviderCacheTtl = Literal["5m", "1h"]


class CacheConfig(Schema):
    """Detailed prompt-cache configuration (pydantic-ai's `CacheConfig`)."""

    retention: CacheRetention | None = Field(default=None, title="Cache retention")
    """The retention to cache with, snapped to the nearest tier the provider supports.

    When omitted, the provider's default retention is used.
    """

    messages: bool | None = Field(default=None, title="Cache messages")
    """Whether to also cache the growing conversation, not only the stable prompt prefix.

    Default: `True`.
    """


class ToolOrOutputConfig(Schema):
    """Restricts function tools while keeping output tools and text output available."""

    function_tools: list[str] = Field(examples=[["search", "read"]], title="Function tools")
    """The names of the function tools available to the model."""


class BaseSettingsModelConfig(BaseModelConfig):
    """Base for model configs carrying pydantic-ai model settings.

    Every field that isn't in `non_settings_fields` is a model setting. Generic settings keep
    their name; a provider config's own fields are named after the provider's settings key
    without its prefix (`reasoning_effort` is `openai_reasoning_effort`), unless that would
    collide with a generic setting, in which case they keep the full key
    (`openai_service_tier`).
    """

    settings_prefix: ClassVar[str | None] = None
    """Prefix of the provider's own settings keys (`openai` for `openai_*`)."""

    non_settings_fields: ClassVar[frozenset[str]] = frozenset({"type", "identifier"})
    """Fields that configure the model itself rather than its requests."""

    max_tokens: int | None = Field(
        default=None,
        ge=1,
        examples=[1024, 2048, 4096],
        title="Maximum tokens",
    )
    """The maximum number of tokens to generate before stopping."""

    temperature: float | None = Field(
        default=None,
        ge=0.0,
        examples=[0.0, 0.7, 1.0, 2.0],
        title="Temperature",
    )
    """Amount of randomness injected into the response."""

    top_p: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        examples=[0.1, 0.9, 1.0],
        title="Top-p (nucleus sampling)",
    )
    """An alternative to sampling with temperature, called nucleus sampling."""

    top_k: int | None = Field(default=None, ge=1, examples=[40], title="Top-k")
    """Only sample from the top K options for each subsequent token."""

    timeout: float | None = Field(
        default=None,
        ge=0.0,
        examples=[30.0, 60.0, 120.0],
        title="Request timeout",
    )
    """Override the client-level default timeout for a request (each attempt), in seconds."""

    request_timeout: float | None = Field(
        default=None,
        gt=0.0,
        examples=[120.0],
        title="Overall request deadline",
    )
    """A deadline for one request to one model including SDK retries, in seconds."""

    first_event_timeout: float | None = Field(
        default=None,
        gt=0.0,
        examples=[30.0],
        title="First event deadline",
    )
    """A deadline for a streamed request to produce its first output, in seconds."""

    max_retries: int | None = Field(default=None, ge=0, examples=[0, 2], title="SDK retries")
    """How many times the provider SDK retries a failed request (`0`: a single attempt)."""

    parallel_tool_calls: bool | None = Field(default=None, title="Allow parallel tool calls")
    """Whether to allow parallel tool calls."""

    tool_choice: Literal["none", "required", "auto"] | list[str] | ToolOrOutputConfig | None = (
        Field(default=None, examples=["auto", ["search"]], title="Tool choice")
    )
    """Which tools the model can use.

    `auto` (default) lets the model decide, `required` forces a tool call, `none` disables
    function tools, a list of names forces a call to one of them, and `function_tools`
    restricts function tools while keeping output tools available.
    """

    seed: int | None = Field(default=None, examples=[42, 123, 999], title="Random seed")
    """The random seed to use for the model, theoretically allowing for deterministic results."""

    presence_penalty: float | None = Field(
        default=None,
        ge=-2.0,
        le=2.0,
        examples=[-1.0, 0.0, 0.5, 1.0],
        title="Presence penalty",
    )
    """Penalize new tokens based on whether they have appeared in the text so far."""

    frequency_penalty: float | None = Field(
        default=None,
        ge=-2.0,
        le=2.0,
        examples=[-1.0, 0.0, 0.5, 1.0],
        title="Frequency penalty",
    )
    """Penalize new tokens based on their existing frequency in the text so far."""

    logit_bias: dict[str, int] | None = Field(
        default=None,
        examples=[{"5678": -100}, {"1234": 100}],
        title="Logit bias",
    )
    """Modify the likelihood of specified tokens appearing in the completion."""

    stop_sequences: list[str] | None = Field(
        default=None,
        examples=[["STOP", "END"], ["\n\n"]],
        title="Stop sequences",
    )
    """Sequences that will cause the model to stop generating."""

    thinking: bool | Literal["minimal", "low", "medium", "high", "xhigh", "max"] | None = Field(
        default=None,
        examples=[True, "high"],
        title="Thinking",
    )
    """Enable (`true`), disable (`false`) or set the effort of thinking/reasoning.

    Mapped to each provider's own setting; a provider-specific thinking setting takes
    precedence.
    """

    thinking_summary: bool | None = Field(default=None, title="Thinking summary")
    """Whether the model should return readable thinking (a summary of its reasoning)."""

    service_tier: Literal["auto", "default", "flex", "priority"] | None = Field(
        default=None,
        title="Service tier",
    )
    """The cross-provider service tier, mapped to each provider's own tiers."""

    cache: bool | CacheRetention | CacheConfig | None = Field(
        default=None,
        examples=[True, "1h", {"retention": "1h", "messages": False}],
        title="Prompt caching",
    )
    """Enable, configure or disable library-managed prompt caching.

    `true` caches with the provider's default retention, a retention string picks one, and
    `false` turns caching off where the provider would cache by default.
    """

    citations: bool | None = Field(default=None, title="Citations")
    """Whether to ask for citations from providers that only cite when asked."""

    framing_announcement: Literal["always", "when_needed", "never"] | None = Field(
        default=None,
        title="Framing announcement",
    )
    """When to tell the model what the application's `<system>` blocks mean."""

    extra_headers: dict[str, str] | None = Field(
        default=None,
        examples=[{"Custom-Header": "value"}],
        title="Extra headers",
    )
    """Extra HTTP headers sent with every request."""

    extra_body: Any | None = Field(default=None, title="Extra body")
    """Extra JSON fields sent in the request body (service-specific options)."""

    @classmethod
    def settings_key(cls, field_name: str) -> str:
        """The pydantic-ai settings key a field is sent as.

        Args:
            field_name: Name of a settings field of this config
        """
        prefix = cls.settings_prefix
        if prefix is None or field_name in GENERIC_SETTINGS or field_name.startswith(f"{prefix}_"):
            return field_name
        return f"{prefix}_{field_name}"

    def convert_setting(self, field_name: str, value: Any) -> Any:
        """Turn a config value into the value pydantic-ai expects.

        Args:
            field_name: Name of the settings field
            value: Its (non-None) value
        """
        match value:
            case ToolOrOutputConfig(function_tools=tools):
                from pydantic_ai.settings import ToolOrOutput

                return ToolOrOutput(function_tools=tools)
            case Schema():
                return value.model_dump(exclude_none=True)
            case _:
                return value

    def get_model_settings(self) -> PyAIModelSettings:
        """Get model settings in pydantic-ai format."""
        settings = {
            self.settings_key(name): self.convert_setting(name, value)
            for name, value in self
            if name not in self.non_settings_fields and value is not None
        }
        return cast("PyAIModelSettings", settings)


class StringModelConfig(BaseSettingsModelConfig):
    """Configuration for string-based model references."""

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "String model"})

    type: Literal["string"] = Field(default="string", init=False)
    """Type identifier for string model."""

    identifier: ModelId | str = Field(
        examples=["openai:gpt-5-nano", "anthropic:claude-sonnet-4-5"],
        title="Model identifier",
    )
    """String identifier for the model."""

    def get_model(self) -> Model:
        from agentpool.llm import infer_model

        return infer_model(self.identifier)


class FunctionModelConfig(BaseModelConfig):
    """Configuration for function-based model references."""

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "Function model"})

    type: Literal["function"] = Field(default="function", init=False)
    """Type identifier for function model."""

    function: ImportString[Callable[..., Any]] = Field(title="Function import path")
    """Function identifier for the model."""

    def get_model(self) -> FunctionModel:
        from agentpool.llm import function_to_model

        return function_to_model(self.function)


class TestModelConfig(BaseModelConfig):
    """Configuration for test models."""

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "Test model"})

    __test__: ClassVar[bool] = False  # Not a test class, despite the name

    type: Literal["test"] = Field(default="test", init=False)
    """Type identifier for test model."""

    custom_output_text: str | None = Field(
        default=None,
        examples=["Test response", "Mock output for testing"],
        title="Custom output text",
    )
    """Optional custom text to return from the test model."""

    call_tools: list[str] | Literal["all"] = Field(
        default="all",
        examples=["all", ["tool1", "tool2"]],
        title="Available tools",
    )
    """Tools that can be called by the test model."""

    tool_args: dict[str, dict[str, Any]] | None = Field(
        default=None,
        examples=[{"read": {"path": "/test/file.txt"}}],
        title="Fixed tool arguments",
    )
    """Optional mapping of tool_name -> args to use instead of generated args."""

    seed: int = Field(default=0, title="Random seed")
    """Seed for generating random tool arguments (when tool_args not specified)."""

    def get_model(self) -> Any:
        if self.tool_args:
            from agentpool.llm import FixedArgsTestModel

            return FixedArgsTestModel(
                tool_args=self.tool_args,
                custom_output_text=self.custom_output_text,
                call_tools=self.call_tools,
                seed=self.seed,
            )
        from pydantic_ai.models.test import TestModel

        return TestModel(
            custom_output_text=self.custom_output_text,
            call_tools=self.call_tools,
            seed=self.seed,
        )


class OpenAIModelConfig(BaseSettingsModelConfig):
    """Configuration for OpenAI models (Responses API)."""

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "OpenAI model"})

    settings_prefix: ClassVar[str | None] = "openai"

    type: Literal["openai"] = Field(default="openai", init=False)
    """Type identifier for OpenAI model."""

    identifier: OpenaiModelName | str = Field(
        examples=["gpt-5", "gpt-5-mini"],
        title="Model identifier",
    )
    """String identifier for the model."""

    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None = (
        Field(default=None, title="Reasoning effort")
    )
    """Constrains effort on reasoning for reasoning models."""

    reasoning_summary: Literal["detailed", "concise", "auto"] | None = Field(
        default=None,
        title="Reasoning summary",
    )
    """A summary of the reasoning performed by the model: `concise`, `detailed` or `auto`."""

    reasoning_context: Literal["auto", "current_turn", "all_turns"] | None = Field(
        default=None,
        title="Reasoning context",
    )
    """Which prior-turn reasoning items the model can use, for models that support it."""

    reasoning_mode: Literal["standard", "pro"] | None = Field(
        default=None,
        title="Reasoning mode",
    )
    """`pro` performs more model work for reliability on hard tasks (GPT-5.6 family)."""

    reasoning_deadline: Literal["24h"] | None = Field(
        default=None,
        title="Reasoning deadline",
    )
    """Deadline of a persistent reasoning turn (e.g. `24h`)."""

    send_reasoning_ids: bool | None = Field(default=None, title="Send reasoning IDs")
    """Whether to send the IDs of reasoning, text and function call parts from the history.

    Enabled by default for reasoning models. Disable if you get errors about items not
    matching.
    """

    text_verbosity: Literal["low", "medium", "high"] | None = Field(
        default=None,
        title="Text verbosity",
    )
    """Constrains the verbosity of the model's text response."""

    logprobs: bool | None = Field(default=None, title="Include log probabilities")
    """Include log probabilities in the response."""

    top_logprobs: int | None = Field(
        default=None,
        ge=0,
        le=20,
        title="Top log probabilities",
    )
    """Include log probabilities of the top n tokens in the response."""

    user: str | None = Field(default=None, title="User identifier")
    """A unique identifier representing the end-user (being replaced by `safety_identifier`)."""

    safety_identifier: str | None = Field(default=None, title="Safety identifier")
    """A stable (hashed) identifier of the end-user, to help OpenAI detect policy violations."""

    openai_service_tier: (
        Literal["auto", "default", "flex", "scale", "priority", "fast", "ultrafast"] | None
    ) = Field(default=None, title="OpenAI service tier")
    """OpenAI's own service tier; takes precedence over the generic `service_tier`."""

    store: bool | None = Field(default=None, title="Store output")
    """Whether OpenAI stores the output of this request."""

    moderation: dict[str, Any] | None = Field(
        default=None,
        examples=[{"model": "omni-moderation-latest"}],
        title="Moderation",
    )
    """Run moderation on the input and output of the request."""

    prompt_cache_key: str | None = Field(default=None, title="Prompt cache key")
    """Used by OpenAI to cache responses for similar requests to optimize cache hit rates."""

    prompt_cache_retention: Literal["in_memory", "24h"] | None = Field(
        default=None,
        title="Prompt cache retention",
    )
    """The prompt cache retention; `24h` enables extended caching (before GPT-5.6)."""

    prompt_cache_options: dict[str, Any] | None = Field(
        default=None,
        examples=[{"mode": "explicit", "ttl": "12h"}],
        title="Prompt cache options",
    )
    """Implicit/explicit cache breakpoints (`mode`) and their `ttl`, for GPT-5.6 and later."""

    prompt_cache_diagnostics: bool | None = Field(
        default=None,
        title="Prompt cache diagnostics",
    )
    """Whether to request prompt cache diagnostics (default `true` where supported)."""

    cache_instructions: bool | None = Field(default=None, title="Cache instructions")
    """Whether to add a prompt cache breakpoint after the last static instruction."""

    prediction: dict[str, Any] | None = Field(
        default=None,
        examples=[{"type": "content", "content": "predicted response text"}],
        title="Predicted output",
    )
    """Predicted output for the model to use as a starting point (predictive outputs)."""

    native_tools: list[dict[str, Any]] | None = Field(
        default=None,
        examples=[[{"type": "web_search"}]],
        title="Native tools",
    )
    """OpenAI's built-in tools to use (file search, web search, ...)."""

    previous_response_id: Literal["auto"] | str | None = Field(  # noqa: PYI051
        default=None,
        title="Previous response ID",
    )
    """A prior response to continue server-side; `auto` uses the latest one in the history."""

    conversation_id: Literal["auto"] | str | None = Field(  # noqa: PYI051
        default=None,
        title="Conversation ID",
    )
    """An OpenAI conversation to continue server-side; `auto` uses the latest one in the history."""

    background: bool | None = Field(default=None, title="Background mode")
    """Run the request in background mode and poll until it completes (long requests)."""

    context_management: list[dict[str, Any]] | None = Field(
        default=None,
        title="Context management",
    )
    """Server-side automatic compaction inside the regular `/responses` call."""

    truncation: Literal["disabled", "auto"] | None = Field(
        default=None,
        title="Truncation strategy",
    )
    """`auto` drops input items in the middle of the conversation to fit the context window."""

    transport: Literal["http", "websocket"] | None = Field(default=None, title="Transport")
    """Send requests over HTTP (default) or one kept-open Responses WebSocket."""

    continuous_usage_stats: bool | None = Field(default=None, title="Continuous usage stats")
    """Return cumulative usage with each streamed chunk."""

    include_code_execution_outputs: bool | None = Field(
        default=None,
        title="Include code execution outputs",
    )
    """Whether to include the code execution results in the response."""

    include_file_search_results: bool | None = Field(
        default=None,
        title="Include file search results",
    )
    """Whether to include the file search results in the response."""

    include_web_search_sources: bool | None = Field(
        default=None,
        title="Include web search sources",
    )
    """Whether to include the sources of each web search in the response."""

    include_web_search_results: bool | None = Field(
        default=None,
        title="Include web search results",
    )
    """Whether to include the text the model read from web searches in the response."""

    include_raw_annotations: bool | None = Field(default=None, title="Include raw annotations")
    """Whether to keep the raw annotation payloads in `TextPart.provider_details`."""

    include_unmapped_response_data: bool | None = Field(
        default=None,
        title="Include unmapped response data",
    )
    """Whether to keep response data pydantic-ai doesn't map in `provider_details`."""

    def get_model(self) -> Any:
        from agentpool.llm import infer_model

        return infer_model("openai:" + self.identifier)


class OpenAICompatibleModelConfig(BaseSettingsModelConfig):
    """A model served by any OpenAI-compatible API, given its base URL.

    For gateways and local servers without a provider of their own in pydantic-ai, such as
    LM Studio (`http://localhost:1234/v1`), Perplexity (`https://api.perplexity.ai`),
    Requesty (`https://router.requesty.ai/v1`) or OpenCode Zen (`https://opencode.ai/zen/v1`).
    """

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "OpenAI-compatible model"})

    non_settings_fields: ClassVar[frozenset[str]] = frozenset({
        "type",
        "identifier",
        "base_url",
        "provider_name",
        "api_key",
        "api",
    })

    type: Literal["openai-compatible"] = Field(default="openai-compatible", init=False)
    """Type identifier for OpenAI-compatible models."""

    identifier: str = Field(examples=["qwen/qwen3-coder", "sonar-pro"], title="Model identifier")
    """The model's name as the service knows it."""

    base_url: str = Field(
        examples=["http://localhost:1234/v1", "https://router.requesty.ai/v1"],
        title="Base URL",
    )
    """The base URL of the service's OpenAI-compatible API."""

    provider_name: str = Field(
        examples=["lm-studio", "requesty", "perplexity"],
        title="Provider name",
    )
    """Names the service in message history and telemetry.

    Stateful history data (response and file IDs) is only sent back to a provider of the same
    name, so changing it later stops that data from being sent for older history.
    """

    api_key: SecretStr | None = Field(default=None, title="API key", examples=["sk-..."])
    """The service's API key, if it needs one (`OPENAI_API_KEY` is never sent to it)."""

    api: Literal["chat", "responses"] = Field(default="chat", title="API")
    """Which OpenAI API the service implements: Chat Completions, or the Responses API."""

    def get_model(self) -> Model:
        """Create the model, talking to the configured base URL."""
        from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
        from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

        provider = OpenAICompatibleProvider(
            self.provider_name,
            base_url=self.base_url,
            api_key=self.api_key.get_secret_value() if self.api_key else None,
        )
        if self.api == "responses":
            return OpenAIResponsesModel(self.identifier, provider=provider)
        return OpenAIChatModel(self.identifier, provider=provider)


class OpenRouterModelConfig(BaseSettingsModelConfig):
    """Configuration for OpenRouter models.

    OpenRouter provides access to many models through a unified API.
    """

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "OpenRouter model"})

    settings_prefix: ClassVar[str | None] = "openrouter"

    type: Literal["openrouter"] = Field(default="openrouter", init=False)
    """Type identifier for OpenRouter model."""

    identifier: OpenrouterModelName | str = Field(
        examples=["anthropic/claude-sonnet-4.5", "openai/gpt-5"],
        title="Model identifier",
    )
    """String identifier for the model."""

    models: list[str] | None = Field(
        default=None,
        examples=[["anthropic/claude-sonnet-4.5", "openai/gpt-5"]],
        title="Fallback models",
    )
    """Models to try, in order, if the main model returns an error."""

    provider: dict[str, Any] | None = Field(
        default=None,
        examples=[
            {"order": ["anthropic", "openai"], "allow_fallbacks": True},
            {"only": ["anthropic"], "data_collection": "deny"},
        ],
        title="Provider routing",
    )
    """How requests are routed to the model's providers.

    Options include `order`, `allow_fallbacks`, `require_parameters`, `data_collection`,
    `only`, `ignore`, `quantizations` and `sort` (`price`, `throughput` or `latency`).
    """

    preset: str | None = Field(default=None, title="Preset")
    """A preset managed in the OpenRouter web application."""

    transforms: list[Literal["middle-out"]] | None = Field(default=None, title="Transforms")
    """Transforms for prompts exceeding the context window (`middle-out`)."""

    reasoning: dict[str, Any] | None = Field(
        default=None,
        examples=[{"effort": "high"}, {"max_tokens": 10000, "exclude": True}],
        title="Reasoning",
    )
    """Reasoning configuration: `effort`, `max_tokens`, `exclude` and `enabled`."""

    usage: dict[str, Any] | None = Field(
        default=None,
        examples=[{"include": True}],
        title="Usage accounting",
    )
    """Usage accounting configuration."""

    cache_instructions: bool | ProviderCacheTtl | None = Field(
        default=None,
        title="Cache instructions",
    )
    """Whether to add `cache_control` to stable system instructions (`true` uses 5m)."""

    cache_messages: bool | ProviderCacheTtl | None = Field(default=None, title="Cache messages")
    """Whether to cache the last message in the conversation."""

    cache_tool_definitions: bool | ProviderCacheTtl | None = Field(
        default=None,
        title="Cache tool definitions",
    )
    """Whether to add `cache_control` to the last tool definition."""

    def get_model(self) -> Any:
        from pydantic_ai.models.openrouter import OpenRouterModel

        from agentpool.llm.inference import openrouter_provider

        return OpenRouterModel(self.identifier, provider=openrouter_provider())


class AnthropicModelConfig(BaseSettingsModelConfig):
    """Configuration for Anthropic models."""

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "Anthropic model"})

    settings_prefix: ClassVar[str | None] = "anthropic"

    type: Literal["anthropic"] = Field(default="anthropic", init=False)
    """Type identifier for Anthropic model."""

    identifier: AnthropicModelName | str = Field(
        examples=["claude-sonnet-4-5", "claude-opus-4-5"],
        title="Model identifier",
    )
    """String identifier for the model."""

    anthropic_thinking: dict[str, Any] | None = Field(
        default=None,
        examples=[{"type": "enabled", "budget_tokens": 10000}, {"type": "adaptive"}],
        title="Anthropic thinking",
    )
    """Anthropic's own thinking configuration; takes precedence over the generic `thinking`."""

    thinking_display: Literal["summarized", "omitted"] | None = Field(
        default=None,
        title="Thinking display",
    )
    """Receive a summary of the thinking, or only thinking signatures."""

    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = Field(
        default=None,
        title="Effort",
    )
    """The effort level for the model to use when generating a response."""

    task_budget: dict[str, Any] | None = Field(default=None, title="Task budget")
    """Task budget configuration (`output_config.task_budget`) for supporting models."""

    speed: Literal["standard", "fast"] | None = Field(default=None, title="Speed")
    """`fast` enables high output-tokens-per-second inference on supported models."""

    anthropic_service_tier: Literal["auto", "standard_only"] | None = Field(
        default=None,
        title="Anthropic service tier",
    )
    """Anthropic's own service tier; takes precedence over the generic `service_tier`."""

    inference_geo: Literal["us", "global"] | str | None = Field(  # noqa: PYI051
        default=None,
        title="Inference geography",
    )
    """Where model inference runs (`us` costs 1.1x the standard price)."""

    metadata: dict[str, Any] | None = Field(
        default=None,
        examples=[{"user_id": "user-123"}],
        title="Request metadata",
    )
    """Metadata about the request, such as the `user_id` of the end user."""

    betas: list[str] | None = Field(
        default=None,
        examples=[["interleaved-thinking-2025-05-14"]],
        title="Beta features",
    )
    """Anthropic beta features to enable, merged with the betas added automatically."""

    anthropic_cache: bool | ProviderCacheTtl | None = Field(
        default=None,
        title="Anthropic automatic caching",
    )
    """Anthropic's top-level automatic cache breakpoint; takes precedence over `cache`."""

    cache_instructions: bool | ProviderCacheTtl | None = Field(
        default=None,
        title="Cache instructions",
    )
    """Whether to add `cache_control` to the last system prompt block (`true` uses 5m)."""

    cache_messages: bool | ProviderCacheTtl | None = Field(default=None, title="Cache messages")
    """Whether to add `cache_control` to the last message content block."""

    cache_tool_definitions: bool | ProviderCacheTtl | None = Field(
        default=None,
        title="Cache tool definitions",
    )
    """Whether to add `cache_control` to the last tool definition."""

    cache_diagnostics: bool | None = Field(default=None, title="Cache diagnostics")
    """Request cache diagnostics on every request."""

    previous_message_id: Literal["auto"] | None = Field(
        default=None,
        title="Continue message thread",
    )
    """`auto` continues the Anthropic message thread of the latest response in the history."""

    container: dict[str, Any] | str | Literal[False] | None = Field(
        default=None,
        examples=[
            "container-123",
            {"id": "my-container", "skills": [{"skill_id": "pdf", "type": "anthropic"}]},
            False,
        ],
        title="Container",
    )
    """Container for code execution: an ID, a configuration, or `false` to not reuse one."""

    code_execution_tool_version: Literal["20250825", "20260120", "auto"] | None = Field(
        default=None,
        title="Code execution tool version",
    )
    """Which code execution tool version to send (`auto`: from the model profile)."""

    context_management: dict[str, Any] | None = Field(
        default=None,
        title="Context management",
    )
    """Automatic compaction of older context above a token threshold."""

    eager_input_streaming: bool | None = Field(default=None, title="Eager input streaming")
    """Stream tool call arguments incrementally instead of buffering them."""

    web_tools_allowed_callers: (
        list[
            Literal[
                "direct",
                "code_execution_20250825",
                "code_execution_20260120",
                "code_execution_20260521",
            ]
        ]
        | None
    ) = Field(default=None, title="Web tools allowed callers")
    """Who may invoke the web search and web fetch tools."""

    def get_model(self) -> Any:
        from agentpool.llm import infer_model

        return infer_model("anthropic:" + self.identifier)


class GeminiModelConfig(BaseSettingsModelConfig):
    """Configuration for Gemini models."""

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "Gemini model"})

    settings_prefix: ClassVar[str | None] = "google"

    type: Literal["gemini"] = Field(default="gemini", init=False)
    """Type identifier for Gemini model."""

    identifier: GoogleModelName | str = Field(
        examples=["gemini-2.5-flash", "gemini-2.5-pro"],
        title="Model identifier",
    )
    """String identifier for the model."""

    thinking_config: dict[str, Any] | None = Field(
        default=None,
        examples=[{"thinking_budget": 2048, "include_thoughts": True}],
        title="Thinking configuration",
    )
    """Google's own thinking configuration."""

    safety_settings: list[dict[str, Any]] | None = Field(default=None, title="Safety settings")
    """Safety settings for the request."""

    labels: dict[str, str] | None = Field(default=None, title="Labels")
    """User-defined metadata, used on Vertex AI to break down billed charges."""

    cached_content: str | None = Field(default=None, title="Cached content")
    """The name of cached content to use (it then owns instructions and tools)."""

    cloud_service_tier: (
        Literal[
            "pt_then_on_demand",
            "pt_only",
            "pt_then_flex",
            "pt_then_priority",
            "on_demand",
            "flex_only",
            "priority_only",
        ]
        | None
    ) = Field(default=None, title="Google Cloud service tier")
    """Routing for Provisioned Throughput, Flex and Priority PayGo on Google Cloud."""

    logprobs: bool | None = Field(default=None, title="Include log probabilities")
    """Include log probabilities in the response (Vertex AI only)."""

    top_logprobs: int | None = Field(default=None, ge=0, title="Top log probabilities")
    """Include log probabilities of the top n tokens in the response (Vertex AI only)."""

    model_armor_config: dict[str, Any] | None = Field(default=None, title="Model Armor")
    """Model Armor templates for screening prompts and responses (Vertex AI only)."""

    video_resolution: (
        Literal[
            "MEDIA_RESOLUTION_UNSPECIFIED",
            "MEDIA_RESOLUTION_LOW",
            "MEDIA_RESOLUTION_MEDIUM",
            "MEDIA_RESOLUTION_HIGH",
        ]
        | None
    ) = Field(default=None, title="Video resolution")
    """The resolution videos are processed at."""

    def convert_setting(self, field_name: str, value: Any) -> Any:
        """Turn a config value into the value pydantic-ai expects.

        Args:
            field_name: Name of the settings field
            value: Its (non-None) value
        """
        if field_name == "video_resolution":
            from google.genai.types import MediaResolution

            return MediaResolution(value)
        return super().convert_setting(field_name, value)

    def get_model(self) -> Any:
        from agentpool.llm import infer_model

        return infer_model("gemini:" + self.identifier)


AnyModelConfig = Annotated[
    FallbackModelConfig
    | FunctionModelConfig
    | ImportModelConfig
    | OpenRouterModelConfig
    | StringModelConfig
    | TestModelConfig
    | OpenAIModelConfig
    | OpenAICompatibleModelConfig
    | AnthropicModelConfig
    | GeminiModelConfig,
    Field(discriminator="type"),
]

FallbackModelConfig.model_rebuild()  # Its models are any model config (defined only now)
