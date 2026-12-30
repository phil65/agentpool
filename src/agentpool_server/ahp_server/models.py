"""Agent Host Protocol models (generated from the 1.1.0 spec release, do not edit)."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field


type URI = str
"""A URI string (e.g. `ahp-root://`, `ahp-session:/<uuid>`, or `ahp-chat:/<uuid>`)."""

type PolicyState = Literal["enabled", "disabled", "unconfigured"]
"""Policy configuration state for a model."""

type JsonPrimitive = str | float | bool | None
"""A primitive JSON value: a string, number, boolean, or `null`."""


class ConfigPropertySchema(BaseModel):
    """A JSON Schema-compatible property descriptor with display extensions.

    Standard JSON Schema fields (`type`, `title`, `description`, `default`,
    `enum`) allow validators to process the schema. Display extensions
    (`enumLabels`, `enumDescriptions`) are parallel arrays that provide UI
    metadata for each `enum` value.

    This is the generic base type. See {@link SessionConfigPropertySchema} for
    session-specific extensions."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["string", "number", "boolean", "array", "object"] = Field(
        description="JSON Schema: property type"
    )
    title: str = Field(description="JSON Schema: human-readable label for the property")
    description: str | None = Field(default=None, description="JSON Schema: description / tooltip")
    default: Any = Field(default=None, description="JSON Schema: default value")
    enum: list[JsonPrimitive] | None = Field(
        default=None, description="JSON Schema: allowed values. May be primitives of any JSON type."
    )
    enum_labels: list[str] | None = Field(
        default=None,
        alias="enumLabels",
        description="Display extension: human-readable label per enum value (parallel array)",
    )
    enum_descriptions: list[str] | None = Field(
        default=None,
        alias="enumDescriptions",
        description="Display extension: description per enum value (parallel array)",
    )
    read_only: bool | None = Field(
        default=None,
        alias="readOnly",
        description="JSON Schema: when `true`, the property is displayed but cannot be modified by the user",
    )
    items: ConfigPropertySchema | None = Field(
        default=None,
        description="JSON Schema: schema for array items (used when `type` is `'array'`)",
    )
    min_items: Annotated[int, Field(ge=0)] | None = Field(
        default=None,
        alias="minItems",
        description="JSON Schema: minimum number of array items (used when `type` is `'array'`)",
    )
    max_items: Annotated[int, Field(ge=0)] | None = Field(
        default=None,
        alias="maxItems",
        description="JSON Schema: maximum number of array items (used when `type` is `'array'`)",
    )
    properties: dict[str, ConfigPropertySchema] | None = Field(
        default=None,
        description="JSON Schema: property descriptors for object properties (used when `type` is `'object'`)",
    )
    required: list[str] | None = Field(
        default=None,
        description="JSON Schema: list of required property ids (used when `type` is `'object'`)",
    )
    additional_properties: ConfigPropertySchema | None = Field(
        default=None,
        alias="additionalProperties",
        description="JSON Schema: schema for additional properties not listed in `properties` (used when `type` is `'object'`).",
    )


class ConfigSchema(BaseModel):
    """A JSON Schema object describing available configuration properties.

    This is the generic base type. See {@link SessionConfigSchema} for
    session-specific usage."""

    type: Literal["object"] = Field(default="object", description="JSON Schema: always `'object'`")
    properties: dict[str, ConfigPropertySchema] = Field(
        description="JSON Schema: property descriptors keyed by property id"
    )
    required: list[str] | None = Field(
        default=None, description="JSON Schema: list of required property ids"
    )


class SessionModelInfo(BaseModel):
    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(description="Model identifier")
    provider: str = Field(
        description="Agent provider that owns this model. Matches {@link AgentInfo.provider}."
    )
    name: str = Field(description="Human-readable model name")
    max_context_window: float | None = Field(
        default=None, alias="maxContextWindow", description="Maximum context window size"
    )
    max_output_tokens: float | None = Field(
        default=None,
        alias="maxOutputTokens",
        description="Maximum number of output tokens the model can generate",
    )
    max_prompt_tokens: float | None = Field(
        default=None,
        alias="maxPromptTokens",
        description="Maximum number of prompt (input) tokens the model accepts",
    )
    supports_vision: bool | None = Field(
        default=None, alias="supportsVision", description="Whether the model supports vision"
    )
    policy_state: PolicyState | None = Field(
        default=None, alias="policyState", description="Policy configuration state"
    )
    config_schema: ConfigSchema | None = Field(
        default=None,
        alias="configSchema",
        description="Configuration schema describing model-specific options (e.g. thinking\nlevel). Clients present this as a form and pass the resolved values in\n{@link ModelSelection.config} when creating or changing sessions.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this model.\n\nClients MAY look for well-known keys here to provide enhanced UI.\nFor example, a `pricing` key may carry model pricing metadata.",
    )
    vendor: str | None = Field(
        default=None,
        description="Vendor of this model as the provider reports it, for example `Anthropic`\nor `Azure OpenAI`. This is sometimes the company that serves the model\nrather than the one that built it. Not the same as {@link provider},\nwhich names the agent provider that owns this model. Absent when the\nprovider does not report a vendor. Providers MAY send any value; clients\nSHOULD fall back to a generic presentation for values they do not\nrecognize.",
    )


class ProtectedResourceMetadata(BaseModel):
    """Describes a protected resource's authentication requirements using
    [RFC 9728](https://datatracker.ietf.org/doc/html/rfc9728) (OAuth 2.0
    Protected Resource Metadata) semantics.

    Field names use snake_case to match the RFC 9728 JSON format."""

    resource: str = Field(
        description='REQUIRED. The protected resource\'s resource identifier, a URL using the\n`https` scheme with no fragment component (e.g. `"https://api.github.com"`).',
    )
    resource_name: str | None = Field(
        default=None, description="OPTIONAL. Human-readable name of the protected resource."
    )
    authorization_servers: list[str] | None = Field(
        default=None,
        description="OPTIONAL. JSON array of OAuth authorization server identifier URLs.",
    )
    jwks_uri: str | None = Field(
        default=None, description="OPTIONAL. URL of the protected resource's JWK Set document."
    )
    scopes_supported: list[str] | None = Field(
        default=None,
        description="RECOMMENDED. JSON array of OAuth 2.0 scope values used in authorization requests.",
    )
    bearer_methods_supported: list[str] | None = Field(
        default=None,
        description="OPTIONAL. JSON array of Bearer Token presentation methods supported.",
    )
    resource_signing_alg_values_supported: list[str] | None = Field(
        default=None, description="OPTIONAL. JSON array of JWS signing algorithms supported."
    )
    resource_documentation: str | None = Field(
        default=None, description="OPTIONAL. URL of human-readable documentation for the resource."
    )
    resource_policy_uri: str | None = Field(
        default=None, description="OPTIONAL. URL of the resource's data-usage policy."
    )
    resource_tos_uri: str | None = Field(
        default=None, description="OPTIONAL. URL of the resource's terms of service."
    )
    required: bool | None = Field(
        default=None,
        description="AHP extension. Whether authentication is required for this resource.\n\n- `true` (default) — the agent cannot be used without a valid token.\n  The server SHOULD return `AuthRequired` (`-32007`) if the client\n  attempts to use the agent without authenticating.\n- `false` — the agent works without authentication but MAY offer\n  enhanced capabilities when a token is provided.\n\nClients SHOULD treat an absent field the same as `true`.",
    )


class Icon(BaseModel):
    """An optionally-sized icon that can be displayed in a user interface."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    src: URI = Field(
        description="A standard URI pointing to an icon resource. May be an HTTP/HTTPS URL or a\n`data:` URI with Base64-encoded image data.\n\nConsumers SHOULD take steps to ensure URLs serving icons are from the\nsame domain as the client/server or a trusted domain.\n\nConsumers SHOULD take appropriate precautions when consuming SVGs as they can contain\nexecutable JavaScript.",
    )
    content_type: str | None = Field(
        default=None,
        alias="contentType",
        description='Optional MIME type override if the source MIME type is missing or generic.\nFor example: `"image/png"`, `"image/jpeg"`, or `"image/svg+xml"`.',
    )
    sizes: list[str] | None = Field(
        default=None,
        description='Optional array of strings that specify sizes at which the icon can be used.\nEach string should be in WxH format (e.g., `"48x48"`, `"96x96"`) or `"any"` for scalable formats like SVG.\n\nIf not provided, the client should assume that the icon can be used at any size.',
    )
    theme: Literal["light", "dark"] | None = Field(
        default=None,
        description='Optional specifier for the theme this icon is designed for. `"light"` indicates\nthe icon is designed to be used with a light background, and `"dark"` indicates\nthe icon is designed to be used with a dark background.\n\nIf not provided, the client should assume the icon can be used with any theme.',
    )


class TextPosition(BaseModel):
    """A zero-based position within a textual document."""

    line: float = Field(description="Zero-based line number.")
    character: float = Field(description="Zero-based character offset within the line.")


class TextRange(BaseModel):
    """A range within a textual document."""

    start: TextPosition = Field(description="Start position of the range.")
    end: TextPosition = Field(description="End position of the range.")


class CustomizationLoadingState(BaseModel):
    """Container is being loaded by the host."""

    kind: Literal["loading"] = "loading"


class CustomizationLoadedState(BaseModel):
    """Container loaded successfully."""

    kind: Literal["loaded"] = "loaded"


class CustomizationDegradedState(BaseModel):
    """Container partially loaded but has warnings."""

    kind: Literal["degraded"] = "degraded"
    message: str = Field(description="Human-readable description of the warning.")


class CustomizationErrorState(BaseModel):
    """Container failed to load."""

    kind: Literal["error"] = "error"
    message: str = Field(description="Human-readable error message.")


type CustomizationLoadState = Annotated[
    CustomizationLoadingState
    | CustomizationLoadedState
    | CustomizationDegradedState
    | CustomizationErrorState,
    Field(discriminator="kind"),
]
"""Discriminated load state for a container customization
({@link PluginCustomization} or {@link DirectoryCustomization})."""


class AgentCustomization(BaseModel):
    """A custom agent contributed by a plugin or directory.

    Mirrors the [Open Plugins agent](https://open-plugins.com/agent-builders/components/agents)
    format: a markdown file with YAML frontmatter, where the body is the
    agent's system prompt."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Session-unique opaque identifier. Used by every action that targets a\nspecific customization. Minted by whoever publishes the customization\n(typically the agent host).",
    )
    uri: URI = Field(
        description="Source URI for this customization. A plugin URL, a file URI, or a\ndirectory URI.\n\nFor declarations that live inside a larger file — e.g. an MCP\nserver declared inline in a `plugins.json` manifest — `uri` points\nto the containing file and {@link CustomizationBase.range | `range`}\nnarrows it to the declaration's span.",
    )
    name: str = Field(description="Human-readable name.")
    icons: list[Icon] | None = Field(default=None, description="Icons for UI display.")
    range: TextRange | None = Field(
        default=None,
        description="Optional span within {@link CustomizationBase.uri | `uri`} when this\ncustomization is a subset of a larger file (for example, one entry\nin an inline `mcpServers` block of a `plugins.json` manifest).\nAbsent when the customization covers the whole resource.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this customization.\n\nMirrors the MCP `_meta` convention. Optional and opaque to the\nprotocol; producers and consumers agree on its contents\nout-of-band.",
    )
    enabled: bool | None = Field(
        default=None,
        description="Whether this child is individually enabled. Absent means enabled, so a\nproducer only needs to set it to surface a child that exists but is\nturned off on its own.\n\nThis flag is independent of the parent container's: the **effective**\nenabled state of a plugin child is the plugin's derived enabled value and\n`(child.enabled ?? true)`, so a disabled plugin disables every child\nregardless of each child's own flag. A directory child instead uses the\ndirectory's `enabled` value and its own flag. An MCP-served skill uses the\nserver's effective enabled value and its own flag.\n\nA child is turned on or off by id with\n{@link SessionCustomizationToggledAction | `session/customizationToggled`}.",
    )
    type: Literal["agent"] = "agent"
    description: str | None = Field(
        default=None,
        description="Short description of what the agent specializes in and when to\ninvoke it. Sourced from the agent file's frontmatter `description`.",
    )
    model: str | None = Field(
        default=None,
        description="Model the agent is pinned to, sourced from the agent file's\nfrontmatter `model`. Absent means the agent inherits the session's\ndefault model.",
    )
    tools: list[str] | None = Field(
        default=None,
        description='Allowlist of tool names the agent is scoped to, sourced from the\nagent file\'s frontmatter `tools`. A non-empty list restricts the\nagent to exactly those tools. Absent — or an empty list — imposes no\nrestriction beyond the session default: the agent may use any\navailable tool. Producers express "no restriction" by omitting the\nfield rather than sending an empty array, so an empty list carries no\nmeaning distinct from absence.',
    )
    disable_model_invocation: bool | None = Field(
        default=None,
        alias="disableModelInvocation",
        description="When `true`, the agent will not auto-delegate to this custom agent\nas a sub-agent; it can only be selected by the user. Absent or\n`false` means the agent may delegate to it.",
    )
    disable_user_invocation: bool | None = Field(
        default=None,
        alias="disableUserInvocation",
        description="When `true`, the user cannot select this custom agent (for example,\nin a picker); it remains available for the agent to auto-delegate\nto. Absent or `false` means the user may select it.",
    )


class SkillCustomization(BaseModel):
    """A skill contributed by a plugin, directory, or MCP server.

    Covers both [Open Plugins skill formats](https://open-plugins.com/agent-builders/components/skills)
    — the `skills/` directory layout (one subdirectory per skill, each with
    a `SKILL.md`) and the flatter `commands/` directory of slash-command
    skills."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Session-unique opaque identifier. Used by every action that targets a\nspecific customization. Minted by whoever publishes the customization\n(typically the agent host).",
    )
    uri: URI = Field(
        description="Source URI for this customization. A plugin URL, a file URI, or a\ndirectory URI.\n\nFor declarations that live inside a larger file — e.g. an MCP\nserver declared inline in a `plugins.json` manifest — `uri` points\nto the containing file and {@link CustomizationBase.range | `range`}\nnarrows it to the declaration's span.",
    )
    name: str = Field(description="Human-readable name.")
    icons: list[Icon] | None = Field(default=None, description="Icons for UI display.")
    range: TextRange | None = Field(
        default=None,
        description="Optional span within {@link CustomizationBase.uri | `uri`} when this\ncustomization is a subset of a larger file (for example, one entry\nin an inline `mcpServers` block of a `plugins.json` manifest).\nAbsent when the customization covers the whole resource.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this customization.\n\nMirrors the MCP `_meta` convention. Optional and opaque to the\nprotocol; producers and consumers agree on its contents\nout-of-band.",
    )
    enabled: bool | None = Field(
        default=None,
        description="Whether this child is individually enabled. Absent means enabled, so a\nproducer only needs to set it to surface a child that exists but is\nturned off on its own.\n\nThis flag is independent of the parent container's: the **effective**\nenabled state of a plugin child is the plugin's derived enabled value and\n`(child.enabled ?? true)`, so a disabled plugin disables every child\nregardless of each child's own flag. A directory child instead uses the\ndirectory's `enabled` value and its own flag. An MCP-served skill uses the\nserver's effective enabled value and its own flag.\n\nA child is turned on or off by id with\n{@link SessionCustomizationToggledAction | `session/customizationToggled`}.",
    )
    type: Literal["skill"] = "skill"
    description: str | None = Field(
        default=None,
        description="Short description used for help text and auto-invocation matching.\nSourced from the skill's frontmatter `description`.",
    )
    disable_model_invocation: bool | None = Field(
        default=None,
        alias="disableModelInvocation",
        description="When `true`, only the user can invoke this skill — the agent will not\nauto-invoke it. Sourced from the command skill's frontmatter\n`disable-model-invocation` flag.",
    )
    disable_user_invocation: bool | None = Field(
        default=None,
        alias="disableUserInvocation",
        description="When `true`, the user cannot directly invoke this skill (for example,\nas a slash command); it remains available for the agent to\nauto-invoke. Absent or `false` means the user may invoke it.",
    )


class PromptCustomization(BaseModel):
    """A prompt contributed by a plugin or directory."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Session-unique opaque identifier. Used by every action that targets a\nspecific customization. Minted by whoever publishes the customization\n(typically the agent host).",
    )
    uri: URI = Field(
        description="Source URI for this customization. A plugin URL, a file URI, or a\ndirectory URI.\n\nFor declarations that live inside a larger file — e.g. an MCP\nserver declared inline in a `plugins.json` manifest — `uri` points\nto the containing file and {@link CustomizationBase.range | `range`}\nnarrows it to the declaration's span.",
    )
    name: str = Field(description="Human-readable name.")
    icons: list[Icon] | None = Field(default=None, description="Icons for UI display.")
    range: TextRange | None = Field(
        default=None,
        description="Optional span within {@link CustomizationBase.uri | `uri`} when this\ncustomization is a subset of a larger file (for example, one entry\nin an inline `mcpServers` block of a `plugins.json` manifest).\nAbsent when the customization covers the whole resource.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this customization.\n\nMirrors the MCP `_meta` convention. Optional and opaque to the\nprotocol; producers and consumers agree on its contents\nout-of-band.",
    )
    enabled: bool | None = Field(
        default=None,
        description="Whether this child is individually enabled. Absent means enabled, so a\nproducer only needs to set it to surface a child that exists but is\nturned off on its own.\n\nThis flag is independent of the parent container's: the **effective**\nenabled state of a plugin child is the plugin's derived enabled value and\n`(child.enabled ?? true)`, so a disabled plugin disables every child\nregardless of each child's own flag. A directory child instead uses the\ndirectory's `enabled` value and its own flag. An MCP-served skill uses the\nserver's effective enabled value and its own flag.\n\nA child is turned on or off by id with\n{@link SessionCustomizationToggledAction | `session/customizationToggled`}.",
    )
    type: Literal["prompt"] = "prompt"
    description: str | None = Field(
        default=None, description="Short description of what the prompt does."
    )


class RuleCustomization(BaseModel):
    """A rule contributed by a plugin or directory.

    Mirrors the [Open Plugins rule](https://open-plugins.com/agent-builders/components/rules)
    format: a markdown file (e.g. `.mdc`) whose body is injected into
    context while the rule is active. This type also covers tool-specific
    "instruction" formats (e.g. VS Code Copilot's
    `.github/instructions/*.md`), which differ only in naming — they
    share the same semantics of `description`, optional always-on
    activation, and optional glob scoping."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Session-unique opaque identifier. Used by every action that targets a\nspecific customization. Minted by whoever publishes the customization\n(typically the agent host).",
    )
    uri: URI = Field(
        description="Source URI for this customization. A plugin URL, a file URI, or a\ndirectory URI.\n\nFor declarations that live inside a larger file — e.g. an MCP\nserver declared inline in a `plugins.json` manifest — `uri` points\nto the containing file and {@link CustomizationBase.range | `range`}\nnarrows it to the declaration's span.",
    )
    name: str = Field(description="Human-readable name.")
    icons: list[Icon] | None = Field(default=None, description="Icons for UI display.")
    range: TextRange | None = Field(
        default=None,
        description="Optional span within {@link CustomizationBase.uri | `uri`} when this\ncustomization is a subset of a larger file (for example, one entry\nin an inline `mcpServers` block of a `plugins.json` manifest).\nAbsent when the customization covers the whole resource.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this customization.\n\nMirrors the MCP `_meta` convention. Optional and opaque to the\nprotocol; producers and consumers agree on its contents\nout-of-band.",
    )
    enabled: bool | None = Field(
        default=None,
        description="Whether this child is individually enabled. Absent means enabled, so a\nproducer only needs to set it to surface a child that exists but is\nturned off on its own.\n\nThis flag is independent of the parent container's: the **effective**\nenabled state of a plugin child is the plugin's derived enabled value and\n`(child.enabled ?? true)`, so a disabled plugin disables every child\nregardless of each child's own flag. A directory child instead uses the\ndirectory's `enabled` value and its own flag. An MCP-served skill uses the\nserver's effective enabled value and its own flag.\n\nA child is turned on or off by id with\n{@link SessionCustomizationToggledAction | `session/customizationToggled`}.",
    )
    type: Literal["rule"] = "rule"
    description: str | None = Field(
        default=None, description="Description of what the rule enforces."
    )
    always_apply: bool | None = Field(
        default=None,
        alias="alwaysApply",
        description="When `true`, the rule is always active (subject to `globs` if any).\nWhen `false` or absent, the agent or user decides whether to apply\nthe rule.",
    )
    globs: list[str] | None = Field(
        default=None,
        description="Glob patterns the rule applies to. When present, the rule is only\nactive for matching files.",
    )


class HookCustomization(BaseModel):
    """A hook manifest contributed by a plugin or directory."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Session-unique opaque identifier. Used by every action that targets a\nspecific customization. Minted by whoever publishes the customization\n(typically the agent host).",
    )
    uri: URI = Field(
        description="Source URI for this customization. A plugin URL, a file URI, or a\ndirectory URI.\n\nFor declarations that live inside a larger file — e.g. an MCP\nserver declared inline in a `plugins.json` manifest — `uri` points\nto the containing file and {@link CustomizationBase.range | `range`}\nnarrows it to the declaration's span.",
    )
    name: str = Field(description="Human-readable name.")
    icons: list[Icon] | None = Field(default=None, description="Icons for UI display.")
    range: TextRange | None = Field(
        default=None,
        description="Optional span within {@link CustomizationBase.uri | `uri`} when this\ncustomization is a subset of a larger file (for example, one entry\nin an inline `mcpServers` block of a `plugins.json` manifest).\nAbsent when the customization covers the whole resource.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this customization.\n\nMirrors the MCP `_meta` convention. Optional and opaque to the\nprotocol; producers and consumers agree on its contents\nout-of-band.",
    )
    enabled: bool | None = Field(
        default=None,
        description="Whether this child is individually enabled. Absent means enabled, so a\nproducer only needs to set it to surface a child that exists but is\nturned off on its own.\n\nThis flag is independent of the parent container's: the **effective**\nenabled state of a plugin child is the plugin's derived enabled value and\n`(child.enabled ?? true)`, so a disabled plugin disables every child\nregardless of each child's own flag. A directory child instead uses the\ndirectory's `enabled` value and its own flag. An MCP-served skill uses the\nserver's effective enabled value and its own flag.\n\nA child is turned on or off by id with\n{@link SessionCustomizationToggledAction | `session/customizationToggled`}.",
    )
    type: Literal["hook"] = "hook"


class CustomizationEnablementGlobal(BaseModel):
    kind: Literal["global"] = "global"
    enabled: bool


class CustomizationEnablementWorkspace(BaseModel):
    kind: Literal["workspace"] = "workspace"
    uri: URI
    enabled: bool


class CustomizationEnablementSession(BaseModel):
    kind: Literal["session"] = "session"
    enabled: bool


type CustomizationEnablement = Annotated[
    CustomizationEnablementGlobal
    | CustomizationEnablementWorkspace
    | CustomizationEnablementSession,
    Field(discriminator="kind"),
]
"""A single explicit enablement decision."""


class McpServerStartingState(BaseModel):
    """Server is registered with the host but has not yet started."""

    kind: Literal["starting"] = "starting"
    blocking: bool | None = Field(
        default=None,
        description="Hosts SHOULD set this to `true` when this server's startup will hold back\nthe processing of new messages (for example, the next turn) while the\nserver's contributions — such as its tools — are discovered.\n\nClients MAY dispatch\n{@link SessionMcpServerBackgroundRequestedAction | `session/mcpServerBackgroundRequested`}\nthrough an appropriate affordance to ask the host to background the\nstartup.",
    )


class McpServerReadyState(BaseModel):
    """Server is running and serving requests."""

    kind: Literal["ready"] = "ready"


type McpAuthRequiredReason = Literal["required", "expired", "insufficientScope"]
"""Why an MCP server is currently in the {@link McpServerStatus.AuthRequired}
state. Mirrors the three failure modes defined by the
[MCP authorization spec](https://modelcontextprotocol.io/specification/2025-11-25/basic/authorization.md)."""


class McpOAuthClient(BaseModel):
    """A pre-registered OAuth client that clients use instead of dynamic client
    registration when resolving an MCP authentication challenge."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    client_id: str = Field(
        alias="clientId",
        description="OAuth client identifier registered with the authorization server.",
    )
    client_secret: str | None = Field(
        default=None,
        alias="clientSecret",
        description="OAuth client secret for a confidential client. Absence means the client is\npublic and uses a secretless flow such as authorization code with PKCE.",
    )


class McpServerAuthRequiredState(BaseModel):
    """Server is reachable but cannot serve requests until the client
    authenticates. Mirrors the discovery flow defined by
    [RFC 9728](https://datatracker.ietf.org/doc/html/rfc9728)
    (Protected Resource Metadata) and the OAuth 2.1 / RFC 6750 challenge
    semantics required by the MCP authorization spec.

    Clients react to this state by calling the existing `authenticate`
    command with the {@link ProtectedResourceMetadata.resource | resource}
    carried here. There is **no** `notify/authRequired` notification for
    MCP servers — the action stream is the single source of truth.

    When the transition is triggered by a request issued during a turn
    — most commonly
    {@link McpAuthRequiredReason.InsufficientScope | `InsufficientScope`}
    surfacing mid-tool-call — the host SHOULD also raise
    {@link SessionStatus.InputNeeded} on the session so the block is
    visible at the summary level. Clients SHOULD watch this status on
    any MCP server backing a running tool call and surface an explicit
    affordance (e.g. a "grant additional access" prompt) tied to that
    tool call, rather than relying on the user to notice the
    customization’s status badge."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    reason: McpAuthRequiredReason = Field(description="Why authentication is required.")
    oauth_client: McpOAuthClient | None = Field(
        default=None,
        alias="oauthClient",
        description="Pre-registered OAuth client to use for authorization. When present, clients\nMUST use these credentials instead of dynamic client registration.",
    )
    resource: ProtectedResourceMetadata = Field(
        description="RFC 9728 Protected Resource Metadata. The `resource` field is the\ncanonical MCP server URI per RFC 8707, used as the OAuth `resource`\nindicator. `authorization_servers` is REQUIRED by the MCP\nauthorization spec.",
    )
    required_scopes: list[str] | None = Field(
        default=None,
        alias="requiredScopes",
        description='Scopes required for the current challenge, parsed from the\n`WWW-Authenticate: Bearer scope="…"` header (or `scopes_supported`\nfallback). Authoritative for the next authorization request — clients\nMUST NOT assume any subset/superset relationship to\n`resource.scopes_supported`.',
    )
    description: str | None = Field(
        default=None,
        description="Human-readable hint, typically from the OAuth `error_description`.",
    )
    kind: Literal["authRequired"] = "authRequired"


class ErrorInfo(BaseModel):
    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    error_type: str = Field(alias="errorType", description="Error type identifier")
    message: str = Field(description="Human-readable error message")
    stack: str | None = Field(default=None, description="Stack trace")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this error.\nClients MAY look for well-known optional keys here to provide enhanced UI\n(e.g. a structured chat fetch error for richer, localized messaging).",
    )


class McpServerErrorState(BaseModel):
    """Server failed to start, crashed, or otherwise transitioned to a
    non-recoverable error. Use {@link McpServerStatus.AuthRequired}
    for authentication failures."""

    kind: Literal["error"] = "error"
    error: ErrorInfo = Field(description="Error details.")


class McpServerStoppedState(BaseModel):
    """Server has been shut down. The host MAY remove the server from the
    session entirely shortly after this state."""

    kind: Literal["stopped"] = "stopped"


type McpServerState = Annotated[
    McpServerStartingState
    | McpServerReadyState
    | McpServerAuthRequiredState
    | McpServerErrorState
    | McpServerStoppedState,
    Field(discriminator="kind"),
]
"""Discriminated union of all MCP server lifecycle states.
Discriminated by `kind` (a {@link McpServerStatus} value)."""


class AhpMcpUiHostCapabilitiesServerTools(BaseModel):
    """Producer proxies the MCP `tools/*` methods to the upstream server."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    list_changed: bool | None = Field(default=None, alias="listChanged")


class AhpMcpUiHostCapabilitiesServerResources(BaseModel):
    """Producer proxies the MCP `resources/*` methods to the upstream server."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    list_changed: bool | None = Field(default=None, alias="listChanged")


class AhpMcpUiHostCapabilitiesSampling(BaseModel):
    """Producer serves `sampling/createMessage` via `mcpMethodCall`."""

    tools: dict[str, Any] | None = None


class AhpMcpUiHostCapabilities(BaseModel):
    """The subset of MCP App
    [`HostCapabilities`](https://github.com/modelcontextprotocol/ext-apps/blob/main/specification/draft/apps.mdx)
    an AHP host can derive from the upstream MCP server (and from AHP's own
    forwarding plumbing). Advertised on
    {@link McpServerCustomizationApps.capabilities} so clients can pass it
    through into the `hostCapabilities` of the `ui/initialize` response
    delivered to an MCP App View.

    Field names mirror the MCP Apps spec exactly, so the AHP-side producer
    can pass them straight through into the `hostCapabilities` of the
    `ui/initialize` response delivered to the View.

    Capabilities outside this set (`openLinks`, `downloadFile`, `sandbox`,
    `experimental`) are decided locally by whichever AHP client renders the
    View and are NOT part of this AHP-level advertisement — only the
    server-derived subset is.

    An agent host MUST only advertise a capability when it actually accepts the
    corresponding methods/notifications on the `mcp://` channel:

    - {@link serverTools}: host proxies `tools/list` and `tools/call` to
      the MCP server. When `listChanged` is `true`, the host also forwards
      `notifications/tools/list_changed`.
    - {@link serverResources}: host proxies `resources/read`,
      `resources/list`, and `resources/templates/list` to the MCP server.
      When `listChanged` is `true`, the host also forwards
      `notifications/resources/list_changed`.
    - {@link logging}: host accepts `notifications/message` log entries
      from the App and forwards them via `mcpNotification` (and forwards
      `logging/setLevel` calls to the server).
    - {@link sampling}: host serves `sampling/createMessage` via
      `mcpMethodCall`. When `sampling.tools` is present, the host also
      accepts SEP-1577 `tools` / `toolChoice` / `tool_use` content blocks
      inside `CreateMessageRequest`."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    server_tools: AhpMcpUiHostCapabilitiesServerTools | None = Field(
        default=None,
        alias="serverTools",
        description="Producer proxies the MCP `tools/*` methods to the upstream server.",
    )
    server_resources: AhpMcpUiHostCapabilitiesServerResources | None = Field(
        default=None,
        alias="serverResources",
        description="Producer proxies the MCP `resources/*` methods to the upstream server.",
    )
    logging: dict[str, Any] | None = Field(
        default=None,
        description="Producer accepts `notifications/message` log entries from the App via `mcpNotification`.",
    )
    sampling: AhpMcpUiHostCapabilitiesSampling | None = Field(
        default=None, description="Producer serves `sampling/createMessage` via `mcpMethodCall`."
    )


class McpServerCustomizationApps(BaseModel):
    """Information from the agent host needed to render MCP Apps served
    by this MCP server."""

    capabilities: AhpMcpUiHostCapabilities = Field(
        description="The subset of MCP App\n[`HostCapabilities`](https://github.com/modelcontextprotocol/ext-apps/blob/main/specification/draft/apps.mdx)\nthe AHP host can satisfy for Views backed by this server. The\nclient feeds these straight through into the `hostCapabilities` of\nthe `ui/initialize` response delivered to the View.",
    )


class McpServerCustomization(BaseModel):
    """An MCP server contributed by a plugin or directory.

    When the server is declared inline in the containing plugin manifest,
    `uri` points at the manifest file and
    {@link CustomizationBase.range | `range`} narrows it to the
    declaration's span.

    The MCP server customization also reflects its current status."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Session-unique opaque identifier. Used by every action that targets a\nspecific customization. Minted by whoever publishes the customization\n(typically the agent host).",
    )
    uri: URI = Field(
        description="Source URI for this customization. A plugin URL, a file URI, or a\ndirectory URI.\n\nFor declarations that live inside a larger file — e.g. an MCP\nserver declared inline in a `plugins.json` manifest — `uri` points\nto the containing file and {@link CustomizationBase.range | `range`}\nnarrows it to the declaration's span.",
    )
    name: str = Field(description="Human-readable name.")
    icons: list[Icon] | None = Field(default=None, description="Icons for UI display.")
    range: TextRange | None = Field(
        default=None,
        description="Optional span within {@link CustomizationBase.uri | `uri`} when this\ncustomization is a subset of a larger file (for example, one entry\nin an inline `mcpServers` block of a `plugins.json` manifest).\nAbsent when the customization covers the whole resource.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this customization.\n\nMirrors the MCP `_meta` convention. Optional and opaque to the\nprotocol; producers and consumers agree on its contents\nout-of-band.",
    )
    type: Literal["mcpServer"] = "mcpServer"
    enablement: list[CustomizationEnablement] | None = Field(
        default=None,
        description="Explicit enablement decisions for this customization, one entry per scope\nthat has one. This is a wire contract: producers MUST publish entries\nsorted by descending specificity (Session, Workspace, then Global).\nThe agent host emits at most one Workspace entry, for the session's primary\nworking directory. Consumers MAY treat\n`enablement[0]` as the decisive decision and\n`enablement?.[0]?.enabled ?? true` as the effective enabled value. An\nabsent or empty array means no explicit decision exists, so the\ncustomization is enabled by default.\n\nFlows in both directions. A client publishes this alongside a customization\nto assert its global decision, which is authoritative for the Global scope;\na client always includes its global entry, even when enabled. The host\npublishes the fully resolved set across all scopes, and consumers derive\nthe effective enabled value from that set.",
    )
    state: McpServerState = Field(description="Current lifecycle state of the MCP server.")
    channel: URI | None = Field(
        default=None,
        description="An `mcp://`-protocol channel the client uses to side-channel traffic\ninto the upstream MCP server itself. The channel is NOT a fresh raw MCP\nconnection: it piggybacks on the AHP transport\nand skips the MCP `initialize` sequence.\n\nThe agent host MAY only serve a subset of MCP on this\nchannel; the served subset is described by domain-specific\ncapabilities such as those in\n{@link McpServerCustomizationApps.capabilities}.\n\nThe channel URI SHOULD be stable across the server's lifetime, but\nthe agent host MAY change it (for example across a restart) and\nMAY only expose it while the server is in\n{@link McpServerStatus.Ready | `Ready`}. Absence means no\nside-channel is currently available.",
    )
    mcp_app: McpServerCustomizationApps | None = Field(
        default=None,
        alias="mcpApp",
        description="MCP App support. This property SHOULD be advertised for MCP servers\nwhich support apps.",
    )
    children: list[SkillCustomization] | None = Field(
        default=None,
        description="Skills served by this MCP server, for example through the MCP skills\nextension (SEP-2640).\n\nAbsent means the host has not discovered skills for this server, or\ndoes not support MCP-served skills. An empty array means the server\nwas queried and serves none.\n\nA skill's effective enabled state is the server's effective enabled\nvalue and `(skill.enabled ?? true)`. A skill is turned on or off by id\nwith [`session/customizationToggled`](/reference/session#sessioncustomizationtoggledaction).",
    )


type ChildCustomization = Annotated[
    AgentCustomization
    | SkillCustomization
    | PromptCustomization
    | RuleCustomization
    | HookCustomization
    | McpServerCustomization,
    Field(discriminator="type"),
]
"""Child customizations that live inside a {@link PluginCustomization} or
{@link DirectoryCustomization}."""


class PluginCustomization(BaseModel):
    """An [Open Plugins](https://open-plugins.com/) plugin."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Session-unique opaque identifier. Used by every action that targets a\nspecific customization. Minted by whoever publishes the customization\n(typically the agent host).",
    )
    uri: URI = Field(
        description="Source URI for this customization. A plugin URL, a file URI, or a\ndirectory URI.\n\nFor declarations that live inside a larger file — e.g. an MCP\nserver declared inline in a `plugins.json` manifest — `uri` points\nto the containing file and {@link CustomizationBase.range | `range`}\nnarrows it to the declaration's span.",
    )
    name: str = Field(description="Human-readable name.")
    icons: list[Icon] | None = Field(default=None, description="Icons for UI display.")
    range: TextRange | None = Field(
        default=None,
        description="Optional span within {@link CustomizationBase.uri | `uri`} when this\ncustomization is a subset of a larger file (for example, one entry\nin an inline `mcpServers` block of a `plugins.json` manifest).\nAbsent when the customization covers the whole resource.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this customization.\n\nMirrors the MCP `_meta` convention. Optional and opaque to the\nprotocol; producers and consumers agree on its contents\nout-of-band.",
    )
    client_id: str | None = Field(
        default=None,
        alias="clientId",
        description="`clientId` of the client that contributed this container. Absent for\nserver-originated entries.",
    )
    load: CustomizationLoadState | None = Field(
        default=None,
        description="Host-reported load state. Absent means the host has not yet reported\na load state for this container.",
    )
    children: list[ChildCustomization] | None = Field(
        default=None,
        description="Children discovered inside this container.\n\nAbsent means the host has not parsed this container yet. An empty\narray means the host parsed the container and it contributes\nnothing.",
    )
    type: Literal["plugin"] = "plugin"
    enablement: list[CustomizationEnablement] | None = Field(
        default=None,
        description="Explicit enablement decisions. See {@link McpServerCustomization.enablement}.",
    )
    version: str | None = Field(
        default=None,
        description='Version of the plugin, sourced from the\n[Open Plugins](https://open-plugins.com/) manifest\'s optional\n`version` field (semver, e.g. `"1.2.0"`). Absent when the manifest\ndeclares no version — the field is optional there — or the source\nhas no version concept. Provenance / display only: the host neither\nparses nor enforces it.',
    )


type ChildCustomizationType = Literal["agent", "skill", "prompt", "rule", "hook", "mcpServer"]
"""Customization types that appear as children of a
{@link PluginCustomization} or {@link DirectoryCustomization}."""


class DirectoryCustomization(BaseModel):
    """A directory the host watches for this session.

    Presence in the customization list signals that the host may discover
    customizations from this directory. When `writable` is `true`, clients
    MAY persist new customizations into the directory using
    [`resourceWrite`](/reference/common#resourcewrite); the host will
    then surface the resulting child via the customization actions.

    The directory may not yet exist on disk."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Session-unique opaque identifier. Used by every action that targets a\nspecific customization. Minted by whoever publishes the customization\n(typically the agent host).",
    )
    uri: URI = Field(
        description="Source URI for this customization. A plugin URL, a file URI, or a\ndirectory URI.\n\nFor declarations that live inside a larger file — e.g. an MCP\nserver declared inline in a `plugins.json` manifest — `uri` points\nto the containing file and {@link CustomizationBase.range | `range`}\nnarrows it to the declaration's span.",
    )
    name: str = Field(description="Human-readable name.")
    icons: list[Icon] | None = Field(default=None, description="Icons for UI display.")
    range: TextRange | None = Field(
        default=None,
        description="Optional span within {@link CustomizationBase.uri | `uri`} when this\ncustomization is a subset of a larger file (for example, one entry\nin an inline `mcpServers` block of a `plugins.json` manifest).\nAbsent when the customization covers the whole resource.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this customization.\n\nMirrors the MCP `_meta` convention. Optional and opaque to the\nprotocol; producers and consumers agree on its contents\nout-of-band.",
    )
    client_id: str | None = Field(
        default=None,
        alias="clientId",
        description="`clientId` of the client that contributed this container. Absent for\nserver-originated entries.",
    )
    load: CustomizationLoadState | None = Field(
        default=None,
        description="Host-reported load state. Absent means the host has not yet reported\na load state for this container.",
    )
    children: list[ChildCustomization] | None = Field(
        default=None,
        description="Children discovered inside this container.\n\nAbsent means the host has not parsed this container yet. An empty\narray means the host parsed the container and it contributes\nnothing.",
    )
    type: Literal["directory"] = "directory"
    enabled: bool = Field(description="Whether this container is currently enabled.")
    contents: ChildCustomizationType = Field(
        description="Which child customization type this directory holds."
    )
    writable: bool = Field(description="Whether clients may write into this directory.")


type Customization = Annotated[
    PluginCustomization | DirectoryCustomization | McpServerCustomization,
    Field(discriminator="type"),
]
"""A top-level customization active in a session. Either a container
({@link PluginCustomization} or {@link DirectoryCustomization}) whose
child customizations live in its
{@link ContainerCustomizationBase.children | `children`} array, or a
bare {@link McpServerCustomization} surfaced directly by the host."""


class MultipleChatsCapability(BaseModel):
    """Options for the {@link AgentCapabilities.multipleChats} capability."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    fork: bool | None = Field(
        default=None,
        description='The agent can fork a chat from a specific turn. When absent or `false`,\nclients MUST NOT pass a {@link ChatSource} with `kind: "fork"` to\n`createChat`.\nForking always implies multi-chat support.',
    )
    side_chat: bool | None = Field(
        default=None,
        alias="sideChat",
        description='The agent can create a side chat from a specific turn. When absent or\n`false`, clients MUST NOT pass a {@link ChatSource} with\n`kind: "sideChat"` to `createChat`.\n\nA side chat receives the source turn as context without copying the source\ntranscript into its own visible history. The source is identified by a\nstable `turnId`, which the host resolves against the source chat\'s current\n`activeTurn` or retained history. When it names the current active turn,\nthe host snapshots the available partial assistant response at creation\ntime. Side-chat support always implies multi-chat support.',
    )


class MultipleWorkingDirectoriesCapability(BaseModel):
    """Options for the {@link AgentCapabilities.multipleWorkingDirectories} capability."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    immutable_primary: bool | None = Field(
        default=None,
        alias="immutablePrimary",
        description="The agent's **first** working directory (index `0` of\n{@link CreateSessionParams.workingDirectories}) is an immutable primary:\nits URI is fixed for the lifetime of the session — clients MUST NOT remove,\nreorder, or replace it. Additional directories after it remain equal peers\nthat can be added and removed freely. When\n{@link primaryReplacement} is also `true`, clients that recognize that\ncapability MUST instead treat the primary as protected and replaceable.\n\nAdvertised by backends whose agent process is rooted at a single directory\nthat cannot change once the session has started. A backend MAY also\nadvertise this with {@link primaryReplacement} for compatibility with\nclients that do not recognize the newer capability: those clients retain\nthe safe immutable-primary behavior, while newer clients allow only the\ntargeted replacement action. When both are absent or `false`, all\ndirectories are equal peers.",
    )
    primary_replacement: bool | None = Field(
        default=None,
        alias="primaryReplacement",
        description="The agent's first working-directory slot (index `0`) is a protected primary\nwhose URI can be atomically replaced with\n`session/workingDirectoryReplaced`. Clients MUST NOT remove that slot with\ngeneric membership actions; additional directories remain equal peers.\n\nBackends use this when their cwd-bearing directory can move during a\nsession. It MAY be `true` together with {@link immutablePrimary}; this\npreserves the immutable-primary guarantee for older clients that do not\nrecognize this capability. Clients that recognize this capability MUST\nallow a targeted replacement even when `immutablePrimary` is also `true`.",
    )


class AgentCapabilities(BaseModel):
    """Static capabilities an {@link AgentInfo} advertises. Modelled after MCP
    capabilities: each field is opt-in and its presence (an empty object `{}`)
    signals support, while absence means the feature is unsupported and the
    corresponding client commands MUST NOT be used. Sub-fields carry
    per-capability options."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    multiple_chats: MultipleChatsCapability | None = Field(
        default=None,
        alias="multipleChats",
        description="The agent can host more than one concurrent chat per session. When absent,\nclients MUST NOT call `createChat` to open chats beyond the default one the\nsession starts with. An empty object `{}` advertises multi-chat without\nsource-based creation; set {@link MultipleChatsCapability.fork} or\n{@link MultipleChatsCapability.sideChat} to allow the corresponding\ncreation mode.",
    )
    multiple_working_directories: MultipleWorkingDirectoriesCapability | None = Field(
        default=None,
        alias="multipleWorkingDirectories",
        description="The session's agent can be granted tool access to more than one working\ndirectory. The directories are treated as equal peers except where the\nagent advertises a protected primary-slot option (some backends pin or\nreplace their first directory as a process root).\n\nWhen absent, clients MUST NOT mutate a session's or chat's working-directory\nset and MUST NOT set more than one entry in\n{@link CreateSessionParams.workingDirectories}.",
    )


class AgentInfo(BaseModel):
    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    provider: str = Field(description="Agent provider ID (e.g. `'copilot'`)")
    display_name: str = Field(alias="displayName", description="Human-readable name")
    description: str = Field(description="Description string")
    models: list[SessionModelInfo] = Field(description="Available models for this agent")
    protected_resources: list[ProtectedResourceMetadata] | None = Field(
        default=None,
        alias="protectedResources",
        description="Protected resources this agent requires authentication for.\n\nEach entry describes an OAuth 2.0 protected resource using\n[RFC 9728](https://datatracker.ietf.org/doc/html/rfc9728) semantics.\nClients should obtain tokens from the declared `authorization_servers`\nand push them via the `authenticate` command before creating sessions\nwith this agent.",
    )
    customizations: list[Customization] | None = Field(
        default=None,
        description="Customizations associated with this agent.\n\nEither container customizations —\n{@link PluginCustomization | `PluginCustomization`} entries the agent\nbundles, plus {@link DirectoryCustomization | `DirectoryCustomization`}\nentries it watches in any workspace it's used with — or top-level\n{@link McpServerCustomization | `McpServerCustomization`} entries\nthe agent host declares directly. When a session is created with\nthis agent, these entries are augmented (e.g. directory URIs are\nresolved against the workspace, children are parsed) and propagated\ninto the session's `customizations` list.",
    )
    capabilities: AgentCapabilities | None = Field(
        default=None,
        description="Static capabilities the agent advertises about itself. Clients use these\nto gate features (multi-chat, fork) instead of switching on the provider\nid.",
    )


class RootAgentsChangedAction(BaseModel):
    """Fired when available agent backends or their models change."""

    type: Literal["root/agentsChanged"] = "root/agentsChanged"
    agents: list[AgentInfo] = Field(description="Updated agent list")


class RootActiveSessionsChangedAction(BaseModel):
    """Fired when the number of active sessions changes."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["root/activeSessionsChanged"] = "root/activeSessionsChanged"
    active_sessions: float = Field(
        alias="activeSessions", description="Current count of active sessions"
    )


class TerminalClientClaim(BaseModel):
    """A terminal claimed by a connected client."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    kind: Literal["client"] = Field(default="client", description="Discriminant")
    client_id: str = Field(alias="clientId", description="The `clientId` of the claiming client")


class TerminalSessionClaim(BaseModel):
    """A terminal claimed by a session, optionally scoped to a specific turn or tool call."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    kind: Literal["session"] = Field(default="session", description="Discriminant")
    session: URI = Field(description="Session URI that claimed the terminal")
    chat: URI = Field(description="Chat URI that claimed the terminal.")
    turn_id: str | None = Field(
        default=None, alias="turnId", description="Optional turn identifier within the chat."
    )
    tool_call_id: str | None = Field(
        default=None,
        alias="toolCallId",
        description="Optional tool call identifier within the turn",
    )


type TerminalClaim = Annotated[
    TerminalClientClaim | TerminalSessionClaim, Field(discriminator="kind")
]
"""Describes who currently holds a terminal. A terminal may be claimed by
either a connected client or a session (e.g. during a tool call)."""


class TerminalRunningLifecycleState(BaseModel):
    """A terminal process that is still running."""

    status: Literal["running"] = "running"


class TerminalExitedLifecycleState(BaseModel):
    """A terminal process that has exited."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    status: Literal["exited"] = "exited"
    exit_code: float | None = Field(
        default=None,
        alias="exitCode",
        description="Process exit code, if the runtime reported one.",
    )


type TerminalLifecycleState = Annotated[
    TerminalRunningLifecycleState | TerminalExitedLifecycleState, Field(discriminator="status")
]
"""Current lifecycle of a terminal process."""


class TerminalInfo(BaseModel):
    """Lightweight terminal metadata exposed on the root state."""

    resource: URI = Field(description="Terminal URI (subscribable for full terminal state)")
    title: str = Field(description="Human-readable terminal title")
    claim: TerminalClaim = Field(description="Who currently holds this terminal")
    lifecycle: TerminalLifecycleState = Field(description="Current terminal process lifecycle.")


class RootTerminalsChangedAction(BaseModel):
    """Fired when the list of known terminals changes.

    Full-replacement semantics: the `terminals` array replaces the previous
    `terminals` entirely."""

    type: Literal["root/terminalsChanged"] = "root/terminalsChanged"
    terminals: list[TerminalInfo] = Field(description="Updated terminal list (full replacement)")


class RootConfigChangedAction(BaseModel):
    """Fired when agent-host configuration values change.

    By default, the reducer merges the new values into `state.config.values`.
    Set `replace` to `true` to replace all values instead of merging."""

    type: Literal["root/configChanged"] = "root/configChanged"
    config: dict[str, Any] = Field(description="Updated config values")
    replace: bool | None = Field(
        default=None, description="When `true`, replaces all config values instead of merging"
    )


class SessionReadyAction(BaseModel):
    """Session backend initialized successfully."""

    type: Literal["session/ready"] = "session/ready"


class SessionCreationFailedAction(BaseModel):
    """Session backend failed to initialize."""

    type: Literal["session/creationFailed"] = "session/creationFailed"
    error: ErrorInfo = Field(description="Error details")


type SessionStatus = Annotated[int, Field(ge=0, le=4294967295)]
"""Bitset of summary-level session status flags.

Use bitwise checks instead of equality for non-terminal activity. For example,
`status & SessionStatus.InProgress` matches both ordinary in-progress turns
and turns that are paused waiting for input.

Known flags:

- `Idle` (1): Session is idle — no turn is active.
- `Error` (2): Session ended with an error.
- `InProgress` (8): A turn is actively streaming.
- `InputNeeded` (24): A turn is in progress but blocked waiting for user input or tool confirmation.
- `IsRead` (32): The client has viewed this session since its last modification.
- `IsArchived` (64): The session has been archived by the client."""


class ChangesSummary(BaseModel):
    """Aggregate counts describing the file changes associated with a session or
    chat.

    All fields are optional so servers can populate only the metrics they
    cheaply have available."""

    additions: float | None = Field(
        default=None, description="Total number of inserted lines across all changed files."
    )
    deletions: float | None = Field(
        default=None, description="Total number of deleted lines across all changed files."
    )
    files: float | None = Field(default=None, description="Number of files that have changes.")


class ChatOriginUser(BaseModel):
    kind: Literal["user"] = "user"


class ChatOriginFork(BaseModel):
    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    kind: Literal["fork"] = "fork"
    chat: URI
    turn_id: str = Field(alias="turnId")


class SideChatSelection(BaseModel):
    """Immutable selected-text snapshot captured when a side chat is created.

    The host records this exact text when it accepts `createChat`; later changes
    to the source chat do not alter it."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    text: str = Field(
        description="Exact selected-text snapshot captured at `createChat` acceptance.\n\nMUST be non-empty.",
    )
    response_part_id: str | None = Field(
        default=None,
        alias="responsePartId",
        description="Optional provenance for the response part that contained {@link text} when\nthe host took the snapshot.\n\nAdvisory only: this is not a live range or offset and MUST NOT be used to\nrecompute `text`.",
    )


class ChatOriginSideChat(BaseModel):
    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    kind: Literal["sideChat"] = "sideChat"
    chat: URI
    turn_id: str = Field(alias="turnId")
    selection: SideChatSelection | None = None


class ChatOriginTool(BaseModel):
    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    kind: Literal["tool"] = "tool"
    chat: URI
    tool_call_id: str = Field(alias="toolCallId")


type ChatOrigin = Annotated[
    ChatOriginUser | ChatOriginFork | ChatOriginSideChat | ChatOriginTool,
    Field(discriminator="kind"),
]
"""How a chat came into existence. Clients MAY use it to render creation
provenance (fork markers and "spawned by tool" badges). Any host-internal
hierarchy used to move a complete chat subtree is not exposed by AHP.

Fork and side-chat origins both carry a stable top-level `turnId` alongside
their discriminated `kind` value instead of snapshotting whether that turn
was active or historical at creation time. Consumers resolve the identifier
against the
source chat's current `activeTurn` or retained `turns` as needed.

When a host accepts side-chat creation from the source chat's current active
turn, it snapshots the retained history plus that turn's current user
message and any partial assistant response already available. Later
source-turn deltas do not retroactively change the created side chat's
starting context, and once the source turn completes it is still referenced
by the same `turnId`. Side-chat origins MAY also retain an immutable
{@link SideChatSelection | selected-text snapshot} captured at acceptance
time; any `responsePartId` there is provenance only, not a range.

The `tool` variant records a tool-spawned worker from the worker's side: its
`chat`/`toolCallId` identify the spawning tool call in the parent chat. This
is the canonical record of the spawn relationship. The same edge is surfaced
from the parent's side by {@link ToolResultSubagentContent}, whose `resource`
is this chat's URI; hosts MUST keep the two consistent."""

type ChatInteractivity = Literal["full", "read-only", "hidden"]
"""How a user can interact with a chat.

- `Full` — user can send messages and watch (default when absent)
- `ReadOnly` — user can watch but not send messages (e.g. agent team workers)
- `Hidden` — internal worker not shown in UI at all

Supports the agent-team pattern where a lead chat is fully interactive and
worker chats are read-only (visible for observability) or hidden (internal
implementation detail). The harness sets this based on the chat's role;
the UI uses it to show appropriate controls."""


class ChatSummary(BaseModel):
    """Lightweight catalog entry for a chat, carried in
    {@link SessionState.chats | `SessionState.chats`}. The full conversation
    lives in {@link ChatState}, which inlines (denormalizes) every field below."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    resource: URI = Field(description="Chat URI")
    title: str = Field(description="Chat title")
    status: SessionStatus = Field(description="Current chat status (reuses SessionStatus shape)")
    activity: str | None = Field(
        default=None, description="Human-readable description of what the chat is currently doing"
    )
    modified_at: str = Field(
        alias="modifiedAt",
        description='Last modification timestamp (ISO 8601, e.g. `"2025-03-10T18:42:03.123Z"`)',
    )
    changes: ChangesSummary | None = Field(
        default=None,
        description="Aggregate summary of file changes associated with this chat. Servers may\npopulate this to give clients a quick at-a-glance view of the chat's\nfootprint without requiring the client to subscribe to a changeset.",
    )
    origin: ChatOrigin | None = Field(default=None, description="How this chat came into existence")
    movable: bool | None = Field(
        default=None,
        description="Whether this chat is structurally eligible to be the source of\n`moveChat`. Absence means `false`.\n\nSee {@link ChatState.movable} for the full semantics.",
    )
    interactivity: ChatInteractivity | None = Field(
        default=None,
        description="How the user can interact with this chat. See {@link ChatInteractivity}.\n\nSupports agent-team patterns where worker chats are read-only or hidden.\nAbsence defaults to {@link ChatInteractivity.Full} for backward\ncompatibility.",
    )
    provider: str | None = Field(
        default=None,
        description="Agent provider ID backing this chat. See {@link ChatState.provider}.\n\nStability: 1.0 - Early development.",
    )
    working_directories: list[URI] | None = Field(
        default=None,
        alias="workingDirectories",
        description="The subset of the session's working directories this chat uses.\nSee {@link ChatState.workingDirectories} for the full semantics.",
    )


class SessionChatAddedAction(BaseModel):
    """A chat was added to this session's catalog. Upsert semantics: if a chat
    with the same `summary.resource` already exists, the existing entry is
    replaced.

    Mirrors the root-channel `root/sessionAdded` notification."""

    type: Literal["session/chatAdded"] = "session/chatAdded"
    summary: ChatSummary = Field(
        description="The full summary of the newly added (or upserted) chat."
    )


class SessionChatRemovedAction(BaseModel):
    """A chat was removed from this session's catalog. No-op when no entry matches.

    Mirrors the root-channel `root/sessionRemoved` notification."""

    type: Literal["session/chatRemoved"] = "session/chatRemoved"
    chat: URI = Field(description="The URI of the chat to remove.")


class SessionChatUpdatedActionChanges(BaseModel):
    """Mutable summary fields that changed; omitted fields are unchanged.

    `resource` is an identity field and never changes. `provider` is reported
    relative to the owning session and changes only when the chat moves to
    another session, which republishes the whole summary through
    `session/chatAdded`. Senders MUST omit both fields here; receivers SHOULD
    ignore them if present."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    resource: URI | None = Field(default=None, description="Chat URI")
    title: str | None = Field(default=None, description="Chat title")
    status: SessionStatus | None = Field(
        default=None, description="Current chat status (reuses SessionStatus shape)"
    )
    activity: str | None = Field(
        default=None, description="Human-readable description of what the chat is currently doing"
    )
    modified_at: str | None = Field(
        default=None,
        alias="modifiedAt",
        description='Last modification timestamp (ISO 8601, e.g. `"2025-03-10T18:42:03.123Z"`)',
    )
    changes: ChangesSummary | None = Field(
        default=None,
        description="Aggregate summary of file changes associated with this chat. Servers may\npopulate this to give clients a quick at-a-glance view of the chat's\nfootprint without requiring the client to subscribe to a changeset.",
    )
    origin: ChatOrigin | None = Field(default=None, description="How this chat came into existence")
    movable: bool | None = Field(
        default=None,
        description="Whether this chat is structurally eligible to be the source of\n`moveChat`. Absence means `false`.\n\nSee {@link ChatState.movable} for the full semantics.",
    )
    interactivity: ChatInteractivity | None = Field(
        default=None,
        description="How the user can interact with this chat. See {@link ChatInteractivity}.\n\nSupports agent-team patterns where worker chats are read-only or hidden.\nAbsence defaults to {@link ChatInteractivity.Full} for backward\ncompatibility.",
    )
    provider: str | None = Field(
        default=None,
        description="Agent provider ID backing this chat. See {@link ChatState.provider}.\n\nStability: 1.0 - Early development.",
    )
    working_directories: list[URI] | None = Field(
        default=None,
        alias="workingDirectories",
        description="The subset of the session's working directories this chat uses.\nSee {@link ChatState.workingDirectories} for the full semantics.",
    )


class SessionChatUpdatedAction(BaseModel):
    """One existing chat's summary fields changed.

    Partial-update semantics: only fields present in `changes` are written;
    omitted fields are preserved. Identity fields (`resource`) MUST NOT be
    carried in `changes`. No-op when no entry with `chat` exists — clients
    SHOULD then wait for a {@link SessionChatAddedAction | `session/chatAdded`}.

    Mirrors the root-channel `root/sessionSummaryChanged` notification.
    When `changes.status` changes, the host MUST project that exact value into
    the matching `SessionChatSummary.status` field and publish
    the updated compact chat catalog through `root/sessionSummaryChanged`."""

    type: Literal["session/chatUpdated"] = "session/chatUpdated"
    chat: URI = Field(description="The URI of the chat whose summary changed.")
    changes: SessionChatUpdatedActionChanges = Field(
        description="Mutable summary fields that changed; omitted fields are unchanged.\n\n`resource` is an identity field and never changes. `provider` is reported\nrelative to the owning session and changes only when the chat moves to\nanother session, which republishes the whole summary through\n`session/chatAdded`. Senders MUST omit both fields here; receivers SHOULD\nignore them if present.",
    )


class SessionChatsReorderedAction(BaseModel):
    """The owning session's authoritative chat catalog order changed.

    Host-emitted convergence signal; it never originates from a client
    dispatch. `chats` is the complete resulting order and MUST contain every
    chat currently in the session exactly once. Reducers replace the catalog
    order while preserving each matching summary. Invalid or incomplete orders
    are ignored."""

    type: Literal["session/chatsReordered"] = "session/chatsReordered"
    chats: list[URI] = Field(description="Every chat URI in authoritative catalog order.")


class SessionDefaultChatChangedAction(BaseModel):
    """The default chat input-routing hint for this session changed."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["session/defaultChatChanged"] = "session/defaultChatChanged"
    default_chat: URI | None = Field(
        default=None,
        alias="defaultChat",
        description="New default chat URI, or `undefined` to clear the hint.",
    )


class SessionTitleChangedAction(BaseModel):
    """Session title updated. Fired by the server when the title is auto-generated
    from conversation, or dispatched by a client to rename a session."""

    type: Literal["session/titleChanged"] = "session/titleChanged"
    title: str = Field(description="New title")


class ToolDefinitionInputSchema(BaseModel):
    """JSON Schema defining the expected input parameters.

    Optional because client-provided tools may not have formal schemas.
    Mirrors MCP `Tool.inputSchema`."""

    type: Literal["object"] = "object"
    properties: dict[str, dict[str, Any]] | None = None
    required: list[str] | None = None


class ToolDefinitionOutputSchema(BaseModel):
    """JSON Schema defining the structure of the tool's output.

    Mirrors MCP `Tool.outputSchema`."""

    type: Literal["object"] = "object"
    properties: dict[str, dict[str, Any]] | None = None
    required: list[str] | None = None


class ToolAnnotations(BaseModel):
    """Behavioral hints about a tool. All properties are advisory and not
    guaranteed to faithfully describe tool behavior.

    Mirrors MCP `ToolAnnotations` from the Model Context Protocol specification."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    title: str | None = Field(default=None, description="Alternate human-readable title")
    read_only_hint: bool | None = Field(
        default=None,
        alias="readOnlyHint",
        description="Tool does not modify its environment (default: false)",
    )
    destructive_hint: bool | None = Field(
        default=None,
        alias="destructiveHint",
        description="Tool may perform destructive updates (default: true)",
    )
    idempotent_hint: bool | None = Field(
        default=None,
        alias="idempotentHint",
        description="Repeated calls with the same arguments have no additional effect (default: false)",
    )
    open_world_hint: bool | None = Field(
        default=None,
        alias="openWorldHint",
        description="Tool may interact with external entities (default: true)",
    )


class ToolDefinition(BaseModel):
    """Describes a tool available in a session, provided by either the server or the active client."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    name: str = Field(description="Unique tool identifier")
    title: str | None = Field(default=None, description="Human-readable display name")
    description: str | None = Field(default=None, description="Description of what the tool does")
    input_schema: ToolDefinitionInputSchema | None = Field(
        default=None,
        alias="inputSchema",
        description="JSON Schema defining the expected input parameters.\n\nOptional because client-provided tools may not have formal schemas.\nMirrors MCP `Tool.inputSchema`.",
    )
    output_schema: ToolDefinitionOutputSchema | None = Field(
        default=None,
        alias="outputSchema",
        description="JSON Schema defining the structure of the tool's output.\n\nMirrors MCP `Tool.outputSchema`.",
    )
    annotations: ToolAnnotations | None = Field(
        default=None, description="Behavioral hints about the tool. All properties are advisory."
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata.\n\nMirrors the MCP `_meta` convention.",
    )


class SessionServerToolsChangedAction(BaseModel):
    """Server tools for this session have changed.

    Full-replacement semantics: the `tools` array replaces the previous `serverTools` entirely."""

    type: Literal["session/serverToolsChanged"] = "session/serverToolsChanged"
    tools: list[ToolDefinition] = Field(description="Updated server tools list (full replacement)")


class ClientPluginCustomization(BaseModel):
    """A {@link PluginCustomization} as published by a client. Extends the
    server-facing shape with an opaque `nonce` so the host can detect when
    the client's view of a plugin has changed and re-parse only as needed.

    Clients SHOULD include a `nonce`. Server-side fields like
    {@link ContainerCustomizationBase.children | `children`} and
    {@link ContainerCustomizationBase.load | `load`} are typically left
    absent on publication and populated by the host when the resolved
    plugin appears in {@link SessionState.customizations}."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Session-unique opaque identifier. Used by every action that targets a\nspecific customization. Minted by whoever publishes the customization\n(typically the agent host).",
    )
    uri: URI = Field(
        description="Source URI for this customization. A plugin URL, a file URI, or a\ndirectory URI.\n\nFor declarations that live inside a larger file — e.g. an MCP\nserver declared inline in a `plugins.json` manifest — `uri` points\nto the containing file and {@link CustomizationBase.range | `range`}\nnarrows it to the declaration's span.",
    )
    name: str = Field(description="Human-readable name.")
    icons: list[Icon] | None = Field(default=None, description="Icons for UI display.")
    range: TextRange | None = Field(
        default=None,
        description="Optional span within {@link CustomizationBase.uri | `uri`} when this\ncustomization is a subset of a larger file (for example, one entry\nin an inline `mcpServers` block of a `plugins.json` manifest).\nAbsent when the customization covers the whole resource.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this customization.\n\nMirrors the MCP `_meta` convention. Optional and opaque to the\nprotocol; producers and consumers agree on its contents\nout-of-band.",
    )
    client_id: str | None = Field(
        default=None,
        alias="clientId",
        description="`clientId` of the client that contributed this container. Absent for\nserver-originated entries.",
    )
    load: CustomizationLoadState | None = Field(
        default=None,
        description="Host-reported load state. Absent means the host has not yet reported\na load state for this container.",
    )
    children: list[ChildCustomization] | None = Field(
        default=None,
        description="Children discovered inside this container.\n\nAbsent means the host has not parsed this container yet. An empty\narray means the host parsed the container and it contributes\nnothing.",
    )
    type: Literal["plugin"] = "plugin"
    enablement: list[CustomizationEnablement] | None = Field(
        default=None,
        description="Explicit enablement decisions. See {@link McpServerCustomization.enablement}.",
    )
    version: str | None = Field(
        default=None,
        description='Version of the plugin, sourced from the\n[Open Plugins](https://open-plugins.com/) manifest\'s optional\n`version` field (semver, e.g. `"1.2.0"`). Absent when the manifest\ndeclares no version — the field is optional there — or the source\nhas no version concept. Provenance / display only: the host neither\nparses nor enforces it.',
    )
    nonce: str | None = Field(
        default=None, description="Opaque version token used by the host to detect changes."
    )
    child_enablement: dict[str, list[CustomizationEnablement]] | None = Field(
        default=None,
        alias="childEnablement",
        description="Explicit enablement decisions for children this plugin contributes,\nkeyed by child name (for MCP servers, the server name as it appears in\nthe bundled `.mcp.json`).\n\nBundled children are discovered by the host rather than published by the\nclient, so the client cannot attach `enablement` to them directly. This\ncarries the client's global decision for each one; the host applies it\nunder the child's durable key.",
    )


class SessionActiveClient(BaseModel):
    """A client currently providing tools and interactive capabilities to a session.

    A session MAY have several active clients at once; entries in
    {@link SessionState.activeClients} are keyed by `clientId`. The server SHOULD
    automatically remove an active client when that client disconnects."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    client_id: str = Field(
        alias="clientId", description="Client identifier (matches `clientId` from `initialize`)"
    )
    display_name: str | None = Field(
        default=None,
        alias="displayName",
        description='Human-readable client name (e.g. `"VS Code"`)',
    )
    tools: list[ToolDefinition] = Field(description="Tools this client provides to the session")
    customizations: list[ClientPluginCustomization] | None = Field(
        default=None,
        description="Plugin customizations this client contributes to the session.\n\nClients publish in [Open Plugins](https://open-plugins.com/) format\n— i.e. always container-shaped plugins. They MAY synthesize virtual\nplugins in memory and rely on the host to expand them into concrete\nchildren inside {@link SessionState.customizations}.",
    )


class SessionActiveClientSetAction(BaseModel):
    """An active client for this session was added or updated.

    Upsert semantics keyed by {@link SessionActiveClient.clientId | `clientId`}:
    a client dispatches this action with its own `SessionActiveClient` to join
    the session's active clients or refresh its entry, replacing any existing
    entry that has the same `clientId`. Multiple clients may be active at once.
    This is also how a client updates its published tools or customizations —
    re-dispatch with the full, updated entry. Use
    {@link SessionActiveClientRemovedAction | `session/activeClientRemoved`} to
    leave. The server SHOULD automatically dispatch that removal when an active
    client disconnects."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["session/activeClientSet"] = "session/activeClientSet"
    active_client: SessionActiveClient = Field(
        alias="activeClient",
        description="The active client to add or update, matched by `clientId`.",
    )


class SessionActiveClientRemovedAction(BaseModel):
    """An active client was removed from this session.

    Removes the entry for the client identified by `clientId` from
    {@link SessionState.activeClients}; a no-op when no entry matches.

    The host SHOULD dispatch this automatically when a client stops participating
    in the session — for example when it unsubscribes from the session channel,
    when it disconnects and does not reconnect within a host-defined grace
    period, or when a `reconnect` command's `subscriptions` omit a session the
    client was still active in. When removing a client, the host SHOULD also
    cancel that client's in-flight tool calls — those whose tool call state
    carries a client `ToolCallContributor` with the matching `clientId` — by
    dispatching `chat/toolCallComplete` with `result.success = false`. (There is
    no per-tool-call server cancel; a failed completion is the cancellation
    mechanism, and the call ends in `completed` status with a failed result.)"""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["session/activeClientRemoved"] = "session/activeClientRemoved"
    client_id: str = Field(
        alias="clientId", description="The `clientId` of the active client to remove."
    )


class SessionWorkingDirectorySetAction(BaseModel):
    """A working directory was added to the session's
    {@link SessionState.workingDirectories} set.

    Membership semantics keyed by the directory URI: the reducer appends
    `directory` when the set does not already contain it (creating the set if
    absent) and is a no-op when it is already present. Only valid when the agent
    advertises {@link AgentCapabilities.multipleWorkingDirectories}."""

    type: Literal["session/workingDirectorySet"] = "session/workingDirectorySet"
    directory: URI = Field(
        description="The working directory to grant the session's agent tool access to."
    )


class SessionWorkingDirectoryRemovedAction(BaseModel):
    """A working directory was removed from the session's
    {@link SessionState.workingDirectories} set.

    Removes `directory` from the set; a no-op when it is not present. There is no
    atomic backend "remove one" primitive — a host reconfigures its agent to the
    reduced set — so this action is safe to model as idempotent. A host MAY
    decline to apply the removal (e.g. an immutable primary directory, see
    {@link MultipleWorkingDirectoriesCapability.immutablePrimary}); it then leaves
    the set unchanged. When the agent advertises
    {@link MultipleWorkingDirectoriesCapability.primaryReplacement}, clients MUST
    NOT use this generic membership action to remove index `0`; the host MUST
    reject such a removal, leaving the protected slot intact."""

    type: Literal["session/workingDirectoryRemoved"] = "session/workingDirectoryRemoved"
    directory: URI = Field(
        description="The working directory to revoke the session's agent tool access to."
    )


class SessionWorkingDirectoryReplacedAction(BaseModel):
    """Atomically replaces one of the session's working directories.

    This is a targeted compare-and-swap: the reducer is a no-op when
    {@link SessionState.workingDirectories} does not contain `directory`.
    Otherwise it replaces that entry with `replacement` and deduplicates the
    result, preserving every other directory's relative order. When
    `replacement` occurs after the target, it moves to the target's position;
    for example, `[A, B, C]` with `B → C` becomes `[A, C]`. When it occurs
    before the target, it retains its earlier position and the target is removed;
    `[A, B, C]` with `C → A` becomes `[A, B]`.

    Only valid when the agent advertises
    {@link AgentCapabilities.multipleWorkingDirectories}. Replacing index `0`
    additionally requires
    {@link MultipleWorkingDirectoriesCapability.primaryReplacement}; clients
    MUST NOT target an immutable primary. The host MUST validate and apply its
    backend side effect before broadcasting an accepted action, or reject it."""

    type: Literal["session/workingDirectoryReplaced"] = "session/workingDirectoryReplaced"
    directory: URI = Field(description="URI of the existing entry to replace.")
    replacement: URI = Field(description="URI to place in the replaced entry's position.")


class ChatInputTextQuestion(BaseModel):
    """Text question within a chat input request."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(description="Stable question identifier used as the key in `answers`")
    title: str | None = Field(default=None, description="Short display title")
    message: str = Field(description="Prompt shown to the user")
    required: bool | None = Field(
        default=None, description="Whether the user must answer this question to accept the request"
    )
    kind: Literal["text"] = "text"
    format: str | None = Field(
        default=None,
        description="Format hint for text questions, such as `email`, `uri`, `date`, or `date-time`",
    )
    min: float | None = Field(default=None, description="Minimum string length")
    max: float | None = Field(default=None, description="Maximum string length")
    default_value: str | None = Field(
        default=None, alias="defaultValue", description="Default text"
    )


class ChatInputNumberQuestion(BaseModel):
    """Numeric question within a chat input request."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(description="Stable question identifier used as the key in `answers`")
    title: str | None = Field(default=None, description="Short display title")
    message: str = Field(description="Prompt shown to the user")
    required: bool | None = Field(
        default=None, description="Whether the user must answer this question to accept the request"
    )
    kind: Literal["number", "integer"]
    min: float | None = Field(default=None, description="Minimum value")
    max: float | None = Field(default=None, description="Maximum value")
    default_value: float | None = Field(
        default=None, alias="defaultValue", description="Default numeric value"
    )


class ChatInputBooleanQuestion(BaseModel):
    """Boolean question within a chat input request."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(description="Stable question identifier used as the key in `answers`")
    title: str | None = Field(default=None, description="Short display title")
    message: str = Field(description="Prompt shown to the user")
    required: bool | None = Field(
        default=None, description="Whether the user must answer this question to accept the request"
    )
    kind: Literal["boolean"] = "boolean"
    default_value: bool | None = Field(
        default=None, alias="defaultValue", description="Default boolean value"
    )


class ChatInputOption(BaseModel):
    """A choice in a select-style question."""

    id: str = Field(
        description="Stable option identifier; for MCP enum values this is the enum string"
    )
    label: str = Field(description="Display label")
    description: str | None = Field(default=None, description="Optional secondary text")
    recommended: bool | None = Field(
        default=None, description="Whether this option is the recommended/default choice"
    )


class ChatInputSingleSelectQuestion(BaseModel):
    """Single-select question within a chat input request."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(description="Stable question identifier used as the key in `answers`")
    title: str | None = Field(default=None, description="Short display title")
    message: str = Field(description="Prompt shown to the user")
    required: bool | None = Field(
        default=None, description="Whether the user must answer this question to accept the request"
    )
    kind: Literal["single-select"] = "single-select"
    options: list[ChatInputOption] = Field(description="Options the user may select from")
    allow_freeform_input: bool | None = Field(
        default=None,
        alias="allowFreeformInput",
        description="Whether the user may enter text instead of selecting an option",
    )


class ChatInputMultiSelectQuestion(BaseModel):
    """Multi-select question within a chat input request."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(description="Stable question identifier used as the key in `answers`")
    title: str | None = Field(default=None, description="Short display title")
    message: str = Field(description="Prompt shown to the user")
    required: bool | None = Field(
        default=None, description="Whether the user must answer this question to accept the request"
    )
    kind: Literal["multi-select"] = "multi-select"
    options: list[ChatInputOption] = Field(description="Options the user may select from")
    allow_freeform_input: bool | None = Field(
        default=None,
        alias="allowFreeformInput",
        description="Whether the user may enter text in addition to selecting options",
    )
    min: float | None = Field(default=None, description="Minimum selected item count")
    max: float | None = Field(default=None, description="Maximum selected item count")


type ChatInputQuestion = Annotated[
    ChatInputTextQuestion
    | ChatInputNumberQuestion
    | ChatInputBooleanQuestion
    | ChatInputSingleSelectQuestion
    | ChatInputMultiSelectQuestion,
    Field(discriminator="kind"),
]
"""One question within a chat input request."""


class ChatInputTextAnswerValue(BaseModel):
    """Value captured for one answer."""

    kind: Literal["text"] = "text"
    value: str


class ChatInputNumberAnswerValue(BaseModel):
    kind: Literal["number"] = "number"
    value: float


class ChatInputBooleanAnswerValue(BaseModel):
    kind: Literal["boolean"] = "boolean"
    value: bool


class ChatInputSelectedAnswerValue(BaseModel):
    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    kind: Literal["selected"] = "selected"
    value: str
    freeform_values: list[str] | None = Field(
        default=None,
        alias="freeformValues",
        description="Free-form text entered instead of selecting an option",
    )


class ChatInputSelectedManyAnswerValue(BaseModel):
    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    kind: Literal["selected-many"] = "selected-many"
    value: list[str]
    freeform_values: list[str] | None = Field(
        default=None,
        alias="freeformValues",
        description="Free-form text entered in addition to selected options",
    )


type ChatInputAnswerValue = Annotated[
    ChatInputTextAnswerValue
    | ChatInputNumberAnswerValue
    | ChatInputBooleanAnswerValue
    | ChatInputSelectedAnswerValue
    | ChatInputSelectedManyAnswerValue,
    Field(discriminator="kind"),
]


class ChatInputAnswered(BaseModel):
    state: Literal["draft", "submitted"] = Field(description="Answer state")
    value: ChatInputAnswerValue = Field(description="Answer value")


class ChatInputSkipped(BaseModel):
    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    state: Literal["skipped"] = Field(default="skipped", description="Answer state")
    freeform_values: list[str] | None = Field(
        default=None,
        alias="freeformValues",
        description="Free-form reason or value captured while skipping, if any",
    )


type ChatInputAnswer = Annotated[ChatInputAnswered | ChatInputSkipped, Field(discriminator="state")]
"""Draft, submitted, or skipped answer for one question."""


class ChatInputRequest(BaseModel):
    """The request payload carried by an {@link InputRequestResponsePart}.

    The server creates or replaces the containing response part with
    `chat/inputRequested`. Clients sync drafts with `chat/inputAnswerChanged`
    and submit responses with `chat/inputCompleted`."""

    id: str = Field(description="Stable request identifier")
    message: str | None = Field(
        default=None, description="Display message for the request as a whole"
    )
    url: URI | None = Field(
        default=None, description="URL the user should review or open, for URL-style elicitations"
    )
    questions: list[ChatInputQuestion] | None = Field(
        default=None, description="Ordered questions to ask the user"
    )
    answers: dict[str, ChatInputAnswer] | None = Field(
        default=None, description="Current draft or submitted answers, keyed by question ID"
    )


class SessionChatInputRequest(BaseModel):
    """A user-input elicitation surfaced at the session level, mirroring the request
    from an unresolved {@link InputRequestResponsePart} in the owning chat.

    Respond by dispatching `chat/inputCompleted` (or syncing drafts with
    `chat/inputAnswerChanged`) to {@link SessionInputRequestBase.chat | `chat`},
    keyed by {@link ChatInputRequest.id | `request.id`}."""

    id: str = Field(
        description="Stable key for this entry, unique within the session's\n{@link SessionState.inputNeeded} list. The host derives it however it likes\n(for example from the chat URI plus the underlying request or tool-call\nid); consumers MUST treat it as opaque. It is the key for the\n`session/inputNeededSet` / `session/inputNeededRemoved` upsert convention.",
    )
    chat: URI = Field(
        description="The chat the underlying request lives in. This is the channel a client\ndispatches its response to — it does not need to have subscribed to that\nchat first.",
    )
    kind: Literal["chatInput"] = "chatInput"
    request: ChatInputRequest = Field(description="The mirrored chat input request.")


class ToolCallClientContributor(BaseModel):
    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    kind: Literal["client"] = "client"
    client_id: str = Field(
        alias="clientId",
        description="If this tool is provided by a client, the `clientId` of the owning client.\nAbsent for server-side tools.\n\nWhen set, the identified client is responsible for executing the tool and\ndispatching `chat/toolCallComplete` with the result.",
    )


class ToolCallMcpContributor(BaseModel):
    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    kind: Literal["mcp"] = "mcp"
    customization_id: str = Field(
        alias="customizationId",
        description="Customization ID of the corresponding MCP server in {@link SessionState.customizations}.",
    )


type ToolCallContributor = Annotated[
    ToolCallClientContributor | ToolCallMcpContributor, Field(discriminator="kind")
]


class StringOrMarkdownVariant2(BaseModel):
    markdown: str


type StringOrMarkdown = str | StringOrMarkdownVariant2
"""A string that may optionally be rendered as Markdown.

- A plain `string` is rendered as-is (no Markdown processing).
- An object with `{ markdown: string }` is rendered with Markdown formatting."""


class ContentRef(BaseModel):
    """A reference to large content stored outside the state tree."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    uri: URI = Field(description="Content URI")
    size_hint: float | None = Field(
        default=None, alias="sizeHint", description="Approximate size in bytes"
    )
    content_type: str | None = Field(
        default=None, alias="contentType", description="Content MIME type"
    )
    nonce: str | None = Field(default=None, description="Content nonce")


type ToolInput = str | ContentRef
"""Tool input represented inline or by reference."""

type ToolCallRiskAssessmentKind = Literal["judge"]
"""Identifies a model judge as the source of a confirmation requirement."""


class ToolCallRiskAssessmentLoadingState(BaseModel):
    """The model judge is still evaluating the tool call."""

    kind: ToolCallRiskAssessmentKind = "judge"
    status: Literal["loading"] = "loading"


class ToolCallRiskAssessmentCompleteState(BaseModel):
    """The model judge has completed its evaluation."""

    kind: ToolCallRiskAssessmentKind = "judge"
    status: Literal["complete"] = "complete"
    reason: StringOrMarkdown
    safety: float = Field(
        description="The judge's normalized safety score, where `0` is unsafe and `1` is safe."
    )


type ToolCallRiskAssessment = Annotated[
    ToolCallRiskAssessmentLoadingState | ToolCallRiskAssessmentCompleteState,
    Field(discriminator="status"),
]


class FileEditSide(BaseModel):
    uri: URI = Field(description="URI of the file on this side of the edit")
    content: ContentRef = Field(
        description="Reference to the file content on this side of the edit"
    )


class FileEditDiffStats(BaseModel):
    added: float | None = Field(
        default=None,
        description="Number of items added (e.g., lines for text files, cells for notebooks)",
    )
    removed: float | None = Field(
        default=None,
        description="Number of items removed (e.g., lines for text files, cells for notebooks)",
    )


class FileEdit(BaseModel):
    """Describes a file modification with before/after state and diff metadata.

    Supports creates (only `after`), deletes (only `before`), renames/moves
    (different `uri` in `before` and `after`), and edits (same `uri`, different content)."""

    before: FileEditSide | None = Field(
        default=None,
        description="The file state before the edit. Absent for file creations or for in-place file edits.",
    )
    after: FileEditSide | None = Field(
        default=None, description="The file state after the edit. Absent for file deletions."
    )
    diff: FileEditDiffStats | None = Field(
        default=None, description="Optional diff display metadata"
    )


class FileEditCollection(BaseModel):
    items: list[FileEdit]


type ConfirmationOptionKind = Literal["approve", "deny"]
"""Whether a confirmation option represents an approval or denial action."""


class ConfirmationOption(BaseModel):
    """A confirmation option that the server offers for a tool call awaiting
    approval. Allows richer choices beyond simple approve/deny — for example,
    "Approve in this Session" or "Deny with reason.\""""

    id: str = Field(
        description="Unique identifier for the option, returned in the confirmed action"
    )
    label: str = Field(description="Human-readable label displayed to the user")
    kind: ConfirmationOptionKind = Field(
        description="Whether this option represents an approval or denial"
    )
    group: float | None = Field(
        default=None,
        description="Logical group number for visual categorisation.\n\nClients SHOULD display options in the order they are defined and MAY\nuse differing group numbers to insert dividers between logical clusters\nof options.",
    )


class ToolCallPendingConfirmationState(BaseModel):
    """Parameters are complete, or a running tool requires re-confirmation
    (e.g. a mid-execution permission check)."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    tool_call_id: str = Field(alias="toolCallId", description="Unique tool call identifier")
    tool_name: str = Field(
        alias="toolName", description="Internal tool name (for debugging/logging)"
    )
    display_name: str = Field(alias="displayName", description="Human-readable tool name")
    intention: str | None = Field(
        default=None,
        description="Human-readable description of what the tool invocation intends to do",
    )
    contributor: ToolCallContributor | None = Field(
        default=None, description="Reference to the contributor of the tool being called."
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this tool call.\n\nThis MAY include a `ui` field corresponding to the MCP Apps (SEP-1865)\n`McpUiToolMeta` found in MCP tool calls, which may be used in combination\nwith the {@link contributor} to serve MCP Apps.",
    )
    invocation_message: StringOrMarkdown = Field(
        alias="invocationMessage", description="Message describing what the tool will do"
    )
    tool_input: ToolInput | None = Field(
        default=None,
        alias="toolInput",
        description="Final tool input.\n\nReferenced input is mutable until the tool call leaves\n`pending-confirmation`. When the client confirms with `editedToolInput`,\nthe host MUST replace the resource contents before echoing the accepted\nconfirmation action. Clients MUST NOT cache tool input across confirmation.",
    )
    status: Literal["pending-confirmation"] = "pending-confirmation"
    confirmation_title: StringOrMarkdown | None = Field(
        default=None,
        alias="confirmationTitle",
        description='Short title for the confirmation prompt (e.g. `"Run in terminal"`, `"Write file"`)',
    )
    risk_assessment: ToolCallRiskAssessment | None = Field(
        default=None,
        alias="riskAssessment",
        description="Risk assessment that informed the confirmation requirement.",
    )
    edits: FileEditCollection | None = Field(
        default=None,
        description="File edits that this tool call will perform, for preview before confirmation",
    )
    editable: bool | None = Field(
        default=None,
        description="Whether the agent host allows the client to edit the tool's input parameters before confirming",
    )
    options: list[ConfirmationOption] | None = Field(
        default=None,
        description="Options the server offers for this confirmation. When present, the client\nSHOULD render these instead of a plain approve/deny UI. Each option\nbelongs to a {@link ConfirmationOptionGroup} so the client can still\ncategorise the choices.",
    )


class ToolResultTextContent(BaseModel):
    """Text content in a tool result.

    Mirrors MCP `TextContent`."""

    type: Literal["text"] = "text"
    text: str = Field(description="The text content")


class ToolResultEmbeddedResourceContent(BaseModel):
    """Base64-encoded binary content embedded in a tool result.

    Mirrors MCP `EmbeddedResource` for inline binary data."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["embeddedResource"] = "embeddedResource"
    data: str = Field(description="Base64-encoded data")
    content_type: str = Field(
        alias="contentType", description='Content type (e.g. `"image/png"`, `"application/pdf"`)'
    )


class ToolResultResourceContent(BaseModel):
    """A reference to a resource stored outside the tool result.

    Wraps {@link ContentRef} for lazy-loading large results."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    uri: URI = Field(description="Content URI")
    size_hint: float | None = Field(
        default=None, alias="sizeHint", description="Approximate size in bytes"
    )
    content_type: str | None = Field(
        default=None, alias="contentType", description="Content MIME type"
    )
    nonce: str | None = Field(default=None, description="Content nonce")
    type: Literal["resource"] = "resource"


class ToolResultFileEditContent(BaseModel):
    """Describes a file modification performed by a tool."""

    before: FileEditSide | None = Field(
        default=None,
        description="The file state before the edit. Absent for file creations or for in-place file edits.",
    )
    after: FileEditSide | None = Field(
        default=None, description="The file state after the edit. Absent for file deletions."
    )
    diff: FileEditDiffStats | None = Field(
        default=None, description="Optional diff display metadata"
    )
    type: Literal["fileEdit"] = "fileEdit"


class TerminalCommandResult(BaseModel):
    """Outcome of a command run in a terminal-style tool, filled in on
    {@link ToolResultTerminalContent.result} once the command exits."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    exit_code: float | None = Field(
        default=None,
        alias="exitCode",
        description="Exit code from the completed command, if reported by the runtime",
    )
    preview: str | None = Field(
        default=None,
        description="Preview of the command's output, for clients that are not subscribed\nto the terminal or that arrive after it is disposed. When `isPty` is\n`true` the preview may contain VT sequences; when `false` it is plain\ntext.",
    )
    truncated: bool | None = Field(
        default=None, description="Whether `preview` is known to be incomplete or truncated"
    )


class ToolResultTerminalContent(BaseModel):
    """A reference to a terminal whose output is relevant to this tool result.

    Clients can subscribe to the terminal's URI to stream its output in real
    time, providing live feedback while a tool is executing. The same URI
    remains subscribable for historical results: when the referenced resource's
    lifecycle is `exited`, subscribing returns an exited {@link TerminalState}
    containing the retained terminal content. Servers may reconstruct that state
    lazily and do not need to retain a live terminal process.

    When the command exits, {@link result} is filled in on the completed
    result, retaining the outcome for clients that did not subscribe. This
    records the command's exit, not the terminal's — the terminal may keep
    running afterwards."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["terminal"] = "terminal"
    resource: URI = Field(
        description="Terminal URI (subscribable for live or retained terminal state)"
    )
    title: str = Field(description="Display title for the terminal content")
    is_pty: bool | None = Field(
        default=None,
        alias="isPty",
        description="Whether this terminal-style resource is backed by a pseudoterminal.\nWhen `false`, output is plain text and clients do not need to parse\nVT sequences.",
    )
    result: TerminalCommandResult | None = Field(
        default=None, description="Outcome of the command, present once it has exited."
    )


class ToolResultSubagentContent(BaseModel):
    """A reference, embedded in a tool result, to a worker chat spawned by the tool
    call (a sub-agent delegation), referenced by a chat URI (`ahp-chat:/...`).

    This is the spawning tool call's forward view of the worker. The worker chat
    records the same edge in reverse via its {@link ChatOrigin} (`kind: 'tool'`),
    whose `toolCallId` identifies the tool call that emitted this content."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["subagent"] = "subagent"
    resource: URI = Field(description="Worker chat URI (subscribable for full chat state)")
    title: str = Field(description="Display title for the subagent")
    agent_name: str | None = Field(
        default=None, alias="agentName", description="Internal agent name"
    )
    description: str | None = Field(
        default=None, description="Human-readable description of the subagent's task"
    )


type ToolResultContent = Annotated[
    ToolResultTextContent
    | ToolResultEmbeddedResourceContent
    | ToolResultResourceContent
    | ToolResultFileEditContent
    | ToolResultTerminalContent
    | ToolResultSubagentContent,
    Field(discriminator="type"),
]
"""Content block in a tool result.

Mirrors the content blocks in MCP `CallToolResult.content`, plus
`ToolResultResourceContent` for lazy-loading large results,
`ToolResultFileEditContent` for file edit diffs,
`ToolResultTerminalContent` for live terminal output and
command completion metadata, and
`ToolResultSubagentContent` for tool-spawned worker chats (AHP extensions)."""


class ToolCallPendingResultConfirmationStateError(BaseModel):
    """Error details if the tool failed"""

    message: str
    code: str | None = None


type ToolCallConfirmationReason = Literal["not-needed", "user-action", "setting"]
"""How a tool call was confirmed for execution.

- `NotNeeded` — No confirmation required (auto-approved)
- `UserAction` — User explicitly approved
- `Setting` — Approved by a persistent user setting"""


class ToolCallPendingResultConfirmationState(BaseModel):
    """Tool finished executing, waiting for client to approve the result."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    tool_call_id: str = Field(alias="toolCallId", description="Unique tool call identifier")
    tool_name: str = Field(
        alias="toolName", description="Internal tool name (for debugging/logging)"
    )
    display_name: str = Field(alias="displayName", description="Human-readable tool name")
    intention: str | None = Field(
        default=None,
        description="Human-readable description of what the tool invocation intends to do",
    )
    contributor: ToolCallContributor | None = Field(
        default=None, description="Reference to the contributor of the tool being called."
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this tool call.\n\nThis MAY include a `ui` field corresponding to the MCP Apps (SEP-1865)\n`McpUiToolMeta` found in MCP tool calls, which may be used in combination\nwith the {@link contributor} to serve MCP Apps.",
    )
    invocation_message: StringOrMarkdown = Field(
        alias="invocationMessage", description="Message describing what the tool will do"
    )
    tool_input: ToolInput | None = Field(
        default=None,
        alias="toolInput",
        description="Final tool input.\n\nReferenced input is mutable until the tool call leaves\n`pending-confirmation`. When the client confirms with `editedToolInput`,\nthe host MUST replace the resource contents before echoing the accepted\nconfirmation action. Clients MUST NOT cache tool input across confirmation.",
    )
    success: bool = Field(description="Whether the tool succeeded")
    past_tense_message: StringOrMarkdown = Field(
        alias="pastTenseMessage", description="Past-tense description of what the tool did"
    )
    content: list[ToolResultContent] | None = Field(
        default=None,
        description="Unstructured result content blocks.\n\nThis mirrors the `content` field of MCP `CallToolResult`.",
    )
    structured_content: dict[str, Any] | None = Field(
        default=None,
        alias="structuredContent",
        description="Optional structured result object.\n\nThis mirrors the `structuredContent` field of MCP `CallToolResult`.",
    )
    result_metadata: dict[str, Any] | None = Field(
        default=None,
        alias="resultMetadata",
        description="Optional result metadata.\n\nThis mirrors the `_meta` field of MCP `CallToolResult`.",
    )
    error: ToolCallPendingResultConfirmationStateError | None = Field(
        default=None, description="Error details if the tool failed"
    )
    confirmed: ToolCallConfirmationReason = Field(
        description="How the tool was confirmed for execution"
    )
    selected_option: ConfirmationOption | None = Field(
        default=None,
        alias="selectedOption",
        description="The confirmation option the user selected, if confirmation options were provided",
    )
    status: Literal["pending-result-confirmation"] = "pending-result-confirmation"


type ToolCallConfirmationState = Annotated[
    ToolCallPendingConfirmationState | ToolCallPendingResultConfirmationState,
    Field(discriminator="status"),
]
"""The two tool-call states that block on a client confirmation: parameter
confirmation before execution ({@link ToolCallPendingConfirmationState}) and
result confirmation after execution
({@link ToolCallPendingResultConfirmationState}).

{@link ToolCallAuthRequiredState} is intentionally **not** part of this
union: it doesn't block on a `chat/toolCallConfirmed`-style client
decision, it blocks on the client completing an OAuth flow and calling
`authenticate`. See {@link SessionToolAuthenticationRequest} for its
session-level surfacing.

Surfaced at the session level by {@link SessionToolConfirmationRequest}."""


class SessionToolConfirmationRequest(BaseModel):
    """A tool call blocked on confirmation — either parameter confirmation before
    execution or result confirmation after — surfaced at the session level.

    Respond by dispatching `chat/toolCallConfirmed` (for
    {@link ToolCallPendingConfirmationState}) or `chat/toolCallResultConfirmed`
    (for {@link ToolCallPendingResultConfirmationState}) to
    {@link SessionInputRequestBase.chat | `chat`}, keyed by `turnId` and
    `toolCall.toolCallId`."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Stable key for this entry, unique within the session's\n{@link SessionState.inputNeeded} list. The host derives it however it likes\n(for example from the chat URI plus the underlying request or tool-call\nid); consumers MUST treat it as opaque. It is the key for the\n`session/inputNeededSet` / `session/inputNeededRemoved` upsert convention.",
    )
    chat: URI = Field(
        description="The chat the underlying request lives in. This is the channel a client\ndispatches its response to — it does not need to have subscribed to that\nchat first.",
    )
    kind: Literal["toolConfirmation"] = "toolConfirmation"
    turn_id: str = Field(alias="turnId", description="The turn the tool call belongs to.")
    tool_call: ToolCallConfirmationState = Field(
        alias="toolCall", description="The tool call awaiting confirmation."
    )


class ToolCallRunningState(BaseModel):
    """Tool is actively executing."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    tool_call_id: str = Field(alias="toolCallId", description="Unique tool call identifier")
    tool_name: str = Field(
        alias="toolName", description="Internal tool name (for debugging/logging)"
    )
    display_name: str = Field(alias="displayName", description="Human-readable tool name")
    intention: str | None = Field(
        default=None,
        description="Human-readable description of what the tool invocation intends to do",
    )
    contributor: ToolCallContributor | None = Field(
        default=None, description="Reference to the contributor of the tool being called."
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this tool call.\n\nThis MAY include a `ui` field corresponding to the MCP Apps (SEP-1865)\n`McpUiToolMeta` found in MCP tool calls, which may be used in combination\nwith the {@link contributor} to serve MCP Apps.",
    )
    invocation_message: StringOrMarkdown = Field(
        alias="invocationMessage", description="Message describing what the tool will do"
    )
    tool_input: ToolInput | None = Field(
        default=None,
        alias="toolInput",
        description="Final tool input.\n\nReferenced input is mutable until the tool call leaves\n`pending-confirmation`. When the client confirms with `editedToolInput`,\nthe host MUST replace the resource contents before echoing the accepted\nconfirmation action. Clients MUST NOT cache tool input across confirmation.",
    )
    confirmed: ToolCallConfirmationReason = Field(
        description="How the tool was confirmed for execution"
    )
    selected_option: ConfirmationOption | None = Field(
        default=None,
        alias="selectedOption",
        description="The confirmation option the user selected, if confirmation options were provided",
    )
    status: Literal["running"] = "running"
    content: list[ToolResultContent] | None = Field(
        default=None,
        description="Partial content produced while the tool is still executing.\n\nFor example, a terminal content block lets clients subscribe to live\noutput before the tool completes.",
    )


class SessionToolClientExecutionRequest(BaseModel):
    """A running tool whose execution is delegated to an active client. Surfaced so
    a client that provides the tool can pick up the work without subscribing to
    the owning chat.

    The {@link toolCall} is always a {@link ToolCallRunningState} (a
    {@link ToolCallState} in `running` status) whose
    {@link ToolCallRunningState.contributor | `contributor`} is a client
    {@link ToolCallClientContributor} whose `clientId` matches the denormalized
    {@link clientId} here. Execute and report the result by dispatching
    `chat/toolCallComplete` (and optionally streaming with
    `chat/toolCallContentChanged`) to {@link SessionInputRequestBase.chat |
    `chat`}, keyed by `turnId` and `toolCall.toolCallId`.

    Unlike the other variants this does **not** raise
    {@link SessionStatus.InputNeeded}: the call has already cleared its
    confirmation gate and is merely executing elsewhere, so the session stays
    {@link SessionStatus.InProgress} while it runs."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Stable key for this entry, unique within the session's\n{@link SessionState.inputNeeded} list. The host derives it however it likes\n(for example from the chat URI plus the underlying request or tool-call\nid); consumers MUST treat it as opaque. It is the key for the\n`session/inputNeededSet` / `session/inputNeededRemoved` upsert convention.",
    )
    chat: URI = Field(
        description="The chat the underlying request lives in. This is the channel a client\ndispatches its response to — it does not need to have subscribed to that\nchat first.",
    )
    kind: Literal["toolClientExecution"] = "toolClientExecution"
    turn_id: str = Field(alias="turnId", description="The turn the tool call belongs to.")
    client_id: str = Field(
        alias="clientId",
        description="The `clientId` expected to execute the tool. Matches the `clientId` of the\ntool call's client {@link ToolCallContributor}.",
    )
    tool_call: ToolCallRunningState = Field(
        alias="toolCall",
        description="The running tool call the session wants the owning client to execute. The\nhost only ever populates this with a {@link ToolCallRunningState}.",
    )


class McpAuthRequirement(BaseModel):
    """Reusable MCP authentication challenge — the RFC 9728 discovery info a
    client needs to obtain a token and push it via the `authenticate` command.
    Deliberately carries **no token**: this describes what is being asked for,
    never the bearer token itself.

    Shared by two independent state machines that describe the same OAuth
    challenge from different vantage points:

    - {@link McpServerAuthRequiredState} — the MCP server itself cannot serve
      *any* request until the client authenticates.
    - {@link ToolCallAuthRequiredState} — a specific in-flight tool call is
      paused pending authentication (typically
      {@link McpAuthRequiredReason.InsufficientScope} step-up auth
      mid-execution). The server state and the tool-call state remain
      separate on purpose: the server saying "I need auth" and a tool
      invocation saying "I am waiting on that auth" are different facts that
      can be true independently."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    reason: McpAuthRequiredReason = Field(description="Why authentication is required.")
    oauth_client: McpOAuthClient | None = Field(
        default=None,
        alias="oauthClient",
        description="Pre-registered OAuth client to use for authorization. When present, clients\nMUST use these credentials instead of dynamic client registration.",
    )
    resource: ProtectedResourceMetadata = Field(
        description="RFC 9728 Protected Resource Metadata. The `resource` field is the\ncanonical MCP server URI per RFC 8707, used as the OAuth `resource`\nindicator. `authorization_servers` is REQUIRED by the MCP\nauthorization spec.",
    )
    required_scopes: list[str] | None = Field(
        default=None,
        alias="requiredScopes",
        description='Scopes required for the current challenge, parsed from the\n`WWW-Authenticate: Bearer scope="…"` header (or `scopes_supported`\nfallback). Authoritative for the next authorization request — clients\nMUST NOT assume any subset/superset relationship to\n`resource.scopes_supported`.',
    )
    description: str | None = Field(
        default=None,
        description="Human-readable hint, typically from the OAuth `error_description`.",
    )


class ToolCallAuthRequiredState(BaseModel):
    """A running tool call is paused because the MCP server backing it needs
    authentication — most commonly {@link McpAuthRequirement.reason |
    `insufficientScope`} step-up auth triggered by the `tools/call` request
    itself. Only ever reached from {@link ToolCallRunningState}, and normally
    returns there once authenticated: `running` → `auth-required` → `running`
    → …. A client MAY instead cancel the invocation without authenticating by
    dispatching a `chat/toolCallComplete` with a **failed** result, always
    moving straight to {@link ToolCallCompletedState} —
    `requiresResultConfirmation` is ignored on this path, so it can never
    enter {@link ToolCallPendingResultConfirmationState}. A **successful**
    result dispatched from this state is invalid and MUST be rejected/ignored
    as a no-op by the reducer, since execution never resumed after the
    challenge.

    This is the tool-call-level counterpart to
    {@link McpServerAuthRequiredState} — that state means the MCP *server*
    cannot serve any request; this one means *this specific invocation* is
    waiting on the same kind of challenge. The two are dispatched
    independently and MAY be true at the same time, or not: an
    `insufficientScope` challenge triggered by a single tool call, for
    example, need not block the whole server.

    Because the challenge is always resolved by pushing a token via the
    existing `authenticate` command, this state can only originate from a
    tool call {@link ToolCallContributorKind.MCP | contributed by an MCP
    server} — `contributor` is narrowed accordingly (unlike the optional,
    multi-kind `contributor` on other tool call states)."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    tool_call_id: str = Field(alias="toolCallId", description="Unique tool call identifier")
    tool_name: str = Field(
        alias="toolName", description="Internal tool name (for debugging/logging)"
    )
    display_name: str = Field(alias="displayName", description="Human-readable tool name")
    intention: str | None = Field(
        default=None,
        description="Human-readable description of what the tool invocation intends to do",
    )
    contributor: ToolCallMcpContributor = Field(
        description="The MCP server that contributed this tool call — always MCP, never a client tool.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this tool call.\n\nThis MAY include a `ui` field corresponding to the MCP Apps (SEP-1865)\n`McpUiToolMeta` found in MCP tool calls, which may be used in combination\nwith the {@link contributor} to serve MCP Apps.",
    )
    invocation_message: StringOrMarkdown = Field(
        alias="invocationMessage", description="Message describing what the tool will do"
    )
    tool_input: ToolInput | None = Field(
        default=None,
        alias="toolInput",
        description="Final tool input.\n\nReferenced input is mutable until the tool call leaves\n`pending-confirmation`. When the client confirms with `editedToolInput`,\nthe host MUST replace the resource contents before echoing the accepted\nconfirmation action. Clients MUST NOT cache tool input across confirmation.",
    )
    confirmed: ToolCallConfirmationReason = Field(
        description="How the tool was confirmed for execution"
    )
    selected_option: ConfirmationOption | None = Field(
        default=None,
        alias="selectedOption",
        description="The confirmation option the user selected, if confirmation options were provided",
    )
    status: Literal["auth-required"] = "auth-required"
    auth: McpAuthRequirement = Field(
        description="The authentication challenge blocking this invocation."
    )
    content: list[ToolResultContent] | None = Field(
        default=None,
        description="Partial content produced before the call paused for authentication.",
    )


class SessionToolAuthenticationRequest(BaseModel):
    """A tool call blocked on MCP authentication mid-execution, surfaced at the
    session level.

    The {@link toolCall} is always a {@link ToolCallAuthRequiredState} (a
    {@link ToolCallState} in `auth-required` status). Unlike
    {@link SessionToolConfirmationRequest}, this is **not** answered by
    dispatching a `chat/*` action directly: the client obtains a token for
    {@link ToolCallAuthRequiredState.auth | `toolCall.auth`}`.resource` and
    pushes it via the existing `authenticate` command (see
    {@link /specification/authentication | Authentication}). The host resumes
    the tool call and dispatches `chat/toolCallAuthResolved` once the token is
    accepted, at which point it also removes this entry with
    `session/inputNeededRemoved`."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Stable key for this entry, unique within the session's\n{@link SessionState.inputNeeded} list. The host derives it however it likes\n(for example from the chat URI plus the underlying request or tool-call\nid); consumers MUST treat it as opaque. It is the key for the\n`session/inputNeededSet` / `session/inputNeededRemoved` upsert convention.",
    )
    chat: URI = Field(
        description="The chat the underlying request lives in. This is the channel a client\ndispatches its response to — it does not need to have subscribed to that\nchat first.",
    )
    kind: Literal["toolAuthentication"] = "toolAuthentication"
    turn_id: str = Field(alias="turnId", description="The turn the tool call belongs to.")
    tool_call: ToolCallAuthRequiredState = Field(
        alias="toolCall", description="The tool call awaiting authentication."
    )


type SessionInputRequest = Annotated[
    SessionChatInputRequest
    | SessionToolConfirmationRequest
    | SessionToolClientExecutionRequest
    | SessionToolAuthenticationRequest,
    Field(discriminator="kind"),
]
"""One outstanding piece of input a session is blocked on, aggregated across all
chats in {@link SessionState.inputNeeded}.

Each entry is self-sufficient: it carries the owning
{@link SessionInputRequestBase.chat | `chat`} URI plus every identifier needed
to construct the response, so a client can answer by dispatching the ordinary
`chat/*` action (`chat/inputCompleted`, `chat/toolCallConfirmed`,
`chat/toolCallComplete`, …) to that chat's channel **without having subscribed
to the chat** — except {@link SessionToolAuthenticationRequest}, which is
resolved via the `authenticate` command instead. The host removes the entry
with `session/inputNeededRemoved` once the underlying request resolves."""


class SessionInputNeededSetAction(BaseModel):
    """A session-level input request was added or updated.

    Upsert semantics keyed by {@link SessionInputRequest.id | `request.id`}: the
    host dispatches this with the full {@link SessionInputRequest} to append a new
    entry to {@link SessionState.inputNeeded} or replace the existing entry with
    the same `id`.

    Server-originated: the host mirrors chat-level requests (elicitations, tool
    confirmations, client-tool executions) into the session aggregate so clients
    subscribed only to the session channel can discover them. Clients respond by
    dispatching the ordinary `chat/*` action to the entry's `chat` channel — see
    {@link SessionInputRequest}."""

    type: Literal["session/inputNeededSet"] = "session/inputNeededSet"
    request: SessionInputRequest = Field(
        description="The input request to add or update, matched by `id`."
    )


class SessionInputNeededRemovedAction(BaseModel):
    """A session-level input request was removed.

    Removes the entry identified by `id` from
    {@link SessionState.inputNeeded}; a no-op when no entry matches.

    Server-originated: the host dispatches this once the underlying request
    resolves (the user answers, the tool call is confirmed, or the client
    reports its result)."""

    type: Literal["session/inputNeededRemoved"] = "session/inputNeededRemoved"
    id: str = Field(description="The `id` of the input request to remove.")


class SessionCustomizationsChangedAction(BaseModel):
    """The session's customizations have changed.

    Full-replacement semantics: the `customizations` array replaces the
    previous `customizations` entirely."""

    type: Literal["session/customizationsChanged"] = "session/customizationsChanged"
    customizations: list[Customization] = Field(
        description="Updated customization list (full replacement)."
    )


class SessionCustomizationToggledAction(BaseModel):
    """A client updated a customization's enablement decisions.

    Matches `id` against every top-level customization first — a plugin or
    directory container, or a bare top-level MCP server — then against the
    children inside each container (a skill, agent, or other entry), including
    skills served by top-level or container-child MCP servers. Plugins and
    MCP servers retain the matched entry's explicit decisions; other
    entries update their `enabled` flag. Disabling a plugin still disables all
    of its children — the effective state of a plugin child is the plugin's
    derived enabled value and `(child.enabled ?? true)` — so toggling a child
    only matters while its plugin is enabled. Is a no-op when no
    customization has the given `id`.

    The `enablement` array completely replaces all explicit decisions. A caller
    changing one scope must include every decision it intends to preserve."""

    type: Literal["session/customizationToggled"] = "session/customizationToggled"
    id: str = Field(description="The id of the container or child to update.")
    enablement: list[CustomizationEnablement] = Field(
        description="Explicit enablement decisions, replacing the previous list entirely."
    )


class SessionCustomizationUpdatedAction(BaseModel):
    """Upserts a top-level customization (plugin or directory).

    The reducer locates the existing entry by `customization.id`:

    - If found, the entry is replaced entirely with `customization`,
      including its `children` array. To preserve existing children, the
      host must include them on the payload.
    - If not found, the entry is appended."""

    type: Literal["session/customizationUpdated"] = "session/customizationUpdated"
    customization: Customization = Field(
        description="The customization to upsert (matched by `customization.id`)."
    )


class SessionCustomizationRemovedAction(BaseModel):
    """Removes a customization by id.

    Searches every container and its children for the entry. If the entry
    is a container, its children are removed with it. Is a no-op when no
    matching id is found."""

    type: Literal["session/customizationRemoved"] = "session/customizationRemoved"
    id: str = Field(description="The id of the customization to remove.")


class SessionMcpServerStateChangedAction(BaseModel):
    """Updates the runtime fields of an existing
    {@link McpServerCustomization} — narrow alternative to
    {@link SessionCustomizationUpdatedAction} for the high-frequency
    `starting` ↔ `ready` ↔ `authRequired` transitions.

    Locates the target entry by `id`, searching both the top-level
    customization list and the `children` array of every container.
    Replaces the entry's {@link McpServerCustomization.state | `state`}
    and {@link McpServerCustomization.channel | `channel`}
    (full-replacement semantics: omit `channel` to clear an existing
    channel URI). Other fields of the customization are preserved.

    Is a no-op when no matching `McpServerCustomization` is found. To
    update any other field (name, icons, `mcpApp` capabilities, etc.) use
    {@link SessionCustomizationUpdatedAction} instead.

    When the transition is to {@link McpServerStatus.AuthRequired}
    because of a request issued mid-turn, the host SHOULD also raise
    {@link SessionStatus.InputNeeded} on the session — see
    {@link McpServerAuthRequiredState} for the rationale."""

    type: Literal["session/mcpServerStateChanged"] = "session/mcpServerStateChanged"
    id: str = Field(description="The id of the {@link McpServerCustomization} to update.")
    state: McpServerState = Field(description="The new lifecycle state.")
    channel: URI | None = Field(
        default=None,
        description="Updated `mcp://` side-channel URI. Full-replacement: omit to clear\nan existing channel (typical when leaving\n{@link McpServerStatus.Ready | `Ready`}).",
    )


class SessionMcpServerStartRequestedAction(BaseModel):
    """Requests that the host start or restart an existing
    {@link McpServerCustomization}.

    Locates the target entry by `id`, searching both the top-level
    customization list and the `children` array of every container. The
    reducer optimistically moves the server to
    {@link McpServerStatus.Starting | `starting`} and clears any previous
    {@link McpServerCustomization.channel | `channel`}; the host remains
    authoritative and SHOULD follow with
    {@link SessionMcpServerStateChangedAction | `session/mcpServerStateChanged`}
    once the server becomes ready, needs authentication, fails, or is
    rejected. Is a no-op when no matching `McpServerCustomization` is found."""

    type: Literal["session/mcpServerStartRequested"] = "session/mcpServerStartRequested"
    id: str = Field(description="The id of the {@link McpServerCustomization} to start.")


class SessionMcpServerStopRequestedAction(BaseModel):
    """Requests that the host stop an existing {@link McpServerCustomization}.

    Locates the target entry by `id`, searching both the top-level
    customization list and the `children` array of every container. The
    reducer optimistically moves the server to
    {@link McpServerStatus.Stopped | `stopped`} and clears any previous
    {@link McpServerCustomization.channel | `channel`}. Replacing an
    {@link McpServerStatus.AuthRequired | `authRequired`} lifecycle state with
    `stopped` unblocks the server from waiting on authentication. If the host
    also raised session-level input-needed state solely for that MCP server, it
    SHOULD remove that input-needed entry when accepting the stop.

    The host remains authoritative and MAY reject the action or follow with
    {@link SessionMcpServerStateChangedAction | `session/mcpServerStateChanged`}
    if the final lifecycle state differs. Is a no-op when no matching
    `McpServerCustomization` is found."""

    type: Literal["session/mcpServerStopRequested"] = "session/mcpServerStopRequested"
    id: str = Field(description="The id of the {@link McpServerCustomization} to stop.")


class SessionMcpServerBackgroundRequestedAction(BaseModel):
    """Requests that the host background the startup of an existing
    {@link McpServerCustomization} that is currently blocking message
    processing (see {@link McpServerStartingState.blocking}), so that new
    messages can be processed without waiting for the server to finish
    starting.

    The server keeps starting in the background; backgrounding only stops the
    host from holding message processing on it.

    Locates the target entry by `id`, searching both the top-level
    customization list and the `children` array of every container. When the
    server is {@link McpServerStatus.Starting | `starting`} with
    `blocking: true`, the reducer optimistically sets `blocking` to `false`,
    preserving the rest of the entry. Is a no-op otherwise (no matching
    `McpServerCustomization`, a different lifecycle state, or not blocking).
    The host remains authoritative and MAY reject the request by following with
    {@link SessionMcpServerStateChangedAction | `session/mcpServerStateChanged`}
    restoring `blocking: true`."""

    type: Literal["session/mcpServerBackgroundRequested"] = "session/mcpServerBackgroundRequested"
    id: str = Field(description="The id of the {@link McpServerCustomization} to background.")


class SessionIsReadChangedAction(BaseModel):
    """The read state of the session changed.

    Dispatched by a client to mark a session as read (e.g. after viewing it)
    or unread (e.g. after new activity since the client last looked at it)."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["session/isReadChanged"] = "session/isReadChanged"
    is_read: bool = Field(alias="isRead", description="Whether the session has been read")


class SessionIsArchivedChangedAction(BaseModel):
    """The archived state of the session changed.

    Dispatched by a client to archive a session (e.g. the task is
    complete) or to unarchive it."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["session/isArchivedChanged"] = "session/isArchivedChanged"
    is_archived: bool = Field(alias="isArchived", description="Whether the session is archived")


class SessionActivityChangedAction(BaseModel):
    """The activity description of the session changed.

    Dispatched by the server to indicate what the session is currently doing
    (e.g. running a tool, thinking). Clear activity by setting it to `undefined`."""

    type: Literal["session/activityChanged"] = "session/activityChanged"
    activity: str | None = Field(
        default=None,
        description="Human-readable description of current activity, or `undefined` to clear",
    )


class ChangesetCapabilities(BaseModel):
    """Optional capabilities a changeset advertises on its catalogue
    {@link Changeset} entry.

    Each field is a presence flag: an empty object `{}` means "supported",
    absence means "not supported". Sub-fields on individual capabilities are
    reserved for future per-capability options."""

    review: dict[str, Any] | None = Field(
        default=None,
        description='The changeset supports the per-file **review** workflow. When declared,\nclients MAY surface a GitHub-style "Viewed" toggle per file and dispatch\n{@link ChangesetFilesReviewChangedAction | `changeset/filesReviewChanged`} to\nset each file\'s {@link ChangesetFile.reviewed} flag. Clients that omit\nhandling MUST treat the changeset as non-reviewable.',
    )


class Changeset(BaseModel):
    """Catalogue entry describing one changeset the server can produce for a
    session or chat.

    Catalogue entries are intentionally lightweight — just enough to render a
    chip or list row without subscribing. Full per-changeset detail
    ({@link ChangesetState}) lives on the subscribable URI obtained by
    expanding {@link uriTemplate}."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    label: str = Field(description='Human-readable label, e.g. `"Uncommitted Changes"`.')
    uri_template: str = Field(
        alias="uriTemplate",
        description="RFC 6570 URI template. Clients parse the variables directly out of the\ntemplate using the standard `{name}` syntax — they are not redeclared\nhere.\n\nOnly the following template shapes are defined by this protocol; any\nother variable name MUST be ignored by clients (there is no\nprotocol-defined way to obtain values for unknown variables):\n\n| Variables in template                       | Meaning                                                                              |\n| ------------------------------------------- | ------------------------------------------------------------------------------------ |\n| _(none)_                                    | A static changeset scoped to the advertising session or chat. The template is itself a subscribable URI. |\n| `{turnId}`                                  | Per-turn slice. Expand with a `Turn.id` from the advertising chat or session.        |\n| `{originalTurnId}` and `{modifiedTurnId}`   | Diff between two turns. Both variables MUST be present.                              |\n\nFuture protocol versions MAY add new well-known variables.",
    )
    description: str | None = Field(default=None, description="Optional longer description.")
    change_kind: str = Field(
        alias="changeKind",
        description="Advisory hint describing what kind of changeset this is, so clients can\ngroup, sort, or render an appropriate icon without parsing\n{@link uriTemplate}. Recognized values include:\n\n- `'session'`: a static, session-wide changeset covering all changes the\n  agent has produced in this session.\n- `'branch'`: changes relative to a base branch (e.g. a feature branch\n  diffed against `main`).\n- `'uncommitted'`: the workspace's current uncommitted changes.\n- `'turn'`: changes produced by a single turn. Typically paired with a\n  `{turnId}` variable in {@link uriTemplate}.\n- `'compare-turns'`: a diff between two turns. Typically paired with\n  `{originalTurnId}` and `{modifiedTurnId}` variables in\n  {@link uriTemplate}.\n\nImplementations MAY provide additional values; clients SHOULD fall back\nto a reasonable default when an unknown value is encountered.",
    )
    capabilities: ChangesetCapabilities | None = Field(
        default=None,
        description="Optional capability declarations for this changeset. Absent (or an empty\nobject) means the changeset advertises no optional capabilities.\n\nBecause the catalogue entry is delivered up-front on the advertising\nsession or chat's changeset list, clients can decide whether to surface\ncapability-gated UI (such as review checkboxes) without first subscribing\nto the changeset URI. Mirrors the presence-flag convention of\n`ClientCapabilities`.",
    )


class SessionChangesetsChangedAction(BaseModel):
    """The {@link Changeset | catalogue of changesets} the agent host
    advertises for this session changed. Replaces
    {@link SessionState.changesets | `state.changesets`} entirely
    (full-replacement semantics) — set to `undefined` to clear the
    catalogue.

    Producers dispatch this whenever entries are added or removed. The
    fan-out happens through this action so observers see catalogue
    mutations in the same {@link ChangesetAction | per-changeset} action
    stream they already follow for file-level updates."""

    type: Literal["session/changesetsChanged"] = "session/changesetsChanged"
    changesets: list[Changeset] | None = Field(
        default=None, description="New catalogue, or `undefined` to clear it"
    )


class SessionConfigChangedAction(BaseModel):
    """Client changed a mutable config value mid-session.

    Only properties with `sessionMutable: true` in the config schema may be
    changed. The server validates and broadcasts the action; the reducer merges
    the new values into `state.config.values`."""

    type: Literal["session/configChanged"] = "session/configChanged"
    config: dict[str, Any] = Field(description="Updated config values")
    replace: bool | None = Field(
        default=None, description="When `true`, replaces all config values instead of merging"
    )


class SessionMetaChangedAction(BaseModel):
    """The session's `_meta` side-channel changed. Replaces `state._meta`
    entirely (full-replacement semantics). Producers SHOULD merge any
    keys they wish to preserve into the new value before dispatching."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["session/metaChanged"] = "session/metaChanged"
    meta: dict[str, Any] | None = Field(
        default=None, alias="_meta", description="New `_meta` payload, or `undefined` to clear it"
    )


type MessageKind = Literal["user", "agent", "tool", "automation", "systemNotification"]
"""Discriminant for {@link MessageOrigin} — identifies who produced a message."""


class MessageOrigin(BaseModel):
    """Identifies the origin of a {@link Message} — who produced it. For the message
    that initiates a turn ({@link Turn.message}), this is also the origin of the
    turn; for steering or queued messages it is just the origin of that message."""

    kind: MessageKind = Field(description="The kind of actor that produced the message.")


class SimpleMessageAttachment(BaseModel):
    """A simple, opaque attachment whose model representation is described by
    the producer."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    label: str = Field(
        description="A human-readable label for the attachment (e.g. the filename of a file\nattachment). Used for display in UI.",
    )
    range: TextRange | None = Field(
        default=None,
        description="If defined, the range in {@link Message.text} that references this\nattachment. This is a text range, not a byte range.",
    )
    display_kind: str | None = Field(
        default=None,
        alias="displayKind",
        description="Advisory display hint for clients rendering this attachment. Recognized\nvalues include:\n\n- `'image'`: the attachment is an image\n- `'document'`: the attachment is a textual document\n- `'symbol'`: the attachment is a code symbol (e.g. a function or class)\n- `'directory'`: the attachment is a folder\n- `'selection'`: the attachment is a selection within a document\n\nImplementations MAY provide additional values; clients SHOULD fall back\nto a reasonable default when an unknown value is encountered.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional implementation-defined metadata for the attachment.\n\nIf the attachment was produced by the `completions` command, the client\nMUST preserve every property of `_meta` originally returned by the agent\nhost when sending the user message containing the accepted completion.",
    )
    type: Literal["simple"] = Field(default="simple", description="Discriminant")
    model_representation: str | None = Field(
        default=None,
        alias="modelRepresentation",
        description="Representation of the attachment as it should be shown to the model.\n\nIf the attachment was produced by the client, this property MUST be\ndefined so the agent host can correctly interpret the attachment. This\nproperty MAY be omitted when the attachment originated from a\n`completions` response.",
    )


class TextSelection(BaseModel):
    """A selection within a textual resource.

    This is only meaningful for textual resources. Binary resources may still
    use resource or embedded resource attachments, but they should not use this
    text selection field."""

    range: TextRange = Field(description="The range covered by the selection.")


class MessageEmbeddedResourceAttachment(BaseModel):
    """An attachment whose data is embedded inline as a base64 string.

    Use this for small binary payloads (e.g. a pasted image) that should be
    delivered with the user message itself rather than fetched separately."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    label: str = Field(
        description="A human-readable label for the attachment (e.g. the filename of a file\nattachment). Used for display in UI.",
    )
    range: TextRange | None = Field(
        default=None,
        description="If defined, the range in {@link Message.text} that references this\nattachment. This is a text range, not a byte range.",
    )
    display_kind: str | None = Field(
        default=None,
        alias="displayKind",
        description="Advisory display hint for clients rendering this attachment. Recognized\nvalues include:\n\n- `'image'`: the attachment is an image\n- `'document'`: the attachment is a textual document\n- `'symbol'`: the attachment is a code symbol (e.g. a function or class)\n- `'directory'`: the attachment is a folder\n- `'selection'`: the attachment is a selection within a document\n\nImplementations MAY provide additional values; clients SHOULD fall back\nto a reasonable default when an unknown value is encountered.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional implementation-defined metadata for the attachment.\n\nIf the attachment was produced by the `completions` command, the client\nMUST preserve every property of `_meta` originally returned by the agent\nhost when sending the user message containing the accepted completion.",
    )
    type: Literal["embeddedResource"] = Field(
        default="embeddedResource", description="Discriminant"
    )
    data: str = Field(description="Base64-encoded binary data")
    content_type: str = Field(
        alias="contentType",
        description='Content MIME type (e.g. `"image/png"`, `"application/pdf"`)',
    )
    selection: TextSelection | None = Field(
        default=None,
        description="Optional selection within the attached textual resource.\n\nOnly meaningful for textual resources.",
    )


class MessageResourceAttachment(BaseModel):
    """An attachment that references a resource by URI. The content is not
    delivered inline; consumers can fetch it via `resourceRead` when needed."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    label: str = Field(
        description="A human-readable label for the attachment (e.g. the filename of a file\nattachment). Used for display in UI.",
    )
    range: TextRange | None = Field(
        default=None,
        description="If defined, the range in {@link Message.text} that references this\nattachment. This is a text range, not a byte range.",
    )
    display_kind: str | None = Field(
        default=None,
        alias="displayKind",
        description="Advisory display hint for clients rendering this attachment. Recognized\nvalues include:\n\n- `'image'`: the attachment is an image\n- `'document'`: the attachment is a textual document\n- `'symbol'`: the attachment is a code symbol (e.g. a function or class)\n- `'directory'`: the attachment is a folder\n- `'selection'`: the attachment is a selection within a document\n\nImplementations MAY provide additional values; clients SHOULD fall back\nto a reasonable default when an unknown value is encountered.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional implementation-defined metadata for the attachment.\n\nIf the attachment was produced by the `completions` command, the client\nMUST preserve every property of `_meta` originally returned by the agent\nhost when sending the user message containing the accepted completion.",
    )
    uri: URI = Field(description="Content URI")
    size_hint: float | None = Field(
        default=None, alias="sizeHint", description="Approximate size in bytes"
    )
    content_type: str | None = Field(
        default=None, alias="contentType", description="Content MIME type"
    )
    nonce: str | None = Field(default=None, description="Content nonce")
    type: Literal["resource"] = Field(default="resource", description="Discriminant")
    selection: TextSelection | None = Field(
        default=None,
        description="Optional selection within the referenced textual resource.\n\nOnly meaningful for textual resources.",
    )


class MessageAnnotationsAttachment(BaseModel):
    """An attachment that references annotations on a session's annotations
    channel (see {@link AnnotationsState}).

    When {@link annotationIds} is omitted the attachment references every
    annotation on the channel; when present it references only the listed
    {@link Annotation.id | annotation ids}."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    label: str = Field(
        description="A human-readable label for the attachment (e.g. the filename of a file\nattachment). Used for display in UI.",
    )
    range: TextRange | None = Field(
        default=None,
        description="If defined, the range in {@link Message.text} that references this\nattachment. This is a text range, not a byte range.",
    )
    display_kind: str | None = Field(
        default=None,
        alias="displayKind",
        description="Advisory display hint for clients rendering this attachment. Recognized\nvalues include:\n\n- `'image'`: the attachment is an image\n- `'document'`: the attachment is a textual document\n- `'symbol'`: the attachment is a code symbol (e.g. a function or class)\n- `'directory'`: the attachment is a folder\n- `'selection'`: the attachment is a selection within a document\n\nImplementations MAY provide additional values; clients SHOULD fall back\nto a reasonable default when an unknown value is encountered.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional implementation-defined metadata for the attachment.\n\nIf the attachment was produced by the `completions` command, the client\nMUST preserve every property of `_meta` originally returned by the agent\nhost when sending the user message containing the accepted completion.",
    )
    type: Literal["annotations"] = Field(default="annotations", description="Discriminant")
    resource: URI = Field(
        description="The annotations channel URI (`ahp-annotations:/<uuid>`).\nMatches {@link AnnotationsSummary.resource}.",
    )
    annotation_ids: list[str] | None = Field(
        default=None,
        alias="annotationIds",
        description="Specific {@link Annotation.id | annotation ids} to reference. When\nomitted, the attachment references all annotations on the channel.",
    )


class MessageChatAttachment(BaseModel):
    """An attachment that references a chat transcript through a fixed completed
    turn.

    The referenced chat MAY belong to a different session than the message's
    chat. The attachment's model representation identifies the chat in a way
    that hosts can resolve regardless of the session that owns it.

    When `endTurn` is omitted, the host MUST resolve and pin the referenced
    chat's latest completed turn when accepting the message. This lets clients
    attach a chat without knowing its turn identifiers. When provided, `endTurn`
    MUST reference a completed, retained turn. The host resolves the transcript
    from its first retained turn through the pinned turn, inclusive. Later turns
    do not change the context represented by an already-sent attachment.

    When the referenced chat has no completed retained turns, the resolved
    transcript is empty and hosts MUST NOT reject the attachment on that basis.

    Hosts MUST NOT recursively expand chat attachments found inside the
    referenced transcript. Clients SHOULD keep rendering `label` if the
    referenced chat is later pruned, and treat opening `resource` as best-effort."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    label: str = Field(
        description="A human-readable label for the attachment (e.g. the filename of a file\nattachment). Used for display in UI.",
    )
    range: TextRange | None = Field(
        default=None,
        description="If defined, the range in {@link Message.text} that references this\nattachment. This is a text range, not a byte range.",
    )
    display_kind: str | None = Field(
        default=None,
        alias="displayKind",
        description="Advisory display hint for clients rendering this attachment. Recognized\nvalues include:\n\n- `'image'`: the attachment is an image\n- `'document'`: the attachment is a textual document\n- `'symbol'`: the attachment is a code symbol (e.g. a function or class)\n- `'directory'`: the attachment is a folder\n- `'selection'`: the attachment is a selection within a document\n\nImplementations MAY provide additional values; clients SHOULD fall back\nto a reasonable default when an unknown value is encountered.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional implementation-defined metadata for the attachment.\n\nIf the attachment was produced by the `completions` command, the client\nMUST preserve every property of `_meta` originally returned by the agent\nhost when sending the user message containing the accepted completion.",
    )
    type: Literal["chat"] = Field(default="chat", description="Discriminant")
    resource: URI = Field(description="URI of the referenced chat.")
    end_turn: str | None = Field(
        default=None,
        alias="endTurn",
        description="Last completed turn included in the referenced transcript. When omitted,\nthe host pins the latest completed turn when accepting the message.",
    )


type MessageAttachment = Annotated[
    SimpleMessageAttachment
    | MessageEmbeddedResourceAttachment
    | MessageResourceAttachment
    | MessageAnnotationsAttachment
    | MessageChatAttachment,
    Field(discriminator="type"),
]
"""An attachment associated with a {@link Message}."""


class ModelSelection(BaseModel):
    """A model selection: the chosen model ID together with any model-specific
    configuration values whose keys correspond to the model's
    {@link SessionModelInfo.configSchema}."""

    id: str = Field(description="Model identifier")
    config: dict[str, JsonPrimitive] | None = Field(
        default=None,
        description="Model-specific configuration values. Values are JSON primitives: most\npickers produce strings, but some (e.g. a numeric context-size picker)\nproduce numbers or booleans, which are carried through as-is.",
    )


class AgentSelection(BaseModel):
    """A selected custom agent for a session.

    The `uri` identifies a specific custom agent (matching an
    {@link AgentCustomization.uri | `AgentCustomization.uri`} exposed via
    the session's effective customizations). Consumers resolve the agent's
    display name by looking up `uri` in the session's customization tree.

    A message with no `agent` selected uses the provider's default behavior."""

    uri: URI = Field(description="Stable agent URI (matches an {@link AgentCustomization.uri}).")


class Message(BaseModel):
    """A message that initiates or steers a turn. Messages can originate from the
    user, the agent, a tool, an automation, or be system-generated (see
    {@link MessageOrigin}).

    Attachments MAY be referenced inside {@link Message.text} via their
    {@link MessageAttachmentBase.range} field. Attachments without a range are
    still associated with the message but do not correspond to a specific span
    in the text."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    text: str = Field(description="Message text")
    origin: MessageOrigin = Field(description="The origin of the message")
    attachments: list[MessageAttachment] | None = Field(
        default=None, description="File/selection attachments"
    )
    model: ModelSelection | None = Field(
        default=None,
        description="The model this message was, or will be, sent with.\n\nFor historic user/agent messages this records the model actually used, so\na client editing or resending the message can retain that selection. For a\n{@link ChatState.draft | draft} it carries the model the user picked for\nthe message they are composing. Absent means the agent host's default\nmodel applies.",
    )
    agent: AgentSelection | None = Field(
        default=None,
        description="The custom agent this message was, or will be, sent with.\n\nFor historic messages this records the agent actually used; for a\n{@link ChatState.draft | draft} it carries the agent the user picked.\nAbsent means no custom agent — the provider's default behavior applies.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this message.\n\nClients MAY look for well-known keys here to provide enhanced UI, and\nagent hosts MAY use it to carry context that does not fit any other\nfield. Mirrors the MCP `_meta` convention.",
    )


class ChatTurnStartedAction(BaseModel):
    """A new message has been sent to the agent, and a new turn starts."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["chat/turnStarted"] = "chat/turnStarted"
    turn_id: str = Field(alias="turnId", description="Turn identifier")
    started_at: str = Field(
        alias="startedAt", description="ISO 8601 timestamp when this turn started."
    )
    message: Message = Field(description="The new message")
    queued_message_id: str | None = Field(
        default=None,
        alias="queuedMessageId",
        description="If this turn consumes a pending message, its ID. Removes the matching\nentry from {@link ChatState.queuedMessages}.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this action.\n\nClients MAY look for well-known keys here to provide enhanced UI, and\nagent hosts MAY use it to carry per-event context that does not fit any\nother field — for example, attributing the event to a specific agent\n(such as a sub-agent acting within the turn). Mirrors the MCP `_meta`\nconvention.",
    )


class ChatDeltaAction(BaseModel):
    """Streaming text chunk from the assistant, appended to a specific response part.

    The server MUST first emit a `chat/responsePart` to create the target
    markdown part, then use this action to append text to it."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["chat/delta"] = "chat/delta"
    turn_id: str = Field(alias="turnId", description="Turn identifier")
    part_id: str = Field(alias="partId", description="Identifier of the response part to append to")
    content: str = Field(description="Text chunk")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this action.\n\nClients MAY look for well-known keys here to provide enhanced UI, and\nagent hosts MAY use it to carry per-event context that does not fit any\nother field — for example, attributing the event to a specific agent\n(such as a sub-agent acting within the turn). Mirrors the MCP `_meta`\nconvention.",
    )


class MarkdownResponsePart(BaseModel):
    kind: Literal["markdown"] = Field(default="markdown", description="Discriminant")
    id: str = Field(
        description="Part identifier, used by `chat/delta` to target this part for content appends"
    )
    content: str = Field(description="Markdown content")


class ResourceResponsePart(BaseModel):
    """A content part that's a reference to large content stored outside the state tree."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    uri: URI = Field(description="Content URI")
    size_hint: float | None = Field(
        default=None, alias="sizeHint", description="Approximate size in bytes"
    )
    content_type: str | None = Field(
        default=None, alias="contentType", description="Content MIME type"
    )
    nonce: str | None = Field(default=None, description="Content nonce")
    kind: Literal["contentRef"] = Field(default="contentRef", description="Discriminant")


class ToolCallStreamingState(BaseModel):
    """LM is streaming the tool call parameters."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    tool_call_id: str = Field(alias="toolCallId", description="Unique tool call identifier")
    tool_name: str = Field(
        alias="toolName", description="Internal tool name (for debugging/logging)"
    )
    display_name: str = Field(alias="displayName", description="Human-readable tool name")
    intention: str | None = Field(
        default=None,
        description="Human-readable description of what the tool invocation intends to do",
    )
    contributor: ToolCallContributor | None = Field(
        default=None, description="Reference to the contributor of the tool being called."
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this tool call.\n\nThis MAY include a `ui` field corresponding to the MCP Apps (SEP-1865)\n`McpUiToolMeta` found in MCP tool calls, which may be used in combination\nwith the {@link contributor} to serve MCP Apps.",
    )
    status: Literal["streaming"] = "streaming"
    partial_input: str | None = Field(
        default=None,
        alias="partialInput",
        description="Partial parameters accumulated from tool-call deltas.",
    )
    invocation_message: StringOrMarkdown | None = Field(
        default=None,
        alias="invocationMessage",
        description="Progress message shown while parameters are streaming",
    )


class ToolCallCompletedStateError(BaseModel):
    """Error details if the tool failed"""

    message: str
    code: str | None = None


class ToolCallCompletedState(BaseModel):
    """Tool completed successfully or with an error."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    tool_call_id: str = Field(alias="toolCallId", description="Unique tool call identifier")
    tool_name: str = Field(
        alias="toolName", description="Internal tool name (for debugging/logging)"
    )
    display_name: str = Field(alias="displayName", description="Human-readable tool name")
    intention: str | None = Field(
        default=None,
        description="Human-readable description of what the tool invocation intends to do",
    )
    contributor: ToolCallContributor | None = Field(
        default=None, description="Reference to the contributor of the tool being called."
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this tool call.\n\nThis MAY include a `ui` field corresponding to the MCP Apps (SEP-1865)\n`McpUiToolMeta` found in MCP tool calls, which may be used in combination\nwith the {@link contributor} to serve MCP Apps.",
    )
    invocation_message: StringOrMarkdown = Field(
        alias="invocationMessage", description="Message describing what the tool will do"
    )
    tool_input: ToolInput | None = Field(
        default=None,
        alias="toolInput",
        description="Final tool input.\n\nReferenced input is mutable until the tool call leaves\n`pending-confirmation`. When the client confirms with `editedToolInput`,\nthe host MUST replace the resource contents before echoing the accepted\nconfirmation action. Clients MUST NOT cache tool input across confirmation.",
    )
    success: bool = Field(description="Whether the tool succeeded")
    past_tense_message: StringOrMarkdown = Field(
        alias="pastTenseMessage", description="Past-tense description of what the tool did"
    )
    content: list[ToolResultContent] | None = Field(
        default=None,
        description="Unstructured result content blocks.\n\nThis mirrors the `content` field of MCP `CallToolResult`.",
    )
    structured_content: dict[str, Any] | None = Field(
        default=None,
        alias="structuredContent",
        description="Optional structured result object.\n\nThis mirrors the `structuredContent` field of MCP `CallToolResult`.",
    )
    result_metadata: dict[str, Any] | None = Field(
        default=None,
        alias="resultMetadata",
        description="Optional result metadata.\n\nThis mirrors the `_meta` field of MCP `CallToolResult`.",
    )
    error: ToolCallCompletedStateError | None = Field(
        default=None, description="Error details if the tool failed"
    )
    confirmed: ToolCallConfirmationReason = Field(
        description="How the tool was confirmed for execution"
    )
    selected_option: ConfirmationOption | None = Field(
        default=None,
        alias="selectedOption",
        description="The confirmation option the user selected, if confirmation options were provided",
    )
    status: Literal["completed"] = "completed"


type ToolCallCancellationReason = Literal["denied", "skipped", "result-denied"]
"""Why a tool call was cancelled."""


class ToolCallCancelledState(BaseModel):
    """Tool call was cancelled before execution."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    tool_call_id: str = Field(alias="toolCallId", description="Unique tool call identifier")
    tool_name: str = Field(
        alias="toolName", description="Internal tool name (for debugging/logging)"
    )
    display_name: str = Field(alias="displayName", description="Human-readable tool name")
    intention: str | None = Field(
        default=None,
        description="Human-readable description of what the tool invocation intends to do",
    )
    contributor: ToolCallContributor | None = Field(
        default=None, description="Reference to the contributor of the tool being called."
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this tool call.\n\nThis MAY include a `ui` field corresponding to the MCP Apps (SEP-1865)\n`McpUiToolMeta` found in MCP tool calls, which may be used in combination\nwith the {@link contributor} to serve MCP Apps.",
    )
    invocation_message: StringOrMarkdown = Field(
        alias="invocationMessage", description="Message describing what the tool will do"
    )
    tool_input: ToolInput | None = Field(
        default=None,
        alias="toolInput",
        description="Final tool input.\n\nReferenced input is mutable until the tool call leaves\n`pending-confirmation`. When the client confirms with `editedToolInput`,\nthe host MUST replace the resource contents before echoing the accepted\nconfirmation action. Clients MUST NOT cache tool input across confirmation.",
    )
    status: Literal["cancelled"] = "cancelled"
    reason: ToolCallCancellationReason = Field(description="Why the tool was cancelled")
    reason_message: StringOrMarkdown | None = Field(
        default=None,
        alias="reasonMessage",
        description="Optional message explaining the cancellation",
    )
    user_suggestion: Message | None = Field(
        default=None, alias="userSuggestion", description="What the user suggested doing instead"
    )
    selected_option: ConfirmationOption | None = Field(
        default=None,
        alias="selectedOption",
        description="The confirmation option the user selected, if confirmation options were provided",
    )


type ToolCallState = Annotated[
    ToolCallStreamingState
    | ToolCallPendingConfirmationState
    | ToolCallRunningState
    | ToolCallAuthRequiredState
    | ToolCallPendingResultConfirmationState
    | ToolCallCompletedState
    | ToolCallCancelledState,
    Field(discriminator="status"),
]
"""Discriminated union of all tool call lifecycle states.

See the [state model guide](/guide/state-model.html#tool-call-lifecycle)
for the full state machine diagram."""


class ToolCallResponsePart(BaseModel):
    """A tool call represented as a response part.

    Tool calls are part of the response stream, interleaved with text and
    reasoning. The `toolCall.toolCallId` serves as the part identifier for
    actions that target this part."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    kind: Literal["toolCall"] = Field(default="toolCall", description="Discriminant")
    tool_call: ToolCallState = Field(alias="toolCall", description="Full tool call lifecycle state")


class ReasoningResponsePart(BaseModel):
    """Reasoning/thinking content from the model."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    kind: Literal["reasoning"] = Field(default="reasoning", description="Discriminant")
    id: str = Field(
        description="Part identifier, used by `chat/reasoning` to target this part for content appends",
    )
    content: str = Field(description="Accumulated reasoning text")
    started_at: str | None = Field(
        default=None,
        alias="startedAt",
        description="Producer-recorded ISO 8601 start of this reasoning interval; absent when unknown.",
    )
    duration: Annotated[int, Field(ge=0)] | None = Field(
        default=None,
        description="Final elapsed reasoning time in non-negative integer milliseconds, measured by the producer's clock; absent while unfinished or unknown. Clients MUST NOT derive it from their own clock.",
    )


class SystemNotificationResponsePart(BaseModel):
    """A system notification surfaced as part of the response stream.

    System notifications are messages authored by the agent harness
    that need to be visible to both the agent (for situational awareness) and
    the user (for transcript continuity). Examples include "background subagent
    X completed" or "task Y was cancelled"."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    kind: Literal["systemNotification"] = Field(
        default="systemNotification", description="Discriminant"
    )
    content: StringOrMarkdown = Field(description="The text of the system notification")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this notification.\n\nA host MAY attach a machine-readable descriptor of what triggered the\nnotification so clients can categorize, icon, group, filter, or localize\nit without parsing `content`. Clients MAY look for well-known keys here to\nprovide enhanced UI, and MUST render coherently from `content` alone when\n`_meta` is absent or unrecognized.",
    )


type ChatInputResponseKind = Literal["accept", "decline", "cancel"]
"""How a client completed an input request."""


class InputRequestResponsePart(BaseModel):
    """A live or resolved input request (elicitation) in the turn response stream.

    The server inserts the part with `chat/inputRequested`. While
    {@link response} is absent, clients can update answer drafts with
    `chat/inputAnswerChanged` and submit a response with `chat/inputCompleted`.
    Completion updates this part in place so its stream position is stable and
    the full interaction remains durable and backfillable via `fetchTurns`.

    If the turn ends without a submitted response, the unresolved part remains
    in the completed turn transcript with {@link response} absent."""

    kind: Literal["inputRequest"] = Field(default="inputRequest", description="Discriminant")
    request: ChatInputRequest = Field(
        description="The request, carrying its `id`, `message`, `url`, `questions`, and current\ndraft or submitted `answers`.",
    )
    response: ChatInputResponseKind | None = Field(
        default=None,
        description="How the request was resolved. Absent until a client submits `accept`,\n`decline`, or `cancel` with `chat/inputCompleted`.",
    )


class ErrorResponsePart(BaseModel):
    """An error encountered while processing a turn.

    This is the detailed source of truth for the error. {@link Turn.state}
    remains {@link TurnState.Error} while the turn is stopped at this error so
    clients can detect the terminal state without inspecting response parts.

    When {@link resumable} is `true`, a client may dispatch `chat/turnResume`
    while this is the latest turn and its state is {@link TurnState.Error}.
    Clients decide whether and how to present that affordance."""

    kind: Literal["error"] = Field(default="error", description="Discriminant")
    error: ErrorInfo = Field(description="Error details.")
    resumable: bool | None = Field(
        default=None,
        description="Whether the host can resume the turn from this error. Only `true` enables resume.",
    )


type ResponsePart = Annotated[
    MarkdownResponsePart
    | ResourceResponsePart
    | ToolCallResponsePart
    | ReasoningResponsePart
    | SystemNotificationResponsePart
    | InputRequestResponsePart
    | ErrorResponsePart,
    Field(discriminator="kind"),
]


class ChatResponsePartAction(BaseModel):
    """Structured content appended to the response.

    An {@link ErrorResponsePart} MUST be appended with {@link ChatErrorAction}
    instead so adding the part and ending the turn are one atomic transition."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["chat/responsePart"] = "chat/responsePart"
    turn_id: str = Field(alias="turnId", description="Turn identifier")
    part: ResponsePart = Field(description="Response part to append; error parts are ignored.")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this action.\n\nClients MAY look for well-known keys here to provide enhanced UI, and\nagent hosts MAY use it to carry per-event context that does not fit any\nother field — for example, attributing the event to a specific agent\n(such as a sub-agent acting within the turn). Mirrors the MCP `_meta`\nconvention.",
    )


class ChatToolCallStartAction(BaseModel):
    """A tool call begins — parameters are streaming from the LM.

    The server sets {@link ToolCallContributor | `contributor`} to identify
    the origin of the tool. For client-provided tools, the named client is
    responsible for executing the tool once it reaches the `running` state
    and dispatching `chat/toolCallComplete`. For MCP-served tools, the
    server executes the call against the named `McpServerCustomization`."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    turn_id: str = Field(alias="turnId", description="Turn identifier")
    tool_call_id: str = Field(alias="toolCallId", description="Tool call identifier")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this tool call.\n\nClients MAY look for well-known keys here to provide enhanced UI.\nFor example, a `ptyTerminal` key with `{ input: string; output: string }`\nindicates the tool operated on a terminal (both `input` and `output` may\ncontain escape sequences).",
    )
    type: Literal["chat/toolCallStart"] = "chat/toolCallStart"
    tool_name: str = Field(
        alias="toolName", description="Internal tool name (for debugging/logging)"
    )
    display_name: str = Field(alias="displayName", description="Human-readable tool name")
    intention: str | None = Field(
        default=None,
        description="Human-readable description of what the tool invocation intends to do",
    )
    contributor: ToolCallContributor | None = Field(
        default=None,
        description="Reference to the contributor of the tool being called. Absent for\nserver-side tools that are not contributed by a client or MCP server.",
    )


class ChatToolCallDeltaAction(BaseModel):
    """Streaming partial parameters for a tool call."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    turn_id: str = Field(alias="turnId", description="Turn identifier")
    tool_call_id: str = Field(alias="toolCallId", description="Tool call identifier")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this tool call.\n\nClients MAY look for well-known keys here to provide enhanced UI.\nFor example, a `ptyTerminal` key with `{ input: string; output: string }`\nindicates the tool operated on a terminal (both `input` and `output` may\ncontain escape sequences).",
    )
    type: Literal["chat/toolCallDelta"] = "chat/toolCallDelta"
    content: str | None = Field(
        default=None, description="Partial parameter content to append, if provided by the host."
    )
    invocation_message: StringOrMarkdown | None = Field(
        default=None, alias="invocationMessage", description="Updated progress message"
    )


class ChatToolCallReadyAction(BaseModel):
    """Tool call parameters are complete, or a running tool requires re-confirmation.

    When dispatched for a `streaming` tool call, transitions to `pending-confirmation`
    or directly to `running` if `confirmed` is set.

    When dispatched for a `running` tool call (e.g. mid-execution permission needed),
    transitions back to `pending-confirmation`. The `invocationMessage` and `_meta`
    SHOULD be updated to describe the specific confirmation needed. Clients use the
    standard `chat/toolCallConfirmed` flow to approve or deny.

    For client-provided tools, the server typically sets `confirmed` to
    `'not-needed'` so the tool transitions directly to `running`, where the
    owning client can begin execution immediately."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    turn_id: str = Field(alias="turnId", description="Turn identifier")
    tool_call_id: str = Field(alias="toolCallId", description="Tool call identifier")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this tool call.\n\nClients MAY look for well-known keys here to provide enhanced UI.\nFor example, a `ptyTerminal` key with `{ input: string; output: string }`\nindicates the tool operated on a terminal (both `input` and `output` may\ncontain escape sequences).",
    )
    type: Literal["chat/toolCallReady"] = "chat/toolCallReady"
    contributor: ToolCallContributor | None = Field(
        default=None,
        description="Final contributor metadata. MUST NOT change execution ownership established\nat `chat/toolCallStart`; a client contributor must keep the same `clientId`.",
    )
    intention: str | None = Field(
        default=None,
        description="Final human-readable description of what the tool invocation intends to do.\nWhen present, replaces the provisional intention from `chat/toolCallStart`.",
    )
    invocation_message: StringOrMarkdown = Field(
        alias="invocationMessage",
        description="Message describing what the tool will do or what confirmation is needed",
    )
    tool_input: ToolInput | None = Field(
        default=None, alias="toolInput", description="Final tool input"
    )
    confirmation_title: StringOrMarkdown | None = Field(
        default=None,
        alias="confirmationTitle",
        description='Short title for the confirmation prompt (e.g. `"Run in terminal"`, `"Write file"`)',
    )
    risk_assessment: ToolCallRiskAssessment | None = Field(
        default=None,
        alias="riskAssessment",
        description="Risk assessment that informed the confirmation requirement.",
    )
    edits: FileEditCollection | None = Field(
        default=None,
        description="File edits that this tool call will perform, for preview before confirmation",
    )
    editable: bool | None = Field(
        default=None,
        description="Whether the agent host allows the client to edit the tool's input parameters before confirming",
    )
    confirmed: ToolCallConfirmationReason | None = Field(
        default=None,
        description="If set, the tool was auto-confirmed and transitions directly to `running`",
    )
    options: list[ConfirmationOption] | None = Field(
        default=None,
        description="Options the server offers for this confirmation. When present, the client\nSHOULD render these instead of a plain approve/deny UI. Each option\nbelongs to a {@link ConfirmationOptionGroup} so the client can still\ncategorise the choices.",
    )


class ChatToolCallApprovedAction(BaseModel):
    """Client approves a pending tool call. The tool transitions to `running`."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    turn_id: str = Field(alias="turnId", description="Turn identifier")
    tool_call_id: str = Field(alias="toolCallId", description="Tool call identifier")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this tool call.\n\nClients MAY look for well-known keys here to provide enhanced UI.\nFor example, a `ptyTerminal` key with `{ input: string; output: string }`\nindicates the tool operated on a terminal (both `input` and `output` may\ncontain escape sequences).",
    )
    type: Literal["chat/toolCallConfirmed"] = "chat/toolCallConfirmed"
    approved: Any = Field(description="The tool call was approved")
    confirmed: ToolCallConfirmationReason = Field(description="How the tool was confirmed")
    edited_tool_input: str | None = Field(
        default=None,
        alias="editedToolInput",
        description="Edited tool input parameters, if the client modified them before confirming.\n\nFor inline `toolInput`, the reducer replaces the state value directly.\nFor referenced input, the host MUST replace the resource contents before\nechoing the accepted action.",
    )
    selected_option_id: str | None = Field(
        default=None,
        alias="selectedOptionId",
        description="ID of the selected confirmation option, if the server provided options",
    )


class ChatToolCallDeniedAction(BaseModel):
    """Client denies a pending tool call. The tool transitions to `cancelled`.

    For client-provided tools, the owning client MUST dispatch this if it does
    not recognize the tool or cannot execute it."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    turn_id: str = Field(alias="turnId", description="Turn identifier")
    tool_call_id: str = Field(alias="toolCallId", description="Tool call identifier")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this tool call.\n\nClients MAY look for well-known keys here to provide enhanced UI.\nFor example, a `ptyTerminal` key with `{ input: string; output: string }`\nindicates the tool operated on a terminal (both `input` and `output` may\ncontain escape sequences).",
    )
    type: Literal["chat/toolCallConfirmed"] = "chat/toolCallConfirmed"
    approved: Any = Field(description="The tool call was denied")
    reason: Literal["denied", "skipped"] = Field(description="Why the tool was cancelled")
    user_suggestion: Message | None = Field(
        default=None, alias="userSuggestion", description="What the user suggested doing instead"
    )
    reason_message: StringOrMarkdown | None = Field(
        default=None, alias="reasonMessage", description="Optional explanation for the denial"
    )
    selected_option_id: str | None = Field(
        default=None,
        alias="selectedOptionId",
        description="ID of the selected confirmation option, if the server provided options",
    )


type ChatToolCallConfirmedAction = ChatToolCallApprovedAction | ChatToolCallDeniedAction
"""Client confirms or denies a pending tool call."""


class ToolCallResultError(BaseModel):
    """Error details if the tool failed"""

    message: str
    code: str | None = None


class ToolCallResult(BaseModel):
    """Tool execution result details, available after execution completes."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    success: bool = Field(description="Whether the tool succeeded")
    past_tense_message: StringOrMarkdown = Field(
        alias="pastTenseMessage", description="Past-tense description of what the tool did"
    )
    content: list[ToolResultContent] | None = Field(
        default=None,
        description="Unstructured result content blocks.\n\nThis mirrors the `content` field of MCP `CallToolResult`.",
    )
    structured_content: dict[str, Any] | None = Field(
        default=None,
        alias="structuredContent",
        description="Optional structured result object.\n\nThis mirrors the `structuredContent` field of MCP `CallToolResult`.",
    )
    result_metadata: dict[str, Any] | None = Field(
        default=None,
        alias="resultMetadata",
        description="Optional result metadata.\n\nThis mirrors the `_meta` field of MCP `CallToolResult`.",
    )
    error: ToolCallResultError | None = Field(
        default=None, description="Error details if the tool failed"
    )


class ChatToolCallCompleteAction(BaseModel):
    """Tool execution finished. Transitions to `completed` or `pending-result-confirmation`
    if `requiresResultConfirmation` is `true`.

    For client-provided tools (whose tool call state carries a client
    `ToolCallContributor` with a `clientId`), the owning client dispatches this
    action with the execution result. The server SHOULD reject this action if the
    dispatching client does not match the contributor's `clientId`.

    Servers waiting on a client tool call MAY time out after a reasonable duration
    if the implementing client disconnects or becomes unresponsive, and dispatch
    this action with `result.success = false` and an appropriate error.

    A client MAY also dispatch this action with a **failed** result (
    `result.success: false`) for a tool call currently in `auth-required`
    status, to cancel that invocation without completing the pending MCP
    authentication challenge. This always transitions the tool call straight
    to `completed`, preserving the fields it had before pausing for auth;
    `requiresResultConfirmation` is ignored for this transition; the
    cancellation can never enter `pending-result-confirmation`, since there is
    no real result to review.

    A **successful** result (`result.success: true`) is invalid for a tool
    call in `auth-required` status — execution never resumed after the
    challenge, so there's nothing that could have produced it. The reducer
    MUST reject/ignore it as a no-op, leaving the tool call in
    `auth-required`. The client must resolve the auth challenge
    (`chat/toolCallAuthResolved`) before completing successfully."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    turn_id: str = Field(alias="turnId", description="Turn identifier")
    tool_call_id: str = Field(alias="toolCallId", description="Tool call identifier")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this tool call.\n\nClients MAY look for well-known keys here to provide enhanced UI.\nFor example, a `ptyTerminal` key with `{ input: string; output: string }`\nindicates the tool operated on a terminal (both `input` and `output` may\ncontain escape sequences).",
    )
    type: Literal["chat/toolCallComplete"] = "chat/toolCallComplete"
    result: ToolCallResult = Field(description="Execution result")
    requires_result_confirmation: bool | None = Field(
        default=None,
        alias="requiresResultConfirmation",
        description="If true, the result requires client approval before finalizing",
    )


class ChatToolCallResultConfirmedAction(BaseModel):
    """Client approves or denies a tool's result.

    If `approved` is `false`, the tool transitions to `cancelled` with reason `result-denied`."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    turn_id: str = Field(alias="turnId", description="Turn identifier")
    tool_call_id: str = Field(alias="toolCallId", description="Tool call identifier")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this tool call.\n\nClients MAY look for well-known keys here to provide enhanced UI.\nFor example, a `ptyTerminal` key with `{ input: string; output: string }`\nindicates the tool operated on a terminal (both `input` and `output` may\ncontain escape sequences).",
    )
    type: Literal["chat/toolCallResultConfirmed"] = "chat/toolCallResultConfirmed"
    approved: bool = Field(description="Whether the result was approved")


class ChatToolCallContentChangedAction(BaseModel):
    """Partial content produced while a tool is still executing.

    Replaces the `content` array on the running tool call state. Clients can
    use this to display live feedback (e.g. a terminal reference) before the
    tool completes.

    For client-provided tools (whose tool call state carries a client
    `ToolCallContributor` with a `clientId`), the owning client dispatches this
    action to stream intermediate content while executing. The server SHOULD
    reject this action if the dispatching client does not match the contributor's
    `clientId`."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    turn_id: str = Field(alias="turnId", description="Turn identifier")
    tool_call_id: str = Field(alias="toolCallId", description="Tool call identifier")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this tool call.\n\nClients MAY look for well-known keys here to provide enhanced UI.\nFor example, a `ptyTerminal` key with `{ input: string; output: string }`\nindicates the tool operated on a terminal (both `input` and `output` may\ncontain escape sequences).",
    )
    type: Literal["chat/toolCallContentChanged"] = "chat/toolCallContentChanged"
    content: list[ToolResultContent] = Field(
        description="The current partial content for the running tool call"
    )


class ChatToolCallAuthRequiredAction(BaseModel):
    """A running tool call is paused pending MCP authentication. Transitions the
    tool call from `running` to `auth-required`.

    The server dispatches this when the MCP server backing the call responds
    with a 401/403 challenge mid-execution (see
    {@link McpAuthRequirement.reason | `insufficientScope`}). The host SHOULD
    pair this with `session/inputNeededSet` (kind `toolAuthentication`) so the
    block is visible at the session-summary level, mirroring
    {@link McpServerAuthRequiredState}'s own `InputNeeded` guidance.

    Only valid for tool calls contributed by an MCP server — the reducer is a
    no-op if the tool call's `contributor` is not
    {@link ToolCallContributorKind.MCP | MCP-kind}."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    turn_id: str = Field(alias="turnId", description="Turn identifier")
    tool_call_id: str = Field(alias="toolCallId", description="Tool call identifier")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this tool call.\n\nClients MAY look for well-known keys here to provide enhanced UI.\nFor example, a `ptyTerminal` key with `{ input: string; output: string }`\nindicates the tool operated on a terminal (both `input` and `output` may\ncontain escape sequences).",
    )
    type: Literal["chat/toolCallAuthRequired"] = "chat/toolCallAuthRequired"
    auth: McpAuthRequirement = Field(
        description="The authentication challenge blocking this invocation."
    )


class ChatToolCallAuthResolvedAction(BaseModel):
    """The authentication challenge blocking a tool call has been resolved (the
    client pushed a token via `authenticate` and the host validated it).
    Transitions the tool call from `auth-required` back to `running`,
    preserving the fields it had before pausing.

    The host SHOULD remove the corresponding `session/inputNeededSet` entry
    (kind `toolAuthentication`) once this is dispatched."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    turn_id: str = Field(alias="turnId", description="Turn identifier")
    tool_call_id: str = Field(alias="toolCallId", description="Tool call identifier")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this tool call.\n\nClients MAY look for well-known keys here to provide enhanced UI.\nFor example, a `ptyTerminal` key with `{ input: string; output: string }`\nindicates the tool operated on a terminal (both `input` and `output` may\ncontain escape sequences).",
    )
    type: Literal["chat/toolCallAuthResolved"] = "chat/toolCallAuthResolved"


class ChatTurnCompleteAction(BaseModel):
    """Turn finished — the assistant is idle."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["chat/turnComplete"] = "chat/turnComplete"
    turn_id: str = Field(alias="turnId", description="Turn identifier")
    duration: float = Field(
        description="Elapsed turn duration in milliseconds, measured by the producer's own\nclock. Clients MUST NOT derive this by subtracting timestamps — cross-\nclient clocks may differ — and MUST treat it as opaque, producer-supplied\ndata.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this action.\n\nClients MAY look for well-known keys here to provide enhanced UI, and\nagent hosts MAY use it to carry per-event context that does not fit any\nother field — for example, attributing the event to a specific agent\n(such as a sub-agent acting within the turn). Mirrors the MCP `_meta`\nconvention.",
    )


class ChatTurnCancelledAction(BaseModel):
    """Turn was aborted; server stops processing."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["chat/turnCancelled"] = "chat/turnCancelled"
    turn_id: str = Field(alias="turnId", description="Turn identifier")
    duration: float = Field(
        description="Elapsed turn duration in milliseconds, measured by the producer's own\nclock. Clients MUST NOT derive this by subtracting timestamps — cross-\nclient clocks may differ — and MUST treat it as opaque, producer-supplied\ndata.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this action.\n\nClients MAY look for well-known keys here to provide enhanced UI, and\nagent hosts MAY use it to carry per-event context that does not fit any\nother field — for example, attributing the event to a specific agent\n(such as a sub-agent acting within the turn). Mirrors the MCP `_meta`\nconvention.",
    )


class ChatErrorAction(BaseModel):
    """Error during turn processing."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["chat/error"] = "chat/error"
    turn_id: str = Field(alias="turnId", description="Turn identifier")
    duration: float = Field(
        description="Elapsed turn duration in milliseconds, measured by the producer's own\nclock. Clients MUST NOT derive this by subtracting timestamps — cross-\nclient clocks may differ — and MUST treat it as opaque, producer-supplied\ndata.",
    )
    part: ErrorResponsePart = Field(
        description="Error part to append to the response stream before finalizing the turn.\nIts optional `resumable` flag indicates whether the turn can be resumed.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this action.\n\nClients MAY look for well-known keys here to provide enhanced UI, and\nagent hosts MAY use it to carry per-event context that does not fit any\nother field — for example, attributing the event to a specific agent\n(such as a sub-agent acting within the turn). Mirrors the MCP `_meta`\nconvention.",
    )


class ChatTurnResumeAction(BaseModel):
    """Resumes the latest errored turn without adding another message.

    The turn MUST be the latest turn, its state MUST be `error`, and its final
    response part MUST be a resumable error. The reducer reopens the same turn
    with its existing message, response parts, and usage intact. The host then
    resumes the provider's execution for that turn."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["chat/turnResume"] = "chat/turnResume"
    turn_id: str = Field(alias="turnId", description="Identifier of the errored turn.")


class ChatActivityChangedAction(BaseModel):
    """The activity description of this chat changed.

    Dispatched by the server to indicate what the chat is currently doing
    (e.g. running a tool, thinking). Clear activity by omitting it or setting it
    to `undefined`.
    Producers SHOULD also update the parent session's chat catalog with
    `session/chatUpdated` so `ChatSummary.activity` stays in sync."""

    type: Literal["chat/activityChanged"] = "chat/activityChanged"
    activity: str | None = Field(
        default=None,
        description="Human-readable description of current activity; omit or set `undefined` to clear",
    )


class BackgroundShellWork(BaseModel):
    """A shell command continuing outside its initiating tool call. Covers shells
    tied to the agent's lifetime (attached) and shells that outlive it
    (detached). Whether a shell is attached is provider-specific and goes in its
    `_meta`."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Identifier of this entry, unique within the owning chat across all kinds.\nThe host derives it however it likes (for example from the kind plus the\nagent's own task id); consumers MUST treat it as opaque. It is the key for\nthe `chat/backgroundWorkSet` / `chat/backgroundWorkRemoved` upsert\nconvention.",
    )
    label: str = Field(
        description="Human-readable label, such as the command's purpose or the subagent's name."
    )
    started_at: str = Field(
        alias="startedAt", description="ISO 8601 timestamp when the work started."
    )
    meta: dict[str, Any] | None = Field(
        default=None, alias="_meta", description="Provider-specific metadata."
    )
    kind: Literal["shell"] = "shell"
    command: str = Field(description="Command line, displayed as plain text.")
    terminal: URI | None = Field(
        default=None,
        description="Terminal carrying this shell's output. Hosts SHOULD set this whenever they\ncan show that output. Clients open it like\n{@link ToolResultTerminalContent.resource}; `isPty` on its\n{@link TerminalState} says whether the output is plain text.",
    )


class BackgroundSubagentWork(BaseModel):
    """A subagent running in the background. Its own state lives in its chat."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Identifier of this entry, unique within the owning chat across all kinds.\nThe host derives it however it likes (for example from the kind plus the\nagent's own task id); consumers MUST treat it as opaque. It is the key for\nthe `chat/backgroundWorkSet` / `chat/backgroundWorkRemoved` upsert\nconvention.",
    )
    label: str = Field(
        description="Human-readable label, such as the command's purpose or the subagent's name."
    )
    started_at: str = Field(
        alias="startedAt", description="ISO 8601 timestamp when the work started."
    )
    meta: dict[str, Any] | None = Field(
        default=None, alias="_meta", description="Provider-specific metadata."
    )
    kind: Literal["subagent"] = "subagent"
    chat: URI = Field(
        description="The subagent's chat: the same chat the spawning tool call's\n{@link ToolResultSubagentContent.resource} points to.",
    )


type BackgroundWork = Annotated[
    BackgroundShellWork | BackgroundSubagentWork, Field(discriminator="kind")
]
"""Work running in the background for a chat, such as a shell or a subagent.
Clients that don't recognize a `kind` should keep the entry and may render it
from the common fields."""


class ChatBackgroundWorkSetAction(BaseModel):
    """Adds or replaces a {@link BackgroundWork} entry by `id`, independently of turn
    state."""

    type: Literal["chat/backgroundWorkSet"] = "chat/backgroundWorkSet"
    work: BackgroundWork = Field(description="The complete entry.")


class ChatBackgroundWorkRemovedAction(BaseModel):
    """Removes finished or no-longer-tracked background work; unknown IDs are a no-op."""

    type: Literal["chat/backgroundWorkRemoved"] = "chat/backgroundWorkRemoved"
    id: str = Field(description="The {@link BackgroundWorkBase.id | id} of the entry to remove.")


class ChatMovableChangedAction(BaseModel):
    """Whether this chat is structurally eligible to be the source of `moveChat`
    changed.

    The host is authoritative and MUST also update the owning session's chat
    catalog with `session/chatUpdated` so `ChatSummary.movable` stays in sync.
    A chat referenced by its owning session's `defaultChat` MUST always carry
    `movable: false`."""

    type: Literal["chat/movableChanged"] = "chat/movableChanged"
    movable: bool = Field(description="Whether this chat is structurally eligible to be moved.")


class ChatChangesetsChangedAction(BaseModel):
    """The {@link Changeset | catalogue of changesets} the agent host advertises
    for this chat changed. Replaces
    {@link ChatState.changesets | `state.changesets`} entirely
    (full-replacement semantics) — set to `undefined` to clear the catalogue.

    Entries SHOULD describe Branch, Uncommitted Changes, or other views scoped
    to the chat's effective {@link ChatState.workingDirectories | working
    directories}. Clients subscribe to each advertised changeset URI for
    file-level updates through the existing `changeset/*` action stream."""

    type: Literal["chat/changesetsChanged"] = "chat/changesetsChanged"
    changesets: list[Changeset] | None = Field(
        default=None, description="New catalogue, or `undefined` to clear it."
    )


class CanvasReference(BaseModel):
    """Stable reference to a subscribable canvas channel.

    Chat state intentionally carries only this reference so the experimental
    canvas presentation model can evolve without changing the stable chat
    channel shape."""

    resource: URI = Field(
        description="Canvas channel URI. Subscribe to this resource for the full state."
    )


class ChatCanvasesChangedAction(BaseModel):
    """The live canvas channels exposed by this chat changed.

    Replaces {@link ChatState.canvases | `state.canvases`} entirely. Set to
    `undefined` to clear the collection."""

    type: Literal["chat/canvasesChanged"] = "chat/canvasesChanged"
    canvases: list[CanvasReference] | None = Field(
        default=None,
        description="New canvas channel references, or `undefined` to clear the collection.",
    )


class CanvasState(BaseModel):
    """Full state for one live canvas, returned when a client subscribes to its
    `ahp-canvas:` URI.

    The client already knows the subscribed resource, so the state does not
    redundantly carry its channel URI."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    instance_id: str = Field(
        alias="instanceId", description="Stable caller-supplied instance identifier."
    )
    extension_id: str = Field(
        alias="extensionId", description="Owning extension/provider identifier."
    )
    extension_name: str | None = Field(
        default=None,
        alias="extensionName",
        description="Owning extension display name, when available.",
    )
    canvas_id: str = Field(alias="canvasId", description="Provider-local canvas type identifier.")
    title: str | None = Field(default=None, description="Provider-supplied title, when available.")
    status: str | None = Field(
        default=None, description="Provider-supplied status text, when available."
    )
    uri: URI | None = Field(
        default=None,
        description="Absolute URI of the canvas's live content, typically an HTTP(S) URL;\nabsent when the live source is unavailable. Hosts MUST clear this field\nwhen the provider becomes unavailable.\n\nA client that can't load this URI directly, for example because it is a\nloopback address in the host's environment or uses a scheme that the\nclient doesn't load, reads it with `resourceRead`. The client resolves the\nrelative references in its content and reads them the same way. Hosts\nSHOULD serve reads of this URI, and of other URLs on its origin when it is\nan HTTP(S) URL, to clients that can subscribe to the canvas. The provider\nchooses the URI, so the host decides which sources it is willing to read.\n\nSource URIs MUST be redacted from diagnostic logs and MUST NOT be reused\nfrom persisted state after a provider or host restart.",
    )


class CanvasStateChangedAction(BaseModel):
    """The presentation state for this canvas changed.

    Replaces the subscribed canvas channel state entirely. Full-replacement
    semantics intentionally keep this early-development channel free to evolve
    without expanding the stable chat action surface."""

    type: Literal["canvas/stateChanged"] = "canvas/stateChanged"
    canvas: CanvasState = Field(description="New authoritative canvas state.")


class ChatWorkingDirectorySetAction(BaseModel):
    """A working directory was added to this chat's
    {@link ChatState.workingDirectories} subset.

    Membership semantics keyed by the directory URI: the reducer appends
    `directory` when the chat's subset does not already contain it (creating the
    subset if absent) and is a no-op when it is already present. `directory` MUST
    be one of the owning session's {@link SessionState.workingDirectories}; a host
    MUST reject a directory that is not. Only valid when the agent advertises
    {@link AgentCapabilities.multipleWorkingDirectories}."""

    type: Literal["chat/workingDirectorySet"] = "chat/workingDirectorySet"
    directory: URI = Field(description="The working directory to add to this chat's subset.")


class ChatWorkingDirectoryRemovedAction(BaseModel):
    """A working directory was removed from this chat's
    {@link ChatState.workingDirectories} subset.

    Removes `directory` from the chat's subset; a no-op when it is not present.
    Idempotent, mirroring `session/workingDirectoryRemoved`. Only affects the
    chat's subset — the directory remains in the session's set."""

    type: Literal["chat/workingDirectoryRemoved"] = "chat/workingDirectoryRemoved"
    directory: URI = Field(description="The working directory to remove from this chat's subset.")


class UsageInfo(BaseModel):
    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    input_tokens: float | None = Field(
        default=None, alias="inputTokens", description="Input tokens consumed"
    )
    output_tokens: float | None = Field(
        default=None, alias="outputTokens", description="Output tokens generated"
    )
    model: str | None = Field(default=None, description="Model used")
    cache_read_tokens: float | None = Field(
        default=None, alias="cacheReadTokens", description="Tokens read from cache"
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this usage report.\nClients MAY look for well-known optional keys here to provide enhanced UI.",
    )


class ChatUsageAction(BaseModel):
    """Token usage report for a turn."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["chat/usage"] = "chat/usage"
    turn_id: str = Field(alias="turnId", description="Turn identifier")
    usage: UsageInfo = Field(description="Token usage data")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this action.\n\nClients MAY look for well-known keys here to provide enhanced UI, and\nagent hosts MAY use it to carry per-event context that does not fit any\nother field — for example, attributing the event to a specific agent\n(such as a sub-agent acting within the turn). Mirrors the MCP `_meta`\nconvention.",
    )


class ChatReasoningAction(BaseModel):
    """Reasoning/thinking text from the model, appended to a specific reasoning response part.

    The server MUST first emit a `chat/responsePart` to create the target
    reasoning part, then use this action to append text or record its timing.
    An empty `content` updates only the supplied timing fields."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["chat/reasoning"] = "chat/reasoning"
    turn_id: str = Field(alias="turnId", description="Turn identifier")
    part_id: str = Field(
        alias="partId", description="Identifier of the reasoning response part to append to"
    )
    content: str = Field(description="Reasoning text chunk")
    started_at: str | None = Field(
        default=None,
        alias="startedAt",
        description="Producer-recorded ISO 8601 start of the reasoning interval; omitted to preserve the existing value.",
    )
    duration: Annotated[int, Field(ge=0)] | None = Field(
        default=None,
        description="Final elapsed reasoning time in non-negative integer milliseconds, measured by the producer's clock; omitted to preserve the existing value. Zero is a recorded duration, not unknown.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this action.\n\nClients MAY look for well-known keys here to provide enhanced UI, and\nagent hosts MAY use it to carry per-event context that does not fit any\nother field — for example, attributing the event to a specific agent\n(such as a sub-agent acting within the turn). Mirrors the MCP `_meta`\nconvention.",
    )


type PendingMessageKind = Literal["steering", "queued"]
"""Discriminant for pending message kinds."""


class ChatPendingMessageSetAction(BaseModel):
    """A pending message was set (upsert semantics: creates or replaces).

    Both kinds are stored in {@link ChatState.queuedMessages}, including this
    action's `kind`. A new `id` appends an entry; an existing `id` replaces its
    message and kind in place.

    If the chat is idle when a queued message is set, the server SHOULD
    immediately consume it and start a new turn."""

    type: Literal["chat/pendingMessageSet"] = "chat/pendingMessageSet"
    kind: PendingMessageKind = Field(description="Whether this is a steering or queued message")
    id: str = Field(description="Unique identifier for this pending message")
    message: Message = Field(description="The message content")


class ChatPendingMessageRemovedAction(BaseModel):
    """A pending message was removed (steering or queued).

    Dispatched by clients to cancel a pending message, or by the server when
    it consumes a message (e.g. starting a turn from a queued message or
    injecting a steering message into the current turn).

    Removes an entry from {@link ChatState.queuedMessages} only when both `id`
    and effective kind match. Unknown IDs and mismatched kinds are
    no-ops."""

    type: Literal["chat/pendingMessageRemoved"] = "chat/pendingMessageRemoved"
    kind: PendingMessageKind = Field(description="Whether this is a steering or queued message")
    id: str = Field(description="Identifier of the pending message to remove")


class ChatQueuedMessagesReorderedAction(BaseModel):
    """Reorder the entire shared {@link ChatState.queuedMessages} list.

    The `order` array contains pending message IDs of either kind in their new
    desired raw order. Unknown and duplicate IDs are ignored.
    Messages whose IDs are absent from `order` are appended at
    the end in their original relative order (so a client with a stale
    view of the list never silently drops messages). UIs SHOULD still group
    steering messages first, independently of this raw order."""

    type: Literal["chat/queuedMessagesReordered"] = "chat/queuedMessagesReordered"
    order: list[str] = Field(description="Pending message IDs in the desired raw order")


class ChatDraftChangedAction(BaseModel):
    """The chat's draft input changed.

    Clients MAY periodically sync their local input state — the message the user
    is composing, including its {@link Message.model | model} /
    {@link Message.agent | agent} selection and attachments — into the chat's
    {@link ChatState.draft | `draft`} so it survives reloads and is visible to
    other clients viewing the same chat. Eager syncing is **not** required;
    clients SHOULD debounce and MAY sync only at convenient points. Set `draft`
    to `undefined` to clear it (e.g. once the message is sent).

    A client is only allowed to draft {@link MessageKind.User} messages."""

    type: Literal["chat/draftChanged"] = "chat/draftChanged"
    draft: Message | None = Field(
        default=None, description="New draft message, or `undefined` to clear it"
    )


class ChatIsReadChangedAction(BaseModel):
    """The read state of the chat changed.

    Dispatched by a client to mark any known chat, including the owning
    session's default chat, as read (e.g. after viewing it) or unread. This
    changes only the addressed chat; it does not change the read state of its
    owning session or sibling chats. Use `session/isReadChanged` only to change
    the owning session's independent read state. After accepting this action,
    the host also synchronizes the addressed chat's `ChatSummary.status` and
    `SessionChatSummary.status` projections."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["chat/isReadChanged"] = "chat/isReadChanged"
    is_read: bool = Field(alias="isRead", description="Whether the chat has been read")


class ChatIsArchivedChangedAction(BaseModel):
    """The archived state of the chat changed.

    Dispatched by a client to archive a chat independently of its owning
    session or to restore it. Archiving the session's default chat is equivalent
    to archiving the session and SHOULD use `session/isArchivedChanged` instead."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["chat/isArchivedChanged"] = "chat/isArchivedChanged"
    is_archived: bool = Field(alias="isArchived", description="Whether the chat is archived")


class ChatConfigChangedAction(BaseModel):
    """Config values set on a chat changed.

    Merges `config` into the chat's
    {@link ChatConfigState | `ChatState.config`} values, or replaces them when
    `replace` is `true`; keys missing after a replace take their property's
    `default`. Only properties with `chatMutable: true` in
    the effective schema may be set.

    Stability: 1.0 - Early development."""

    type: Literal["chat/configChanged"] = "chat/configChanged"
    config: dict[str, Any] = Field(description="Config values to set on the chat")
    replace: bool | None = Field(
        default=None,
        description="When `true`, replaces the chat's config values instead of merging",
    )


class SessionConfigPropertySchema(BaseModel):
    """A session configuration property descriptor.

    Extends the generic {@link ConfigPropertySchema} with session-specific
    display extensions."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["string", "number", "boolean", "array", "object"] = Field(
        description="JSON Schema: property type"
    )
    title: str = Field(description="JSON Schema: human-readable label for the property")
    description: str | None = Field(default=None, description="JSON Schema: description / tooltip")
    default: Any = Field(default=None, description="JSON Schema: default value")
    enum: list[JsonPrimitive] | None = Field(
        default=None, description="JSON Schema: allowed values. May be primitives of any JSON type."
    )
    enum_labels: list[str] | None = Field(
        default=None,
        alias="enumLabels",
        description="Display extension: human-readable label per enum value (parallel array)",
    )
    enum_descriptions: list[str] | None = Field(
        default=None,
        alias="enumDescriptions",
        description="Display extension: description per enum value (parallel array)",
    )
    read_only: bool | None = Field(
        default=None,
        alias="readOnly",
        description="JSON Schema: when `true`, the property is displayed but cannot be modified by the user",
    )
    items: ConfigPropertySchema | None = Field(
        default=None,
        description="JSON Schema: schema for array items (used when `type` is `'array'`)",
    )
    min_items: Annotated[int, Field(ge=0)] | None = Field(
        default=None,
        alias="minItems",
        description="JSON Schema: minimum number of array items (used when `type` is `'array'`)",
    )
    max_items: Annotated[int, Field(ge=0)] | None = Field(
        default=None,
        alias="maxItems",
        description="JSON Schema: maximum number of array items (used when `type` is `'array'`)",
    )
    properties: dict[str, ConfigPropertySchema] | None = Field(
        default=None,
        description="JSON Schema: property descriptors for object properties (used when `type` is `'object'`)",
    )
    required: list[str] | None = Field(
        default=None,
        description="JSON Schema: list of required property ids (used when `type` is `'object'`)",
    )
    additional_properties: ConfigPropertySchema | None = Field(
        default=None,
        alias="additionalProperties",
        description="JSON Schema: schema for additional properties not listed in `properties` (used when `type` is `'object'`).",
    )
    enum_dynamic: bool | None = Field(
        default=None,
        alias="enumDynamic",
        description="Display extension: when `true`, the full set of allowed values is too large\nto enumerate statically. The client SHOULD use `sessionConfigCompletions`\nto fetch matching values based on user input. Any values in `enum` are\nseed/recent values for initial display.",
    )
    session_mutable: bool | None = Field(
        default=None,
        alias="sessionMutable",
        description="When `true`, the user may change this property after session creation",
    )
    chat_mutable: bool | None = Field(
        default=None,
        alias="chatMutable",
        description="When `true`, the property may be changed per chat with\n`chat/configChanged`, affecting only that chat.",
    )


class SessionConfigSchema(BaseModel):
    """A JSON Schema object describing available session configuration metadata."""

    type: Literal["object"] = Field(default="object", description="JSON Schema: always `'object'`")
    properties: dict[str, SessionConfigPropertySchema] = Field(
        description="JSON Schema: property descriptors keyed by property id"
    )
    required: list[str] | None = Field(
        default=None, description="JSON Schema: list of required property ids"
    )


class ChatMovedAction(BaseModel):
    """The chat moved to another session.

    Dispatched by the host on the moved chat's channel after a cross-session
    `moveChat`. `provider` and `schema` are the chat's
    {@link ChatState.provider | agent provider} and
    {@link ChatConfigState.schema | `config.schema`} relative to the new
    session; absent clears them. `ChatState` has no session field, so the
    reducer does not store `session`; it tells subscribers which session now
    owns the chat.

    Stability: 1.0 - Early development."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["chat/moved"] = "chat/moved"
    session: URI = Field(description="The new owning session URI.")
    provider: str | None = Field(
        default=None,
        description="The chat's agent provider ID in the new session; absent clears it.",
    )
    schema_: SessionConfigSchema | None = Field(
        default=None,
        alias="schema",
        description="The chat's config schema in the new session; absent clears it.",
    )


class ChatInputRequestedAction(BaseModel):
    """A session requested input from the user.

    Creates an unresolved {@link InputRequestResponsePart} in the active turn,
    or replaces the unresolved part with the same request `id`. Answer drafts
    are preserved unless `request.answers` is provided."""

    type: Literal["chat/inputRequested"] = "chat/inputRequested"
    request: ChatInputRequest = Field(description="Input request to create or replace")


class ChatInputAnswerChangedAction(BaseModel):
    """A client updated, submitted, skipped, or removed a single in-progress answer.

    Dispatching with `answer: undefined` removes that question's answer draft."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["chat/inputAnswerChanged"] = "chat/inputAnswerChanged"
    request_id: str = Field(alias="requestId", description="Input request identifier")
    question_id: str = Field(
        alias="questionId", description="Question identifier within the input request"
    )
    answer: ChatInputAnswer | None = Field(
        default=None, description="Updated answer, or `undefined` to clear an answer draft"
    )


class ChatInputCompletedAction(BaseModel):
    """A client submitted an accept, decline, or cancel response to an input request.

    If accepted, the server uses `answers` (when provided) plus the request's
    synced answer state to resume the blocked operation. The reducer records the
    response and final answers on the existing {@link InputRequestResponsePart}."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["chat/inputCompleted"] = "chat/inputCompleted"
    request_id: str = Field(alias="requestId", description="Input request identifier")
    response: ChatInputResponseKind = Field(description="Completion outcome")
    answers: dict[str, ChatInputAnswer] | None = Field(
        default=None, description="Optional final answer replacement, keyed by question ID"
    )


class ChatTruncatedAction(BaseModel):
    """Truncates a session's history. If `turnId` is provided, all turns after that
    turn are removed and the specified turn is kept. If `turnId` is omitted, all
    turns are removed.

    If there is an active turn it is silently dropped and the chat status
    returns to `idle`.

    Common use-case: truncate old data then dispatch a new
    `chat/turnStarted` with an edited message."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["chat/truncated"] = "chat/truncated"
    turn_id: str | None = Field(
        default=None,
        alias="turnId",
        description="Keep turns up to and including this turn. Omit to clear all turns.",
    )


type TurnState = Literal["complete", "cancelled", "error"]
"""How a turn ended."""


class Turn(BaseModel):
    """A completed request/response cycle."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(description="Turn identifier")
    started_at: str | None = Field(
        default=None, alias="startedAt", description="ISO 8601 timestamp when this turn started."
    )
    duration: float | None = Field(default=None, description="Turn duration in milliseconds.")
    message: Message = Field(description="The message that initiated the turn")
    response_parts: list[ResponsePart] = Field(
        alias="responseParts",
        description="All response content in stream order: text, tool calls, reasoning, and content refs.\n\nConsumers should derive display text by concatenating markdown parts,\nand find tool calls by filtering for `ToolCall` parts.",
    )
    usage: UsageInfo | None = Field(default=None, description="Token usage info")
    state: TurnState = Field(description="How the turn ended")


class ChatTurnsLoadedAction(BaseModel):
    """Loads older completed turns into this chat's state.

    Hosts dispatch this before responding to `fetchTurns`, and before applying
    any operation that references a turn older than the currently loaded window.
    `turns` is ordered oldest-first and is prepended to the current `turns`
    window. `turnsNextCursor` replaces the state's cursor; omit it when all
    retained turns are now loaded."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["chat/turnsLoaded"] = "chat/turnsLoaded"
    turns: list[Turn] = Field(
        description="Older completed turns loaded into the state, ordered oldest-first."
    )
    turns_next_cursor: str | None = Field(
        default=None,
        alias="turnsNextCursor",
        description="Opaque cursor for loading the next older page, if one remains.",
    )


type ChangesetStatus = Literal["computing", "recomputing", "ready", "error"]
"""Computation lifecycle of a {@link ChangesetState}."""


class ChangesetStatusChangedAction(BaseModel):
    """The {@link ChangesetState.status} for this changeset transitioned (e.g.
    `computing → ready` or `recomputing → ready`). The error payload is set
    together with `status` whenever it transitions to
    {@link ChangesetStatus.Error | Error}."""

    type: Literal["changeset/statusChanged"] = "changeset/statusChanged"
    status: ChangesetStatus = Field(description="New computation lifecycle status.")
    error: ErrorInfo | None = Field(
        default=None,
        description="Cause when `status === ChangesetStatus.Error`; otherwise omitted.",
    )


type ChangesetFileStatus = Annotated[int, Field(ge=0, le=4294967295)]
"""Bitset flags describing host-reported activity on a {@link ChangesetFile}.

Known flags:

- `Editing` (1): The host reports an ongoing edit to this file."""


class ChangesetFile(BaseModel):
    """One file entry within a {@link ChangesetState}."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Stable identifier within the changeset. Typically `after.uri`\n(or `before.uri` for deletions).",
    )
    edit: FileEdit = Field(
        description="Reuses the existing {@link FileEdit} shape. Clients derive line\nadditions, deletions, and rename/create/delete semantics from this.",
    )
    reviewed: bool | None = Field(
        default=None,
        description='Whether a reviewer has marked this file as reviewed (the GitHub-style\n"Viewed" checkbox). Absent is equivalent to `false` — clients MUST treat\na missing value as not-yet-reviewed.\n\nRequires the changeset to advertise {@link ChangesetCapabilities.review}.\nClients toggle it by dispatching\n{@link ChangesetFilesReviewChangedAction | `changeset/filesReviewChanged`};\nthe server MAY also originate it (e.g. an agent self-reviewing its own\noutput).\n\nReview is **not** reset automatically when a file\'s contents or nonce\nchange under a stable id. The server,\nwhich is the authority on what changed, resets review explicitly — either\nby re-emitting the file (via {@link ChangesetFileSetAction} or\n{@link ChangesetContentChangedAction}) without `reviewed: true`, or by\ndispatching `changeset/filesReviewChanged` with `reviewed: false`.',
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Server-defined opaque metadata, surfaced to operations and tooling\nbut not interpreted by the protocol.",
    )
    nonce: str | None = Field(
        default=None,
        description="Optional host-issued token for this reviewable change, which clients MAY\necho in {@link ChangesetOperationTarget.nonce}.\nHosts SHOULD update a published nonce whenever contents of the file change.",
    )
    status: ChangesetFileStatus | None = Field(
        default=None,
        description="Host-reported activity on this file, as a bitset of\n{@link ChangesetFileStatus} flags. Absent or `0` means no activity is\nreported. This is advisory; the absence of\n{@link ChangesetFileStatus.Editing} does not guarantee that modifying the\nfile is safe.",
    )


class ChangesetFileSetAction(BaseModel):
    """Upsert a {@link ChangesetFile} in the changeset — adds a new entry, or
    replaces an existing one identified by {@link ChangesetFile.id}."""

    type: Literal["changeset/fileSet"] = "changeset/fileSet"
    file: ChangesetFile = Field(description="The new or replacement file entry.")


class ChangesetFileRemovedAction(BaseModel):
    """Remove a {@link ChangesetFile} from the changeset by its id.

    Typically dispatched when a file is reverted, staged out, or otherwise
    no longer in scope (e.g. a renamed file is replaced by a new entry)."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["changeset/fileRemoved"] = "changeset/fileRemoved"
    file_id: str = Field(
        alias="fileId", description="The {@link ChangesetFile.id} of the file to remove."
    )


class ChangesetFilesReviewChangedAction(BaseModel):
    """Set the {@link ChangesetFile.reviewed} flag for one or more files — the
    GitHub-style "Viewed" toggle, applied in a single batch.

    Targets files by their {@link ChangesetFile.id}. Ids in {@link files} that
    do not match a file currently present in the changeset are ignored; if none
    match, the action is a no-op. Only the {@link ChangesetFile.reviewed} field
    of each matched file is affected; the files' {@link ChangesetFile.edit | edit},
    {@link ChangesetFile.nonce | nonce}, and {@link ChangesetFile._meta | _meta}
    are left untouched.

    Only meaningful on a changeset that advertises
    {@link ChangesetCapabilities.review}. Unlike every other `changeset/*` action
    this one is **client-dispatchable**: a reviewer toggles review state directly,
    applying it optimistically through the write-ahead reducer and letting the
    server echo it back on the normal `action` envelope stream. The server MAY
    also originate it (e.g. an agent marking its own output reviewed).

    Review is not reset automatically when a file's contents or nonce change
    under a stable id. The server,
    which is the authority on what changed, resets review explicitly — either by
    re-emitting the file without `reviewed: true`, or by dispatching this action
    with `reviewed: false`."""

    type: Literal["changeset/filesReviewChanged"] = "changeset/filesReviewChanged"
    files: list[str] = Field(
        description="The {@link ChangesetFile.id | ids} of the files whose review state changed."
    )
    reviewed: bool = Field(
        description="New review state applied to every listed file: `true` once reviewed, `false` to clear it.",
    )


type ChangesetOperationScope = Literal["changeset", "resource", "range"]
"""Where a {@link ChangesetOperation} can be invoked."""

type ChangesetOperationStatus = Literal["idle", "running", "error", "disabled"]
"""Execution lifecycle of a {@link ChangesetOperation}.

An operation is invoked imperatively via `invokeChangesetOperation`, but
its progress and outcome are reflected back into changeset state so that
every subscriber observes a consistent view (e.g. a spinner on a "Create
Pull Request" button, or an inline error after a failed "revert")."""


class ChangesetOperation(BaseModel):
    """A server-declared invokable verb the client can run against a
    changeset, a file, or a range — `"stage"`, `"revert"`, `"create-pr"`,
    and so on.

    The term "operation" is used deliberately to avoid colliding with the
    protocol-level [Actions](/guide/actions) that mutate state."""

    id: str = Field(description="Stable identifier, unique within this changeset.")
    label: str = Field(description="Human-readable button/menu label.")
    description: str | None = Field(
        default=None, description="Optional longer description shown on hover or in tooltips."
    )
    scopes: list[ChangesetOperationScope] = Field(
        description="Where this operation can be invoked."
    )
    confirmation: StringOrMarkdown | None = Field(
        default=None,
        description="Optional confirmation prompt to show before invoking. When present,\nthe client MUST display this message to the user (typically in a\nconfirmation dialog) and only invoke the operation after the user\naccepts. The presence of this field also signals that the operation\nis destructive — clients SHOULD style the affirmative button\naccordingly (e.g. with a warning colour).",
    )
    icon: str | None = Field(
        default=None, description='Optional generic icon hint, e.g. `"check"`, `"trash"`.'
    )
    group: str | None = Field(
        default=None,
        description="Optional group identifier, used to group related operations together.",
    )
    status: ChangesetOperationStatus = Field(
        description="Current execution status. The server sets\n{@link ChangesetOperationStatus.Running | Running} while an invocation\nis in flight, {@link ChangesetOperationStatus.Error | Error} when the\nmost recent invocation failed, and\n{@link ChangesetOperationStatus.Idle | Idle} otherwise.\n\nClients SHOULD reflect this state in the UI — e.g. disabling the\ncontrol or showing a spinner while `Running`, and surfacing\n{@link error} while `Error`.",
    )
    error: ErrorInfo | None = Field(
        default=None,
        description="Cause of failure. Present iff\n`status === ChangesetOperationStatus.Error`; otherwise omitted.",
    )


class ChangesetContentChangedAction(BaseModel):
    """The changeset's full content changed. Full replacement semantics: `files`
    replaces the previous file list, and `operations`, when present, replaces
    the previous operation list.

    Producers SHOULD use this action for initial snapshots and bulk refreshes;
    use {@link ChangesetFileSetAction}, {@link ChangesetFileRemovedAction}, and
    {@link ChangesetOperationsChangedAction} for incremental updates."""

    type: Literal["changeset/contentChanged"] = "changeset/contentChanged"
    files: list[ChangesetFile] = Field(description="Full replacement file list.")
    operations: list[ChangesetOperation] | None = Field(
        default=None,
        description="Full replacement operation list. Omit when operations are unchanged.",
    )


class ChangesetOperationsChangedAction(BaseModel):
    """The set of operations available on this changeset changed. Full
    replacement semantics: `operations` replaces the previous list (or
    removes it entirely when `operations` is `undefined`)."""

    type: Literal["changeset/operationsChanged"] = "changeset/operationsChanged"
    operations: list[ChangesetOperation] | None = Field(
        default=None,
        description="Updated operation list. Pass `undefined` to clear all operations.",
    )


class ChangesetOperationStatusChangedAction(BaseModel):
    """The {@link ChangesetOperation.status} for a single operation transitioned
    (e.g. `idle → running → idle`, or `running → error`). The error payload
    is set together with `status` whenever it transitions to
    {@link ChangesetOperationStatus.Error | Error}, and cleared on any other
    transition.

    Targets one operation by its {@link ChangesetOperation.id}. If no
    operation with that id is currently present in the changeset, the action
    is a no-op. Use {@link ChangesetOperationsChangedAction} to add, remove,
    or otherwise replace the operation list itself."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["changeset/operationStatusChanged"] = "changeset/operationStatusChanged"
    operation_id: str = Field(
        alias="operationId", description="The {@link ChangesetOperation.id} whose status changed."
    )
    status: ChangesetOperationStatus = Field(description="New execution status.")
    error: ErrorInfo | None = Field(
        default=None,
        description="Cause when `status === ChangesetOperationStatus.Error`; otherwise omitted.",
    )


class ChangesetClearedAction(BaseModel):
    """Drop every file from the changeset.

    Two cases use this:
    1. The underlying source moved (branch switched, fork point invalidated,
       …) and the server is recomputing from scratch — subsequent
       {@link ChangesetFileSetAction} entries will repopulate it.
    2. The owning session has ended and the URI is becoming
       un-subscribable — the server will unsubscribe all clients shortly
       after dispatching this action.

    Clients SHOULD release any references on receipt and SHOULD NOT
    distinguish the two cases from the action alone — instead, react to
    the corresponding session-level lifecycle signal (e.g.
    `root/sessionRemoved`) for the "going away" case."""

    type: Literal["changeset/cleared"] = "changeset/cleared"


class AnnotationOrigin(BaseModel):
    """Provenance of the content an annotation is anchored to."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    session: URI = Field(description="Owning session URI.")
    chat: URI | None = Field(
        default=None, description="Owning chat URI, when the annotation is scoped to a chat."
    )
    turn_id: str | None = Field(
        default=None,
        alias="turnId",
        description="Turn identifier within {@link chat}, when the annotation is scoped to a turn.",
    )


class AnnotationEntry(BaseModel):
    """A single entry within an {@link Annotation}."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Stable identifier within the enclosing annotation. Assigned by the client\nthat dispatches the {@link AnnotationsEntrySetAction} (or the enclosing\n{@link AnnotationsSetAction}) introducing the entry.",
    )
    text: StringOrMarkdown = Field(
        description='Entry body. A bare `string` is rendered as plain text; pass\n`{ markdown: "…" }` to opt into Markdown rendering. See\n{@link StringOrMarkdown}.',
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Producer-defined opaque metadata, surfaced to tooling but not\ninterpreted by the protocol.",
    )


class Annotation(BaseModel):
    """A conversation anchored to a specific file in a session, optionally scoped
    to a chat and turn and narrowed to a range within that file.

    {@link origin} identifies the owning session and, when available, the chat
    and turn that produced the file version. When {@link range} is omitted the
    annotation is anchored to the entire file.

    Every annotation MUST contain at least one {@link AnnotationEntry}. An
    {@link AnnotationsSetAction} that creates an annotation therefore carries
    its mandatory first entry, and removing the last remaining entry collapses
    the annotation via {@link AnnotationsRemovedAction} rather than leaving an
    empty annotation behind."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Stable identifier within the annotations channel. Assigned by the client\nthat dispatches the creating {@link AnnotationsSetAction}.",
    )
    origin: AnnotationOrigin = Field(
        description="Provenance of the content this annotation is anchored to."
    )
    resource: URI = Field(description="The file the annotation is anchored to.")
    range: TextRange | None = Field(
        default=None,
        description="Range within {@link resource} the annotation is anchored to. When\nomitted the annotation is anchored to the entire file.",
    )
    resolved: bool = Field(
        description="Whether the annotation has been resolved. Newly created annotations are\nalways unresolved (`false`); a client marks an annotation resolved (or\nre-opens it) by dispatching an {@link AnnotationsUpdatedAction} carrying\nthe updated flag (or an {@link AnnotationsSetAction} when replacing the\nwhole annotation).",
    )
    entries: list[AnnotationEntry] = Field(
        description="Entries in this annotation, in dispatch order (oldest first). MUST\ncontain at least one entry.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Producer-defined opaque metadata, surfaced to tooling but not\ninterpreted by the protocol.",
    )


class AnnotationsSetAction(BaseModel):
    """Upsert an {@link Annotation} in the annotations channel — adds a new
    annotation, or replaces an existing one identified by
    {@link Annotation.id}.

    Dispatched by a client to create an annotation (together with its
    mandatory first entry) or to re-anchor / resolve an existing one; the
    dispatching client assigns the {@link Annotation.id} and the id of any
    new entry. When replacing, the full annotation payload (including its
    {@link Annotation.entries | entries} list) is substituted; producers
    SHOULD prefer {@link AnnotationsEntrySetAction} for per-entry edits, and
    {@link AnnotationsUpdatedAction} to resolve / re-anchor an existing
    annotation, to keep wire updates small."""

    type: Literal["annotations/set"] = "annotations/set"
    annotation: Annotation = Field(
        description="The new or replacement annotation. MUST contain at least one entry."
    )


class AnnotationsUpdatedAction(BaseModel):
    """Partially update an existing {@link Annotation}'s own properties — a narrow
    alternative to {@link AnnotationsSetAction} for the common case of resolving
    / re-opening or re-anchoring an annotation without resending its
    {@link Annotation.entries | entries}.

    Targets one annotation by its {@link annotationId}. Only the fields present
    on the action are written; omitted fields leave the corresponding
    {@link Annotation} property unchanged. The annotation's
    {@link Annotation.entries | entries}, {@link Annotation.id | id}, and
    {@link Annotation._meta | _meta} are never touched — dispatch
    {@link AnnotationsSetAction} to replace those, to clear {@link range}
    (re-anchor to the whole file), or {@link AnnotationsEntrySetAction} /
    {@link AnnotationsEntryRemovedAction} to edit individual entries.

    If {@link annotationId} does not match any current annotation the action is
    a no-op."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["annotations/updated"] = "annotations/updated"
    annotation_id: str = Field(
        alias="annotationId", description="The {@link Annotation.id} of the annotation to update."
    )
    origin: AnnotationOrigin | None = Field(
        default=None,
        description="Replaces the annotation's provenance. Omit to leave it unchanged.",
    )
    resource: URI | None = Field(
        default=None,
        description="Re-anchors the annotation to this file. Omit to leave the current\n{@link Annotation.resource} unchanged.",
    )
    range: TextRange | None = Field(
        default=None,
        description="Narrows the annotation to this range within {@link resource}. Omit to\nleave the current {@link Annotation.range} unchanged; this action cannot\nclear an existing range — dispatch {@link AnnotationsSetAction} to\nre-anchor to the whole file.",
    )
    resolved: bool | None = Field(
        default=None,
        description="Marks the annotation resolved (`true`) or re-opens it (`false`). Omit to\nleave the current {@link Annotation.resolved} state unchanged.",
    )


class AnnotationsRemovedAction(BaseModel):
    """Remove an {@link Annotation} from the channel by its id.

    Dispatched to delete an entire annotation and every entry it contains.
    Because the protocol forbids empty annotations, a client that wants to
    remove the last remaining entry dispatches this action — collapsing the
    annotation — rather than {@link AnnotationsEntryRemovedAction}."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["annotations/removed"] = "annotations/removed"
    annotation_id: str = Field(
        alias="annotationId", description="The {@link Annotation.id} of the annotation to remove."
    )


class AnnotationsEntrySetAction(BaseModel):
    """Upsert an {@link AnnotationEntry} within an existing annotation — adds a
    new entry, or replaces one identified by {@link AnnotationEntry.id}. The
    dispatching client assigns the {@link AnnotationEntry.id} of a new entry.
    If {@link annotationId} does not match any current annotation the action
    is a no-op."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["annotations/entrySet"] = "annotations/entrySet"
    annotation_id: str = Field(
        alias="annotationId", description="The {@link Annotation.id} the entry belongs to."
    )
    entry: AnnotationEntry = Field(description="The new or replacement entry.")


class AnnotationsEntryRemovedAction(BaseModel):
    """Remove a single {@link AnnotationEntry} from an annotation without
    collapsing the annotation itself. Used when more than one entry remains —
    to remove the last entry a client dispatches {@link AnnotationsRemovedAction}
    instead, since the protocol forbids empty annotations.

    If either {@link annotationId} or {@link entryId} does not match the
    current state the action is a no-op."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["annotations/entryRemoved"] = "annotations/entryRemoved"
    annotation_id: str = Field(
        alias="annotationId", description="The {@link Annotation.id} the entry belongs to."
    )
    entry_id: str = Field(alias="entryId", description="The {@link AnnotationEntry.id} to remove.")


class TerminalDataAction(BaseModel):
    """Terminal output data (pty → client direction).

    Appends `data` to the terminal's `content` in the reducer.

    `terminal/data` and `terminal/input` are intentionally separate actions
    because standard write-ahead reconciliation is not safe for terminal I/O.
    A pty is a stateful, mutable process — optimistically applying input or
    predicting output would produce incorrect state. Instead, `terminal/input`
    is a side-effect-only action (client → server → pty), and `terminal/data`
    is server-authoritative output (pty → server → client)."""

    type: Literal["terminal/data"] = "terminal/data"
    data: str = Field(description="Output data (may contain ANSI escape sequences)")


class TerminalInputAction(BaseModel):
    """Keyboard input sent to the terminal process (client → pty direction).

    This is a side-effect-only action: the server forwards the data to the
    terminal's pty. The reducer treats this as a no-op since `terminal/data`
    actions will reflect any resulting output.

    See `terminal/data` for why these two actions are kept separate."""

    type: Literal["terminal/input"] = "terminal/input"
    data: str = Field(description="Input data to send to the pty")


class TerminalResizedAction(BaseModel):
    """Terminal dimensions changed.

    Dispatchable by clients to request a resize, or by the server to inform
    clients of the actual terminal dimensions."""

    type: Literal["terminal/resized"] = "terminal/resized"
    cols: float = Field(description="Terminal width in columns")
    rows: float = Field(description="Terminal height in rows")


class TerminalClaimedAction(BaseModel):
    """Terminal claim changed. A client or session transfers ownership of the terminal.

    The server SHOULD reject if the dispatching client does not currently hold
    the claim."""

    type: Literal["terminal/claimed"] = "terminal/claimed"
    claim: TerminalClaim = Field(description="The new claim")


class TerminalTitleChangedAction(BaseModel):
    """Terminal title changed.

    Fired by the server when the terminal process updates its title (e.g. via
    escape sequences), or dispatched by a client to rename a terminal."""

    type: Literal["terminal/titleChanged"] = "terminal/titleChanged"
    title: str = Field(description="New terminal title")


class TerminalCwdChangedAction(BaseModel):
    """Terminal working directory changed."""

    type: Literal["terminal/cwdChanged"] = "terminal/cwdChanged"
    cwd: URI = Field(description="New working directory")


class TerminalExitedAction(BaseModel):
    """Terminal process exited."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["terminal/exited"] = "terminal/exited"
    exit_code: float | None = Field(
        default=None,
        alias="exitCode",
        description="Process exit code. `undefined` if the process was killed without an exit code.",
    )


class TerminalClearedAction(BaseModel):
    """Terminal scrollback buffer cleared."""

    type: Literal["terminal/cleared"] = "terminal/cleared"


class TerminalCommandDetectionAvailableAction(BaseModel):
    """Shell integration has loaded and the terminal now supports command
    detection. The server dispatches this when shell integration becomes
    available (which may happen asynchronously after the terminal is created).

    Clients MUST NOT assume command detection is available until this action
    (or `terminal/commandExecuted`) has been received."""

    type: Literal["terminal/commandDetectionAvailable"] = "terminal/commandDetectionAvailable"


class TerminalCommandExecutedAction(BaseModel):
    """A command has been submitted to the shell and is now executing.
    All subsequent `terminal/data` actions (until the matching
    `terminal/commandFinished`) constitute this command's output."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["terminal/commandExecuted"] = "terminal/commandExecuted"
    command_id: str = Field(
        alias="commandId",
        description="Stable identifier for this command, scoped to the terminal URI.\nAllows correlating `commandExecuted` → `commandFinished` pairs.",
    )
    command_line: str = Field(
        alias="commandLine", description="The command line text that was submitted"
    )
    timestamp: float = Field(
        description="Unix timestamp (ms) of when the command started executing, as measured\non the server.",
    )


class TerminalCommandFinishedAction(BaseModel):
    """A command has finished executing.

    The sequence of `terminal/data` actions between the preceding
    `terminal/commandExecuted` (same `commandId`) and this action constitutes
    the complete output of the command."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["terminal/commandFinished"] = "terminal/commandFinished"
    command_id: str = Field(
        alias="commandId",
        description="Matches the `commandId` from the corresponding `commandExecuted`",
    )
    exit_code: float | None = Field(
        default=None,
        alias="exitCode",
        description="Shell exit code. `undefined` if the shell did not report one.",
    )
    duration_ms: float | None = Field(
        default=None,
        alias="durationMs",
        description="Wall-clock duration of the command in milliseconds, as measured by the\nshell integration script on the server side.",
    )


type ResourceChangeType = Literal["added", "updated", "deleted"]
"""Discriminant for {@link ResourceChange.type}."""


class ResourceChange(BaseModel):
    """A single change observed by a resource watcher."""

    uri: URI = Field(description="The URI of the resource that changed.")
    type: ResourceChangeType = Field(description="The kind of change observed.")


class ResourceWatchChangedActionChanges(BaseModel):
    """The set of changes in this batch, wrapped for forward compatibility."""

    items: list[ResourceChange]


class ResourceWatchChangedAction(BaseModel):
    """A batch of resource changes observed by the watcher.

    Watch events are coalesced into batches by the server to keep the
    action stream tractable; an empty `changes.items` list MUST NOT be
    dispatched. The reducer does not retain change history — these
    actions exist purely to deliver events to subscribers, who consume
    them directly off the action stream and apply their own logic."""

    type: Literal["resourceWatch/changed"] = "resourceWatch/changed"
    changes: ResourceWatchChangedActionChanges = Field(
        description="The set of changes in this batch, wrapped for forward compatibility."
    )


class AutomationSessionTemplate(BaseModel):
    """Template from which the host creates a fresh session for each automation run.

    The host revalidates every selection when the run starts. Definitions never
    carry credentials, confirmation decisions, or durable permission grants."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    provider: str | None = Field(
        default=None,
        description="Provider id matching {@link AgentInfo.provider}. Omit to use the host's default provider.",
    )
    model: ModelSelection | None = Field(
        default=None,
        description="Optional model selection resolved when a run starts. Its\n{@link ModelSelection.id} matches a {@link SessionModelInfo.id} advertised\nby the selected provider.",
    )
    agent: AgentSelection | None = Field(
        default=None,
        description="Optional custom agent selection identified by {@link AgentSelection.uri}.",
    )
    working_directories: list[URI] | None = Field(
        default=None,
        alias="workingDirectories",
        description="Ordered working-directory URIs for each created session, equivalent to\n{@link CreateSessionParams.workingDirectories}. Absence means a\nworkspace-less session.",
    )
    config: dict[str, Any] | None = Field(
        default=None,
        description="Session configuration values equivalent to\n{@link CreateSessionParams.config}, normally obtained from\n{@link ResolveSessionConfigResult.values}.",
    )
    customizations: list[ClientPluginCustomization] | None = Field(
        default=None,
        description="Client plugins to make available in every run session, in the same\npublished shape as\n{@link SessionActiveClient.customizations | `activeClients[].customizations`}.\nEntries are keyed by `id`.\n\nRuns usually start when no client is connected, so the host does not\nresolve these URIs at run time. Instead, when it accepts a\n{@link AutomationCreateRequestedAction | `automation/createRequested`} or\n{@link AutomationUpdateRequestedAction | `automation/updateRequested`}\nthat adds an entry or changes an entry's `uri` or `nonce`, the host\ncaptures a host-owned copy of the plugin. For client-served URIs such as\n`virtual://…`, it reads the contents from the dispatching client with\nserver→client `resource*` requests. If a capture fails, the host rejects\nthe whole action. Entries whose `id`, `uri`, and `nonce` are unchanged keep\ntheir existing copy, so any client can re-submit a template it received\nwithout being able to serve the plugin itself. The resulting copies are\nreported in {@link AutomationEntry.customizations}.\n\nThe host MAY share one stored copy between entries with equal `uri` and\n`nonce`, including across automations; this is not observable to clients.\n\nClients MUST NOT set this field unless the host advertises\n{@link AutomationCapabilities.customizations}.",
    )


class AutomationSchedule(BaseModel):
    """A portable recurring schedule evaluated in a named time zone.

    The expression uses exactly five whitespace-separated fields, in this
    order:

    | Field | Values |
    | --- | --- |
    | minute | `0`–`59` |
    | hour | `0`–`23` |
    | day of month | `1`–`31` |
    | month | `1`–`12` or `JAN`–`DEC` |
    | day of week | `0`–`7` or `SUN`–`SAT`; both `0` and `7` mean Sunday |

    Month and weekday names are ASCII and case-insensitive. Each field accepts
    `*`, a single value, an inclusive range (`1-5`), a comma-separated list of
    values or ranges (`1,3,8-10`), or a step applied to `*` or a range (for
    example, &#42;/15 or `1-30/2`). A step MUST be a positive integer. AHP does
    not support seconds, years, macros such as `@daily`, or Quartz extensions
    such as `?`, `L`, `W`, and `#`.

    Minute, hour, and month must all match. When both day-of-month and
    day-of-week are restricted (not `*`), an occurrence matches when either day
    field matches, following Unix cron semantics."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    expression: str = Field(
        description="Five-field AHP cron expression described by {@link AutomationSchedule}."
    )
    time_zone: str = Field(
        alias="timeZone",
        description='IANA Time Zone Database identifier used to interpret the expression, for\nexample `"UTC"` or `"Europe/Berlin"`.',
    )


type AutomationMisfirePolicy = Literal["skip", "runOnce"]
"""How a host handles schedule occurrences missed while automatic execution was
unavailable."""


class AutomationScheduleTrigger(BaseModel):
    """Starts runs from a recurring cron schedule evaluated by the host."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Identifier unique and stable within this automation definition. Recorded in\n{@link AutomationTriggeredRunOrigin.triggerId} when this trigger creates a\nrun.",
    )
    kind: Literal["schedule"] = "schedule"
    schedule: AutomationSchedule = Field(
        description="Recurrence and time zone evaluated by the host."
    )
    misfire_policy: AutomationMisfirePolicy | None = Field(
        default=None,
        alias="misfirePolicy",
        description="Policy for missed occurrences. Omission is equivalent to\n{@link AutomationMisfirePolicy.RunOnce}.",
    )


class AutomationTriggerEventDefinition(BaseModel):
    """Describes one host-defined trigger event."""

    id: str = Field(description="Stable event id.")
    title: str = Field(description="Human-readable event name.")
    description: str | None = Field(
        default=None, description="Optional longer explanation of when this event fires."
    )


class AutomationEventTrigger(BaseModel):
    """Starts runs from events understood by the owning host.

    Event trigger types, events, and configuration are discovered through
    {@link ListAutomationTriggerDefinitionsParams |
    listAutomationTriggerDefinitions}. The saved trigger includes the matching
    human-readable metadata so it remains displayable without repeating
    discovery."""

    id: str = Field(
        description="Identifier unique and stable within this automation definition. Recorded in\n{@link AutomationTriggeredRunOrigin.triggerId} when this trigger creates a\nrun.",
    )
    kind: Literal["event"] = "event"
    type: str = Field(description="Matches {@link AutomationTriggerDefinition.type}.")
    title: str = Field(description="Host-normalized human-readable trigger type name.")
    description: str | None = Field(
        default=None, description="Optional host-normalized explanation of the trigger source."
    )
    events: list[AutomationTriggerEventDefinition] = Field(
        description="Selected events for this trigger type.\n\nEvent ids carry the trigger semantics. Titles and descriptions are\nlast-known display metadata and do not indicate current availability.",
    )
    config: dict[str, Any] | None = Field(
        default=None,
        description="Values described by {@link AutomationTriggerDefinition.configSchema}.\nClients MUST preserve unknown entries when editing other fields.",
    )


type AutomationTrigger = Annotated[
    AutomationScheduleTrigger | AutomationEventTrigger, Field(discriminator="kind")
]
"""An automatic trigger that can create runs for an enabled automation.

Manual execution is not represented as a trigger. An empty trigger list
therefore means the automation is manual-only."""


class AutomationAfterRunsCondition(BaseModel):
    """Stops scheduling after a fixed number of scheduled runs."""

    kind: Literal["afterRuns"] = "afterRuns"
    max: Annotated[int, Field(ge=1)] = Field(description="Positive-integer cap on scheduled runs.")


class AutomationAfterDateCondition(BaseModel):
    """Stops scheduling once a wall-clock date passes."""

    kind: Literal["afterDate"] = "afterDate"
    date: str = Field(description="ISO 8601 timestamp after which scheduling stops.")


type AutomationDisableCondition = Annotated[
    AutomationAfterRunsCondition | AutomationAfterDateCondition, Field(discriminator="kind")
]
"""One self-disable rule in {@link AutomationDefinition.disableConditions}.
The host disables scheduling once any rule is met (logical OR)."""


class AutomationDefinition(BaseModel):
    """Durable, client-editable definition of an automation.

    A definition combines the initial automation message, the session template
    used for each run, and zero or more automatic triggers. Run history,
    timestamps, and currently allowed operations live on
    {@link AutomationEntry} rather than in the definition."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    title: str = Field(description="Human-readable automation name.")
    message: Message = Field(
        description="Initial message sent to every newly created run session. Its\n{@link Message.origin} kind MUST be {@link MessageKind.Automation}.",
    )
    session: AutomationSessionTemplate = Field(
        description="Template used to create fresh sessions for each run."
    )
    enabled: bool = Field(
        description="Whether automatic triggers may create runs. Manual runs remain available\nwhenever {@link AutomationOperation.Run} is advertised.",
    )
    triggers: list[AutomationTrigger] = Field(
        description="Automatic triggers. An empty list means manual-only."
    )
    disable_conditions: list[AutomationDisableCondition] | None = Field(
        default=None,
        alias="disableConditions",
        description="Self-disable rules combined with logical OR: the host sets\n{@link AutomationDefinition.enabled} to `false` when any condition is met.\nAbsent or empty means no automatic disable conditions. Each\n{@link AutomationDisableConditionKind} may appear at most once; hosts MUST\nreject create or update requests containing duplicate kinds.\n\nOnly automatic (scheduled) runs are governed; manual runs via\n{@link RunAutomationParams | runAutomation} are never blocked. For a\n{@link AutomationAfterRunsCondition}, usage is tracked by the host-owned\n{@link AutomationEntry.runCount}. Adding that kind when absent or\na disabled→enabled transition starts a fresh allowance. Clearing the\nconditions does not re-enable a disabled automation. See the\n{@link /guide/automations | Automations Guide}.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Opaque implementation-defined metadata. Clients MUST preserve unknown\nentries when updating the definition.",
    )


class AutomationCreateRequestedAction(BaseModel):
    """Ask the host to create a durable automation at a client-chosen resource.

    Clients may dispatch this action only when the host advertises its `create`
    automation capability. {@link AutomationCreateRequestedAction.resource |
    `resource`} MUST use the `ahp-automation:` scheme and MUST NOT already
    identify an unrelated automation.

    This side-effect request leaves optimistic catalogue state unchanged. The
    host validates trigger ids and configuration, normalizes event-trigger
    titles and descriptions, captures any
    {@link AutomationSessionTemplate.customizations | session customizations}
    from the dispatching client, persists the definition, then publishes the
    authoritative result with {@link AutomationSetAction | `automation/set`}.
    Rejections leave the catalogue unchanged."""

    type: Literal["automation/createRequested"] = "automation/createRequested"
    resource: URI = Field(
        description="Client-chosen `ahp-automation:` URI that becomes {@link AutomationEntry.resource}.",
    )
    definition: AutomationDefinition = Field(
        description="Complete initial {@link AutomationEntry.definition}."
    )


class AutomationDefinitionPatch(BaseModel):
    """Partial replacement of editable {@link AutomationDefinition} fields.

    Omitted fields are unchanged. Supplied arrays and objects replace their
    corresponding values in full; they are not merged recursively. Runtime
    decoders MUST preserve unrecognized members on these replacement objects
    and their nested objects (annotated `@preserveUnknownMembers`) and re-encode
    them, so editing known fields does not erase fields from newer versions."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    title: str | None = Field(
        default=None, description="Replacement {@link AutomationDefinition.title}."
    )
    message: Message | None = Field(
        default=None, description="Replacement {@link AutomationDefinition.message}."
    )
    session: AutomationSessionTemplate | None = Field(
        default=None,
        description="Replacement {@link AutomationDefinition.session}. The host revalidates\naffected event triggers when their discovery context changes, and\ncaptures {@link AutomationSessionTemplate.customizations} entries that\nare new or whose `uri` or `nonce` changed.",
    )
    enabled: bool | None = Field(
        default=None, description="Replacement {@link AutomationDefinition.enabled}."
    )
    triggers: list[AutomationTrigger] | None = Field(
        default=None,
        description="Complete replacement {@link AutomationDefinition.triggers}. The host\nvalidates event ids and normalizes event-trigger titles and descriptions.",
    )
    disable_conditions: list[AutomationDisableCondition] | None = Field(
        default=None,
        alias="disableConditions",
        description="Complete replacement {@link AutomationDefinition.disableConditions}.\nOmit to leave unchanged; supply an empty array to remove all conditions.\nEach kind may appear at most once; hosts MUST reject duplicate kinds.\nClearing conditions does not change {@link AutomationDefinition.enabled}.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Complete replacement {@link AutomationDefinition._meta}.",
    )


class AutomationUpdateRequestedAction(BaseModel):
    """Ask the host to update editable fields of an existing automation.

    Clients may dispatch this action only while the target advertises
    {@link AutomationOperation.Update}. The host revalidates that operation and
    the client's authorization.

    This side-effect request leaves optimistic catalogue state unchanged. The
    host applies accepted patches to its current authoritative definition in
    action order, revalidates and normalizes affected event triggers, then
    publishes the result with
    {@link AutomationSetAction | `automation/set`}. Omitted fields remain
    unchanged; when accepted actions replace the same field, the later action in
    server order wins."""

    type: Literal["automation/updateRequested"] = "automation/updateRequested"
    resource: URI = Field(description="Target {@link AutomationEntry.resource}.")
    changes: AutomationDefinitionPatch = Field(
        description="Editable {@link AutomationDefinition} fields to replace."
    )


class AutomationManualRunOrigin(BaseModel):
    """Origin recorded for a client-requested manual run."""

    kind: Literal["manual"] = "manual"


class AutomationTriggeredRunOrigin(BaseModel):
    """Origin recorded for a run created by one of the automation's triggers."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    kind: Literal["trigger"] = "trigger"
    trigger_id: str = Field(
        alias="triggerId",
        description="Matches the stable {@link AutomationScheduleTrigger.id} or\n{@link AutomationEventTrigger.id} in the definition.",
    )
    scheduled_for: str | None = Field(
        default=None,
        alias="scheduledFor",
        description="Intended schedule occurrence as an ISO 8601 timestamp. Present for\nschedule triggers and normally absent for event triggers.",
    )
    catch_up: bool | None = Field(
        default=None,
        alias="catchUp",
        description="`true` when this is a catch-up run created by\n{@link AutomationMisfirePolicy.RunOnce}.",
    )
    event: dict[str, Any] | None = Field(
        default=None,
        description="Host-defined, non-secret event provenance suitable for display or audit.\nThis is descriptive context, not an input that clients replay.",
    )


type AutomationRunOrigin = Annotated[
    AutomationManualRunOrigin | AutomationTriggeredRunOrigin, Field(discriminator="kind")
]
"""Immutable provenance describing why a run was created."""


class AutomationPendingRunLifecycle(BaseModel):
    """A durable run exists but has not begun external execution."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    status: Literal["pending"] = "pending"
    created_at: str = Field(
        alias="createdAt", description="Run creation timestamp in ISO 8601 format."
    )


class AutomationRunningRunLifecycle(BaseModel):
    """The run is executing linked sessions or awaiting interaction on them.

    Linked {@link SessionState.status} and {@link SessionState.inputNeeded}
    remain authoritative for whether user attention or client-side work is
    required."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    status: Literal["running"] = "running"
    created_at: str = Field(
        alias="createdAt", description="Run creation timestamp in ISO 8601 format."
    )
    started_at: str = Field(
        alias="startedAt", description="First execution start timestamp in ISO 8601 format."
    )


class AutomationCompletedRunLifecycle(BaseModel):
    """Terminal lifecycle for a successfully completed run."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    status: Literal["completed"] = "completed"
    created_at: str = Field(
        alias="createdAt", description="Run creation timestamp in ISO 8601 format."
    )
    started_at: str = Field(
        alias="startedAt", description="First execution start timestamp in ISO 8601 format."
    )
    completed_at: str = Field(
        alias="completedAt", description="Completion timestamp in ISO 8601 format."
    )
    usage: UsageInfo | None = Field(
        default=None, description="Optional aggregate model usage across all linked sessions."
    )


class AutomationFailedRunLifecycle(BaseModel):
    """Terminal lifecycle for a run that ended with an error.

    `startedAt` is absent when failure occurred before execution began, such as
    session-template validation or workspace preparation."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    status: Literal["failed"] = "failed"
    created_at: str = Field(
        alias="createdAt", description="Run creation timestamp in ISO 8601 format."
    )
    started_at: str | None = Field(
        default=None,
        alias="startedAt",
        description="First execution start timestamp in ISO 8601 format, when execution began.",
    )
    completed_at: str = Field(
        alias="completedAt", description="Failure timestamp in ISO 8601 format."
    )
    error: ErrorInfo = Field(
        description="Stable machine-readable and human-readable failure information."
    )


class AutomationCancelledRunLifecycle(BaseModel):
    """Terminal lifecycle for a cancelled run.

    `startedAt` is absent when cancellation completed while the run was still
    pending."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    status: Literal["cancelled"] = "cancelled"
    created_at: str = Field(
        alias="createdAt", description="Run creation timestamp in ISO 8601 format."
    )
    started_at: str | None = Field(
        default=None,
        alias="startedAt",
        description="First execution start timestamp in ISO 8601 format, when execution began.",
    )
    completed_at: str = Field(
        alias="completedAt", description="Cancellation completion timestamp in ISO 8601 format."
    )


type AutomationRunLifecycle = Annotated[
    AutomationPendingRunLifecycle
    | AutomationRunningRunLifecycle
    | AutomationCompletedRunLifecycle
    | AutomationFailedRunLifecycle
    | AutomationCancelledRunLifecycle,
    Field(discriminator="status"),
]
"""Discriminated lifecycle of an automation run."""


class AutomationRunSummary(BaseModel):
    """Lightweight projection of a run retained in its automation's history.

    A summary contains enough information to render run history without
    subscribing to every `ahp-automation-run:` resource."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    resource: URI = Field(
        description="Subscribable `ahp-automation-run:` URI matching {@link AutomationRunState.resource}.",
    )
    automation: URI = Field(
        description="Owning `ahp-automation:` URI matching {@link AutomationRunState.automation}."
    )
    origin: AutomationRunOrigin = Field(
        description="Immutable provenance matching {@link AutomationRunState.origin}."
    )
    lifecycle: AutomationRunLifecycle = Field(
        description="Current or terminal lifecycle snapshot matching {@link AutomationRunState.lifecycle}.",
    )
    primary_session: URI | None = Field(
        default=None,
        alias="primarySession",
        description="Session matching {@link AutomationRunState.primarySession}, when selected.",
    )
    session_count: float = Field(
        alias="sessionCount",
        description="Number of entries in {@link AutomationRunState.sessions}.",
    )
    meta: dict[str, Any] | None = Field(
        default=None, alias="_meta", description="Opaque host-defined summary metadata."
    )


type AutomationOperation = Literal["update", "remove", "run"]
"""Operations the host currently permits for an automation.

The list on {@link AutomationEntry.operations} is authoritative and may
change over time. Clients MUST NOT infer permission from capabilities alone:
capabilities describe what the host implementation can support, while
operations describe what is allowed for this particular automation now."""


class AutomationEntry(BaseModel):
    """Authoritative state of one automation in {@link AutomationState.entries}.

    The host owns trigger evaluation, run claims, run retention, and operation
    availability. Clients render this state and submit actions or commands; they
    never run a fallback scheduler for a host-owned definition."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    resource: URI = Field(description="Stable `ahp-automation:/<id>` resource identifier.")
    definition: AutomationDefinition = Field(description="Current durable definition.")
    next_run_at: str | None = Field(
        default=None,
        alias="nextRunAt",
        description="Earliest schedule occurrence awaiting evaluation, as an ISO 8601 timestamp. It may be in the past while catch-up is pending.",
    )
    run_count: float | None = Field(
        default=None,
        alias="runCount",
        description="Host-owned count of scheduled runs consumed against the current\n{@link AutomationAfterRunsCondition} allowance. Authoritative usage for the\n**current** allowance, not a lifetime total: the host resets it to `0` when\na disabled→enabled transition starts a fresh allowance or a\n{@link AutomationAfterRunsCondition} is added when none was present. It is NOT\nreconstructed from {@link runs} (a bounded, prunable window). The host\nincrements it atomically when it admits a scheduled run, including runs\nlater cancelled or failed.\n\nAbsent when {@link AutomationDefinition.disableConditions} contains no\n{@link AutomationAfterRunsCondition}.",
    )
    runs: list[AutomationRunSummary] = Field(
        description="Newest-first retained run summaries. This is a bounded window; use\n{@link FetchAutomationRunsParams | fetchAutomationRuns} when\n{@link AutomationEntry.runsNextCursor} is present.",
    )
    runs_next_cursor: str | None = Field(
        default=None,
        alias="runsNextCursor",
        description="Opaque cursor passed as {@link FetchAutomationRunsParams.cursor} for the next older run-history page.",
    )
    operations: list[AutomationOperation] = Field(
        description="Operations currently permitted for this automation."
    )
    customizations: list[PluginCustomization] | None = Field(
        default=None,
        description="Host-owned copies of the plugins in\n{@link AutomationSessionTemplate.customizations}, one per template entry\nwith the same `id`. Absent when the template has no customizations.\n\nEach copy's `uri` identifies the captured contents, which clients can\nbrowse with `resourceRead`. `children` and `load` report what the host\nfound in that copy, independent of whether the originating client is\nconnected. `clientId` is absent because the copy no longer depends on a\nclient.\n\nEvery run session receives these plugins in\n{@link SessionState.customizations}, with the enablement from the\nmatching template entry.",
    )
    created_at: str = Field(alias="createdAt", description="Creation timestamp in ISO 8601 format.")
    modified_at: str = Field(
        alias="modifiedAt", description="Last definition modification timestamp in ISO 8601 format."
    )
    meta: dict[str, Any] | None = Field(
        default=None, alias="_meta", description="Opaque host-defined state metadata."
    )


class AutomationSetAction(BaseModel):
    """Add or replace one full automation state in
    {@link AutomationState.entries}.

    Existing entries are matched by {@link AutomationEntry.resource} and
    replaced in place. A previously unseen resource is appended."""

    type: Literal["automation/set"] = "automation/set"
    automation: AutomationEntry = Field(description="Full new or replacement automation state.")


class AutomationRemovedAction(BaseModel):
    """Remove one automation from {@link AutomationState.entries}.

    Clients may dispatch this action only while the target advertises
    {@link AutomationOperation.Remove}. The host revalidates that operation
    before permanently deleting the automation. A rejected action leaves the
    authoritative catalogue and durable definition unchanged.

    Removing an unknown resource is a no-op."""

    type: Literal["automation/removed"] = "automation/removed"
    resource: URI = Field(description="{@link AutomationEntry.resource} to remove.")


class AutomationRunLifecycleChangedAction(BaseModel):
    """Replace the run lifecycle.

    The host dispatches this action for every lifecycle transition."""

    type: Literal["automationRun/lifecycleChanged"] = "automationRun/lifecycleChanged"
    lifecycle: AutomationRunLifecycle = Field(
        description="Complete replacement {@link AutomationRunState.lifecycle}."
    )


class AutomationRunSessionSetAction(BaseModel):
    """Add a session to {@link AutomationRunState.sessions}.

    Session URIs are unique. Setting an existing URI is a no-op."""

    type: Literal["automationRun/sessionSet"] = "automationRun/sessionSet"
    session: URI = Field(
        description="Session URI to append to {@link AutomationRunState.sessions} when not already linked.",
    )


class AutomationRunSessionRemovedAction(BaseModel):
    """Remove a linked session from the run.

    Removing the current primary session also clears
    {@link AutomationRunState.primarySession}. An unknown URI is a no-op."""

    type: Literal["automationRun/sessionRemoved"] = "automationRun/sessionRemoved"
    session: URI = Field(description="Entry in {@link AutomationRunState.sessions} to remove.")


class AutomationRunPrimarySessionChangedAction(BaseModel):
    """Select or clear the session clients should open first for this run."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["automationRun/primarySessionChanged"] = "automationRun/primarySessionChanged"
    primary_session: URI | None = Field(
        default=None,
        alias="primarySession",
        description="New {@link AutomationRunState.primarySession}, or omitted to clear the selection.",
    )


class AutomationRunCancelRequestedAction(BaseModel):
    """Ask the host to cancel this run.

    This is the only client-dispatchable automation-run action. It is a
    side-effect request and deliberately leaves optimistic state unchanged. The
    client may dispatch it only when the host advertises its `runCancellation`
    capability and the current lifecycle is `pending` or `running`. The host
    revalidates that the run is non-terminal. The authoritative outcome arrives
    later through
    {@link AutomationRunLifecycleChangedAction}: cancellation may transition to
    `cancelled`, or the run may complete or fail before cancellation takes
    effect."""

    type: Literal["automationRun/cancelRequested"] = "automationRun/cancelRequested"


type StateAction = (
    RootAgentsChangedAction
    | RootActiveSessionsChangedAction
    | RootTerminalsChangedAction
    | RootConfigChangedAction
    | SessionReadyAction
    | SessionCreationFailedAction
    | SessionChatAddedAction
    | SessionChatRemovedAction
    | SessionChatUpdatedAction
    | SessionChatsReorderedAction
    | SessionDefaultChatChangedAction
    | SessionTitleChangedAction
    | SessionServerToolsChangedAction
    | SessionActiveClientSetAction
    | SessionActiveClientRemovedAction
    | SessionWorkingDirectorySetAction
    | SessionWorkingDirectoryRemovedAction
    | SessionWorkingDirectoryReplacedAction
    | SessionInputNeededSetAction
    | SessionInputNeededRemovedAction
    | SessionCustomizationsChangedAction
    | SessionCustomizationToggledAction
    | SessionCustomizationUpdatedAction
    | SessionCustomizationRemovedAction
    | SessionMcpServerStateChangedAction
    | SessionMcpServerStartRequestedAction
    | SessionMcpServerStopRequestedAction
    | SessionMcpServerBackgroundRequestedAction
    | SessionIsReadChangedAction
    | SessionIsArchivedChangedAction
    | SessionActivityChangedAction
    | SessionChangesetsChangedAction
    | SessionConfigChangedAction
    | SessionMetaChangedAction
    | ChatTurnStartedAction
    | ChatDeltaAction
    | ChatResponsePartAction
    | ChatToolCallStartAction
    | ChatToolCallDeltaAction
    | ChatToolCallReadyAction
    | ChatToolCallConfirmedAction
    | ChatToolCallCompleteAction
    | ChatToolCallResultConfirmedAction
    | ChatToolCallContentChangedAction
    | ChatToolCallAuthRequiredAction
    | ChatToolCallAuthResolvedAction
    | ChatTurnCompleteAction
    | ChatTurnCancelledAction
    | ChatErrorAction
    | ChatTurnResumeAction
    | ChatActivityChangedAction
    | ChatBackgroundWorkSetAction
    | ChatBackgroundWorkRemovedAction
    | ChatMovableChangedAction
    | ChatChangesetsChangedAction
    | ChatCanvasesChangedAction
    | CanvasStateChangedAction
    | ChatWorkingDirectorySetAction
    | ChatWorkingDirectoryRemovedAction
    | ChatUsageAction
    | ChatReasoningAction
    | ChatPendingMessageSetAction
    | ChatPendingMessageRemovedAction
    | ChatQueuedMessagesReorderedAction
    | ChatDraftChangedAction
    | ChatIsReadChangedAction
    | ChatIsArchivedChangedAction
    | ChatConfigChangedAction
    | ChatMovedAction
    | ChatInputRequestedAction
    | ChatInputAnswerChangedAction
    | ChatInputCompletedAction
    | ChatTruncatedAction
    | ChatTurnsLoadedAction
    | ChangesetStatusChangedAction
    | ChangesetFileSetAction
    | ChangesetFileRemovedAction
    | ChangesetFilesReviewChangedAction
    | ChangesetContentChangedAction
    | ChangesetOperationsChangedAction
    | ChangesetOperationStatusChangedAction
    | ChangesetClearedAction
    | AnnotationsSetAction
    | AnnotationsUpdatedAction
    | AnnotationsRemovedAction
    | AnnotationsEntrySetAction
    | AnnotationsEntryRemovedAction
    | TerminalDataAction
    | TerminalInputAction
    | TerminalResizedAction
    | TerminalClaimedAction
    | TerminalTitleChangedAction
    | TerminalCwdChangedAction
    | TerminalExitedAction
    | TerminalClearedAction
    | TerminalCommandDetectionAvailableAction
    | TerminalCommandExecutedAction
    | TerminalCommandFinishedAction
    | ResourceWatchChangedAction
    | AutomationCreateRequestedAction
    | AutomationUpdateRequestedAction
    | AutomationSetAction
    | AutomationRemovedAction
    | AutomationRunLifecycleChangedAction
    | AutomationRunSessionSetAction
    | AutomationRunSessionRemovedAction
    | AutomationRunPrimarySessionChangedAction
    | AutomationRunCancelRequestedAction
)
"""Discriminated union of all state actions."""


class ActionOrigin(BaseModel):
    """Identifies the client that originally dispatched an action."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    client_id: str = Field(alias="clientId")
    client_seq: float = Field(alias="clientSeq")


class ActionEnvelope(BaseModel):
    """Every action is wrapped in an `ActionEnvelope`.

    The envelope identifies the channel the action belongs to (e.g.
    `ahp-root://` for root actions, the session URI for session actions, the
    terminal URI for terminal actions). Individual action payloads carry only
    fields that are intrinsic to the action; the channel comes from the
    envelope so that any subscribable resource can route its actions uniformly."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: URI = Field(description="Channel URI this action belongs to.")
    action: StateAction
    server_seq: float = Field(alias="serverSeq")
    origin: ActionOrigin | None = None
    rejection_reason: str | None = Field(default=None, alias="rejectionReason")


class ActiveTurn(BaseModel):
    """An in-progress turn — the assistant is actively streaming."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(description="Turn identifier")
    started_at: str = Field(
        alias="startedAt", description="ISO 8601 timestamp when this turn started."
    )
    message: Message = Field(description="The message that initiated the turn")
    response_parts: list[ResponsePart] = Field(
        alias="responseParts",
        description="All response content in stream order: text, tool calls, reasoning, and content refs.\n\nTool call parts include `pendingPermissions` when permissions are awaiting user approval.",
    )
    usage: UsageInfo | None = Field(default=None, description="Token usage info")


type AhpErrorCode = Literal[
    -32001, -32002, -32003, -32004, -32005, -32007, -32008, -32009, -32010, -32011
]
"""AHP application-specific error codes."""


class AuthRequiredErrorData(BaseModel):
    """Details carried in the `data` field of an `AuthRequired` (-32007) error.

    Wraps the protected resource list in `{ resources: [...] }` rather than
    returning a bare array, so additional fields can be added in future
    versions without breaking the wire shape."""

    resources: list[ProtectedResourceMetadata] = Field(
        description="Protected resources that require authentication."
    )


class ResourceRequestParams(BaseModel):
    """Requests permission to access a resource on the receiver's filesystem.

    `resourceRequest` is symmetrical and MAY be sent in either direction: a
    client asks the server to grant access to a server-side resource, or a
    server asks the client to grant access to a client-side resource. The
    receiver decides whether to allow, deny, or prompt the user for the
    requested access.

    If the receiver denies access, it MUST respond with `PermissionDenied`
    (-32009). The error data MAY include a `ResourceRequestParams` value
    describing the access the caller would need to be granted for the
    operation to succeed; see `PermissionDeniedErrorData` in
    `types/errors.ts`.

    After a successful `resourceRequest`, the caller MAY use the corresponding
    `resource*` commands (e.g. `resourceRead`, `resourceWrite`) to perform the
    operation. Receivers MAY rescind access at any time by returning
    `PermissionDenied` on subsequent operations.

    Either `read`, `write`, or both SHOULD be set to `true`. A request with
    neither flag set is treated as `read: true` by receivers."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-root://"] = "ahp-root://"
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    uri: URI = Field(
        description="Resource URI being requested. Typically a `file:` URI on the receiver's\nfilesystem, but any URI scheme that the receiver mediates access to is\nallowed.",
    )
    read: bool | None = Field(
        default=None, description="Whether the caller needs read access to the resource."
    )
    write: bool | None = Field(
        default=None, description="Whether the caller needs write access to the resource."
    )


class PermissionDeniedErrorData(BaseModel):
    """Details carried in the `data` field of a `PermissionDenied` (-32009) error.

    The receiver MAY advertise a `resourceRequest` payload describing the
    access that, if granted, would unlock the operation. The caller MAY then
    issue `resourceRequest` with that payload to negotiate access."""

    request: ResourceRequestParams | None = Field(
        default=None,
        description="The resource access that, if granted via `resourceRequest`, would unlock\nthe operation. Omitted when no specific access grant would resolve the\ndenial (for example, when the resource is fundamentally inaccessible).",
    )


class UnsupportedProtocolVersionErrorData(BaseModel):
    """Details carried in the `data` field of an `UnsupportedProtocolVersion`
    (-32005) error.

    The data payload is required and always carries `supportedVersions`."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    supported_versions: list[str] = Field(
        alias="supportedVersions",
        description='Protocol versions the server is willing to speak.\n\nEach entry is either a [SemVer](https://semver.org) `MAJOR.MINOR.PATCH`\nstring (e.g. `"0.1.0"`) or a [SemVer range](https://semver.org/#spec-item-11)\nconstraint (e.g. `">=0.1.0 <0.3.0"` or `"^0.2.0"`).',
    )


class AhpErrorDetailsMap(BaseModel):
    """Maps each AHP error code that carries structured `data` to the type of
    that data.

    Error codes not present in this map either have no `data` payload or
    carry an unspecified payload that callers SHOULD treat as `unknown`."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    ahp_error_codes_auth_required: AuthRequiredErrorData = Field(
        alias="[AhpErrorCodes.AuthRequired]"
    )
    ahp_error_codes_permission_denied: PermissionDeniedErrorData = Field(
        alias="[AhpErrorCodes.PermissionDenied]"
    )
    ahp_error_codes_unsupported_protocol_version: UnsupportedProtocolVersionErrorData = Field(
        alias="[AhpErrorCodes.UnsupportedProtocolVersion]"
    )


class AnnotationsState(BaseModel):
    """Full state for a session's annotations channel, returned when a client
    subscribes to an `ahp-annotations:/<uuid>` URI."""

    annotations: list[Annotation] = Field(
        description="Annotations in this channel, keyed by {@link Annotation.id}."
    )


class AnnotationsSummary(BaseModel):
    """Lightweight per-session summary of the annotations channel, surfaced on
    {@link SessionSummary.annotations} so badge UI can render annotation /
    entry counts without subscribing to the channel itself."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    resource: URI = Field(
        description="The subscribable annotations channel URI for the owning session\n(`ahp-annotations:/<uuid>`, where `<uuid>` is the owning session's id).\nClients should use this value rather than derive it from the session URI.",
    )
    annotation_count: float = Field(
        alias="annotationCount",
        description="Total number of {@link Annotation} entries in the channel.",
    )
    entry_count: float = Field(
        alias="entryCount",
        description="Total number of {@link AnnotationEntry} entries across every annotation.",
    )


type AuthRequiredReason = Literal["required", "expired"]
"""Reason why authentication is required."""


class AuthRequiredParams(BaseModel):
    """Sent by the server when a protected resource requires (re-)authentication.

    This notification MAY be associated with any channel — for example, an
    agent advertised on the root channel, or a per-session resource. The
    `channel` field identifies the subscription the auth requirement belongs
    to; the `resource` field carries the complete OAuth protected resource
    metadata (per RFC 9728).

    Clients should obtain or renew the credential and push the resulting token
    via the `authenticate` command. When `reason` is `expired`, clients MUST NOT
    blindly replay the challenged token."""

    channel: URI = Field(description="Channel URI this notification belongs to")
    resource: ProtectedResourceMetadata = Field(
        description="Complete RFC 9728 metadata for the protected resource that requires authentication",
    )
    reason: AuthRequiredReason | None = Field(
        default=None, description="Why authentication is required"
    )


class McpServerAuthenticateTarget(BaseModel):
    """An MCP server identified by host-published session and customization state."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    kind: Literal["mcpServer"] = "mcpServer"
    session: URI = Field(
        description="Session URI whose `SessionState.customizations` contains the MCP server."
    )
    customization_id: str = Field(
        alias="customizationId",
        description="The server's session-unique `McpServerCustomization.id`, echoed from the\ncustomization carrying `McpServerAuthRequiredState` or from\n`ToolCallAuthRequiredState.contributor.customizationId`.",
    )


type AuthenticateTarget = McpServerAuthenticateTarget
"""Consumer of an authentication token, discriminated by `kind`.
Extensible to support additional consumers, such as host-owned authentication."""


class AuthenticateParams(BaseModel):
    """Pushes a Bearer token for a protected resource. The `resource` field MUST
    match a protected-resource identifier the client has discovered from the
    server — whether declared statically in `AgentInfo.protectedResources`,
    or discovered dynamically from a live `McpServerAuthRequiredState.resource`
    or `ToolCallAuthRequiredState.auth.resource` (both surfaced only once the
    corresponding MCP server or tool call actually challenges for auth).
    Servers MUST accept any `resource` value they have themselves advertised
    through one of these three mechanisms.

    Tokens are delivered using [RFC 6750](https://datatracker.ietf.org/doc/html/rfc6750)
    (Bearer Token Usage) semantics. The client obtains the token from the
    authorization server(s) listed in the resource's metadata and pushes it
    to the server via this command."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-root://"] = "ahp-root://"
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    resource: str = Field(
        description="The protected resource identifier. MUST match a `resource` value the\nserver has advertised — via `ProtectedResourceMetadata` in\n`AgentInfo.protectedResources`, or via a live\n`McpServerAuthRequiredState.resource` / `ToolCallAuthRequiredState.auth.resource`.",
    )
    token: str = Field(description="Bearer token obtained from the resource's authorization server")
    expires_in: Annotated[int, Field(ge=1)] | None = Field(
        default=None,
        alias="expiresIn",
        description="The access token's remaining lifetime, in seconds, when this\n`authenticate` request is sent. This corresponds to `expires_in` in an\nOAuth 2.0 token response (RFC 6749 section 5.1).\n\nIf the client retained the original token response, it MUST subtract the\nelapsed time before forwarding this value. Omit this field when the\nauthorization server did not supply an expiry or the expiry is otherwise\nunknown. When supplied, the value MUST be a positive integer.\n\nThis field is irrelevant when `token` is empty to revoke authentication\nand SHOULD be omitted in that case.",
    )
    scopes: list[str] | None = Field(
        default=None,
        description="OAuth scopes the token grants, when known. Lets the server determine\nwhether a specific challenge — e.g. the `requiredScopes` on a live\n`McpServerAuthRequiredState` or `ToolCallAuthRequiredState.auth` — is\nsatisfied without decoding the (opaque, server-specific) token itself.\nOmit when the client doesn't track granted scopes separately from the\ntoken.",
    )
    target: AuthenticateTarget | None = Field(
        default=None,
        description="Optional consumer of the token. Clients SHOULD include this when answering\na specific MCP server's `McpServerAuthRequiredState` or\n`ToolCallAuthRequiredState` challenge, and omit it for provider-level\nresources (`AgentInfo.protectedResources` or `AuthRequired` -32007 data).\n\nWhen present, the host MUST apply the token only to that MCP server in\nthat session, never to sibling servers, other sessions, or agent-level\nresources, even if they share the resource and scopes. `resource` MUST\nstill equal that server's advertised `McpAuthRequirement.resource.resource`.\nThe host MUST reject an unknown session or customization, or a\ncustomization that is not an MCP server, with `InvalidParams` (-32602).\n\nWithout a target, resource/scope matching is unchanged; the token may\nsatisfy every matching pending challenge. Older hosts ignore this field.",
    )
    account_id: Annotated[str, Field(min_length=1)] | None = Field(
        default=None,
        alias="accountId",
        description="Optional identifier for the client's selected account, sent alongside the token.\nHosts can compare `accountId` values to detect when the underlying account has changed.\nHosts MUST treat `accountId` as an opaque string.\nsee {@link /specification/authentication#account-selection-hints | Account selection hints}.",
    )


class AuthenticateResult(BaseModel):
    """Result of the `authenticate` command.

    An empty object on success. If the token is invalid or the resource is
    unrecognized, the server MUST return a JSON-RPC error (e.g. `AuthRequired`
    `-32007` or `InvalidParams` `-32602`)."""

    model_config = ConfigDict(extra="allow")


class AutomationCreateCapability(BaseModel):
    """Presence capability for {@link AutomationCreateRequestedAction |
    `automation/createRequested`}.

    The empty object means "supported"; fields are reserved for future
    create-specific options."""

    model_config = ConfigDict(extra="allow")


class AutomationScheduleCapabilities(BaseModel):
    """Host restrictions on portable {@link AutomationSchedule} triggers.

    The cron grammar itself is fixed by AHP. Hosts MUST accept every expression
    in that grammar unless it violates an advertised interval restriction."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    min_interval_minutes: float | None = Field(
        default=None,
        alias="minIntervalMinutes",
        description="Smallest permitted interval between consecutive occurrences produced by\n{@link AutomationSchedule.expression}. Omission means no restriction beyond\nthe cron format's one-minute resolution.",
    )


class AutomationRunCancellationCapability(BaseModel):
    """Presence capability for {@link AutomationRunCancelRequestedAction |
    `automationRun/cancelRequested`}.

    The empty object means "supported." Clients may dispatch the action for
    `pending` or `running` runs; terminal runs cannot be cancelled."""

    model_config = ConfigDict(extra="allow")


class AutomationCustomizationsCapability(BaseModel):
    """Presence capability for
    {@link AutomationSessionTemplate.customizations | automation customizations}.

    The empty object means "supported"; fields are reserved for future
    capture options and limits."""

    model_config = ConfigDict(extra="allow")


class AutomationCapabilities(BaseModel):
    """Automation features supported by this host authority.

    The presence of this object advertises the baseline `ahp-automations://`
    catalogue. Optional fields describe additional host features and
    restrictions.

    Capabilities describe implementation support.
    {@link AutomationEntry.operations} remains authoritative for which
    definition mutations are currently allowed on a particular automation."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    create: AutomationCreateCapability | None = Field(
        default=None,
        description="Present when clients may dispatch {@link AutomationCreateRequestedAction}.",
    )
    schedules: AutomationScheduleCapabilities | None = Field(
        default=None,
        description="Present when definitions may contain {@link AutomationScheduleTrigger | schedule triggers}.",
    )
    run_cancellation: AutomationRunCancellationCapability | None = Field(
        default=None,
        alias="runCancellation",
        description="Present when clients may request cancellation of `pending` or `running`\nautomation runs.",
    )
    run_history_limit: float | None = Field(
        default=None,
        alias="runHistoryLimit",
        description="Maximum terminal entries retained in {@link AutomationEntry.runs}. Active\nruns are not counted toward the limit. Absence means the retention limit is\nimplementation-defined.",
    )
    customizations: AutomationCustomizationsCapability | None = Field(
        default=None,
        description="Present when {@link AutomationSessionTemplate.customizations} may contain\nclient plugins for the host to capture.",
    )


class AutomationRunState(BaseModel):
    """Authoritative state of one subscribed `ahp-automation-run:` resource.

    The run channel owns task-level lifecycle, provenance, and linked-session
    membership. Linked session and chat channels remain authoritative for
    transcripts, tools, interaction requirements, changesets, and per-session
    lifecycle."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    resource: URI = Field(description="URI of this automation-run channel.")
    automation: URI = Field(
        description="Owning `ahp-automation:` URI matching {@link AutomationEntry.resource}."
    )
    origin: AutomationRunOrigin = Field(
        description="Immutable provenance describing how this run was created."
    )
    lifecycle: AutomationRunLifecycle = Field(description="Current or terminal lifecycle.")
    sessions: list[URI] = Field(
        description="Ordered, unique session URIs belonging to this run, each matching\n{@link SessionState.resource}. Entries may represent retries, parallel\nworkers, or delegated attempts.",
    )
    primary_session: URI | None = Field(
        default=None,
        alias="primarySession",
        description="Member of {@link AutomationRunState.sessions} that the host recommends opening first.",
    )
    meta: dict[str, Any] | None = Field(
        default=None, alias="_meta", description="Opaque host-defined run metadata."
    )


class AutomationSessionOrigin(BaseModel):
    """Provenance recorded on a session created for an automation run.

    The links let clients navigate from an ordinary session to the task-level
    run and its durable definition. The session channel remains authoritative
    for this session's transcript, tools, confirmations, and changes."""

    kind: Literal["automation"] = "automation"
    automation: URI = Field(description="Owning {@link AutomationEntry.resource}.")
    run: URI = Field(description="Owning {@link AutomationRunState.resource}.")


class AutomationState(BaseModel):
    """Authoritative automation catalogue exposed on the `ahp-automations://`
    channel.

    A subscription snapshot contains every automation visible to the client.
    Subsequent {@link AutomationSetAction | `automation/set`} and
    {@link AutomationRemovedAction | `automation/removed`} actions keep the
    catalogue synchronized and participate in normal reconnect replay."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    entries: list[AutomationEntry] = Field(
        description="Full automation entries keyed by {@link AutomationEntry.resource}."
    )
    meta: dict[str, Any] | None = Field(
        default=None, alias="_meta", description="Opaque host-defined catalogue metadata."
    )


class AutomationTriggerDefinition(BaseModel):
    """Describes one host-defined event trigger type available for a prospective
    automation session template.

    Trigger definitions are discovery metadata, not durable automation state.
    Hosts may return different definitions for different providers, working
    directories, or session configuration."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: str = Field(description="Stable type id stored in {@link AutomationEventTrigger.type}.")
    title: str = Field(description="Human-readable trigger type name.")
    description: str | None = Field(
        default=None, description="Optional longer explanation of the trigger source."
    )
    events: list[AutomationTriggerEventDefinition] = Field(
        description="Events available for selection. Saved triggers retain their selected event descriptors.",
    )
    config_schema: ConfigSchema | None = Field(
        default=None,
        alias="configSchema",
        description="Optional schema for {@link AutomationEventTrigger.config}.",
    )


class BackgroundWorkBase(BaseModel):
    """Fields common to every {@link BackgroundWork} variant."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Identifier of this entry, unique within the owning chat across all kinds.\nThe host derives it however it likes (for example from the kind plus the\nagent's own task id); consumers MUST treat it as opaque. It is the key for\nthe `chat/backgroundWorkSet` / `chat/backgroundWorkRemoved` upsert\nconvention.",
    )
    label: str = Field(
        description="Human-readable label, such as the command's purpose or the subagent's name."
    )
    started_at: str = Field(
        alias="startedAt", description="ISO 8601 timestamp when the work started."
    )
    meta: dict[str, Any] | None = Field(
        default=None, alias="_meta", description="Provider-specific metadata."
    )


class BaseParams(BaseModel):
    """Base shape every command's params extends.

    `channel` identifies the channel the command targets, mirroring the
    `channel` field on every protocol notification. For commands that operate
    on a specific channel (a session, terminal, or changeset), `channel` is
    that channel's URI. For commands that are connection-level rather than
    channel-scoped (e.g. {@link InitializeParams | `initialize`},
    {@link PingParams | `ping`}, {@link ListSessionsParams | `listSessions`},
    the `resource*` filesystem commands, and {@link AuthenticateParams |
    `authenticate`}), the params type narrows `channel` to the literal
    root URI `'ahp-root://'`.

    This invariant lets implementations route every incoming message —
    request, response, or notification — by inspecting `params.channel`
    without needing to know the per-method param shape."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: URI = Field(description="Channel URI this command targets.")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )


class ChangesetOperationFollowUp(BaseModel):
    """Optional follow-up surfaced by the server after an operation completes —
    a {@link ContentRef} the client can fetch and display.

    Set `external` to `true` to open the content in the user's preferred
    external handler (e.g. browser); otherwise the client is expected to
    surface it inline."""

    content: ContentRef
    external: bool | None = Field(
        default=None, description="When `true`, open in an external handler rather than inline."
    )


class ChangesetOperationTargetResource(BaseModel):
    kind: Literal["resource"] = "resource"
    resource: URI
    side: Literal["before", "after"] | None = None
    nonce: str | None = None


class ChangesetOperationTargetRange(BaseModel):
    kind: Literal["range"] = "range"
    resource: URI
    side: Literal["before", "after"] | None = None
    range: TextRange
    nonce: str | None = None


type ChangesetOperationTarget = Annotated[
    ChangesetOperationTargetResource | ChangesetOperationTargetRange, Field(discriminator="kind")
]
"""Identifies the file or range a {@link ChangesetOperation} should act on.

The `kind` MUST match one of the operation's declared
{@link ChangesetOperation.scopes}.
Clients MAY echo {@link ChangesetFile.nonce} from the displayed file.
If both nonces are present and differ, the host MAY reject the invocation
with {@link AhpErrorCodes.Conflict}; omission on either side adds no nonce
precondition."""


class ChangesetState(BaseModel):
    """Full state for a single changeset, returned when a client subscribes to
    an expanded changeset URI.

    The client already knows the URI it subscribed to, so this state does
    not redundantly carry it (or the catalogue's `id`, `label`, etc.).
    Aggregate counts (`additions`, `deletions`, `files`) are likewise
    omitted: clients trivially compute them from `files[].edit.diff`."""

    status: ChangesetStatus = Field(description="Computation lifecycle.")
    error: ErrorInfo | None = Field(
        default=None, description="Present iff `status === ChangesetStatus.Error`."
    )
    files: list[ChangesetFile] = Field(
        description="Files in this changeset, keyed by {@link ChangesetFile.id}."
    )
    operations: list[ChangesetOperation] | None = Field(
        default=None,
        description="Operations the client may invoke against this changeset. Omit when no\noperations are available.",
    )


class ChannelCreditParams(BaseModel):
    """Reports how much data the receiver has released.

    `consumedBytes` is the total size, in UTF-16 bytes, of the data messages and
    frames that the receiver has released on this subscription. It is a total,
    not an increment, and can be any value up to the amount of data sent; it does
    not need to match the end of a message or frame. The size of a message or
    frame is the size of its complete JSON-RPC text as received.

    The receiver decides when to send credit; for example, after it applies an
    action, after stream data leaves its local buffer, or after it stores a
    frame for reassembly. When outstanding data reaches `windowBytes`, the
    receiver MUST send credit as soon as it is ready to receive more data.

    A sender ignores a value that is not greater than the previous value. The
    protocol does not define what happens when the value is greater than the data
    sent; an implementation can log the error or close the connection.

    Stability: 1.0 - Early development."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: URI = Field(description="The URI of the windowed subscription.")
    consumed_bytes: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(
        alias="consumedBytes",
        description="Total UTF-16 bytes of data messages and frames that the receiver has released.",
    )


class ChannelReceiveLimits(BaseModel):
    """Limits on data that one peer receives on a windowed subscription.

    All sizes are UTF-16 bytes: two bytes for each UTF-16 code unit of a JSON-RPC
    message's complete text, as sent. For a `channel/frame` notification, this
    includes its envelope and escape characters. The same size is used for the
    window, credit, and `maxFrameBytes`. There is no negotiated limit on the
    size of a complete data message. Outstanding data is always less than
    `windowBytes + maxFrameBytes`.

    Stability: 1.0 - Early development."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    window_bytes: Annotated[int, Field(ge=1, le=9007199254740991)] = Field(
        alias="windowBytes",
        description="The target amount of outstanding data. This is a soft target.\nThe sender MUST NOT send a data message or frame while outstanding data\nis equal to or greater than this value. The last message or frame sent\nbefore the window is full can go past it, so a message that fits within\n`maxFrameBytes` can be sent whole even when it is larger than the\nremaining credit.",
    )
    max_frame_bytes: Annotated[int, Field(ge=1024, le=9007199254740991)] = Field(
        alias="maxFrameBytes",
        description="The largest JSON-RPC message that the sender can send for a data message.\nThis is a hard limit, and MUST be at least 1024. For a `channel/frame`\nnotification, it includes the envelope and escape characters. A larger data\nmessage MUST be split into smaller messages or sent in frames.",
    )


class SubscriptionFlowControlOptions(BaseModel):
    """A client's offer of windowed delivery.

    Stability: 1.0 - Early development."""

    receive: ChannelReceiveLimits = Field(
        description="The largest limits that the client accepts for data that it receives. The\nserver MAY accept lower values, and MUST NOT accept higher values.",
    )


class ChannelDeliveryResumeParams(BaseModel):
    """One windowed subscription that the client wants to keep after reconnection.

    Stability: 1.0 - Early development."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: URI = Field(description="The URI of the windowed subscription.")
    flow_control: SubscriptionFlowControlOptions = Field(
        alias="flowControl",
        description="The client's offer of limits for the new connection, as in `subscribe`.\nThe subscription's counters start at zero on the new connection.",
    )
    last_applied_server_seq: Annotated[int, Field(ge=0, le=9007199254740991)] | None = Field(
        default=None,
        alias="lastAppliedServerSeq",
        description="The `serverSeq` of the last action or observed state that the client\napplied, or kept for processing, on this channel. Parsing an action is not enough. Required for\nreplay recovery; absent for channels that resume only with new data.",
    )


class ChannelDeliveryResumeOptions(BaseModel):
    """Windowed subscriptions that the client wants to keep after reconnection.

    Stability: 1.0 - Early development."""

    items: list[ChannelDeliveryResumeParams]


class ChannelFlowControl(BaseModel):
    """The limits that the server accepted for a windowed subscription.

    The client ID and channel URI identify the subscription. All counters start at
    zero when the subscription starts.

    Stability: 1.0 - Early development."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    client_receive: ChannelReceiveLimits = Field(
        alias="clientReceive", description="Limits for data that the server sends to the client."
    )
    host_receive: ChannelReceiveLimits = Field(
        alias="hostReceive", description="Limits for data that the client sends to the server."
    )


type ChannelRecoveryKind = Literal["snapshot", "replay", "live"]
"""How the server resumes sending data on a windowed subscription after
reconnection."""


class ResumedChannelSubscription(BaseModel):
    """A windowed subscription that the server kept after reconnection.

    The subscription's counters start at zero on the new connection. If a
    channel that the client requested is not in the result, the subscription was
    not kept. The client discards the old subscription and, for a byte stream,
    closes the stream.

    Stability: 1.0 - Early development."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: URI = Field(description="The URI of the windowed subscription.")
    flow_control: ChannelFlowControl = Field(
        alias="flowControl",
        description="The limits that the server accepted for the new connection, as in a\n`subscribe` result. The server MAY lower the limits that the client offered\nin its request, and MUST NOT raise them.",
    )
    recovery: ChannelRecoveryKind = Field(description="How the server resumes sending data.")


class ChannelDeliveryResumeResult(BaseModel):
    """Windowed subscriptions that the server kept after reconnection.

    A requested channel that is not listed was not kept. For each kept
    subscription, both peers start their counters at zero on the new connection,
    and credit counts only data received on that connection. Sequence numbers
    decide what is sent again.

    Stability: 1.0 - Early development."""

    items: list[ResumedChannelSubscription]


class ChannelFrameParams(BaseModel):
    """One frame of a data message on a windowed subscription.

    A sender uses frames when a data message is larger than
    `maxFrameBytes`, and to let subscriptions take turns so that one busy
    subscription does not hold up the whole connection. It serializes the message
    to JSON text, divides the text into pieces, and sends each piece in order. The
    receiver joins the `data` strings and parses the result only after it receives
    the frame with `final: true`.

    Frames MUST NOT be empty and MUST NOT divide a UTF-16 surrogate pair. The
    channel inside the joined message MUST match `channel`. For each subscription
    and direction, only one framed message can be in progress. Control
    messages, requests, and responses MUST NOT be sent in frames.

    Each frame counts against the window when it is sent, by the size of the
    complete `channel/frame` message, including its envelope and escape
    characters. If the window becomes full partway through a message, the sender
    waits for credit before it sends the next frame.

    Stability: 1.0 - Early development."""

    channel: URI = Field(description="The URI of the windowed subscription.")
    data: Annotated[str, Field(min_length=1)] = Field(
        description="The next piece of the serialized JSON-RPC message."
    )
    final: bool | None = Field(
        default=None,
        description="`true` on the last frame of the message. Absent or `false` on other frames.",
    )


class RootConfigState(BaseModel):
    """Live agent-host configuration metadata.

    The schema describes the available configuration properties and the values
    contain the current value for each resolved property."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    schema_: ConfigSchema = Field(
        alias="schema", description="JSON Schema describing available configuration properties"
    )
    values: dict[str, Any] = Field(description="Current configuration values")


class RootState(BaseModel):
    """Global state shared with every client subscribed to `ahp-root://`."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    agents: list[AgentInfo] = Field(description="Available agent backends and their models")
    active_sessions: float | None = Field(
        default=None,
        alias="activeSessions",
        description="Number of active (non-disposed) sessions on the server",
    )
    terminals: list[TerminalInfo] | None = Field(
        default=None,
        description="Known terminals on the server. Subscribe to individual terminal URIs for full state.",
    )
    config: RootConfigState | None = Field(
        default=None, description="Agent host configuration schema and current values"
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional implementation-defined metadata about the agent host itself.\n\nClients MAY look for well-known keys here to provide enhanced UI.",
    )


type SessionOrigin = AutomationSessionOrigin
"""Durable provenance for sessions created by a higher-level AHP workflow."""


class ProjectInfo(BaseModel):
    """Server-owned project metadata for a session."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    uri: URI = Field(description="Project URI")
    display_name: str = Field(alias="displayName", description="Human-readable project name")


type SessionLifecycle = Literal["creating", "ready", "failed"]
"""Session initialization state."""


class SessionConfigState(BaseModel):
    """Live session configuration metadata.

    The schema describes the available configuration properties and the values
    contain the current value for each resolved property."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    schema_: SessionConfigSchema = Field(
        alias="schema", description="JSON Schema describing available configuration properties"
    )
    values: dict[str, Any] = Field(description="Current configuration values")


class SessionState(BaseModel):
    """Full state for a single session, loaded when a client subscribes to the session's URI.

    Inlines (denormalizes) every {@link SessionMetadata} field directly onto
    itself so subscribers receive one flat object instead of a nested summary.
    The lightweight catalog representation is {@link SessionSummary}, surfaced on
    the root channel; the host keeps the two in sync via
    `root/sessionSummaryChanged`."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    provider: str = Field(description="Agent provider ID")
    title: str = Field(description="Session title")
    status: SessionStatus = Field(description="Current session status")
    activity: str | None = Field(
        default=None,
        description="Human-readable description of what the session is currently doing",
    )
    origin: SessionOrigin | None = Field(
        default=None,
        description="Durable {@link AutomationSessionOrigin}, when an automation run created this session.",
    )
    project: ProjectInfo | None = Field(
        default=None, description="Server-owned project for this session"
    )
    working_directories: list[URI] | None = Field(
        default=None,
        alias="workingDirectories",
        description="The working directories the session's agent has tool access to, as\nmaintained by working-directory actions. Directories are equal peers except\nwhen the agent advertises\n{@link MultipleWorkingDirectoriesCapability.immutablePrimary} without\n{@link MultipleWorkingDirectoriesCapability.primaryReplacement} (the first\nentry is then a fixed process root), or advertises `primaryReplacement`\n(the first entry is a protected, replaceable primary slot). Individual chats\nMAY restrict to a subset via\n{@link ChatSummary.workingDirectories | their own `workingDirectories`}; a\nchat that sets none operates against this full set.",
    )
    annotations: AnnotationsSummary | None = Field(
        default=None,
        description="Lightweight summary of this session's inline annotations channel\n(`ahp-annotations:/<uuid>`). Surfaced so badge UI can render\nannotation / entry counts without subscribing. Absent when the session\ndoes not expose an annotations channel.",
    )
    lifecycle: SessionLifecycle = Field(description="Session initialization state")
    creation_error: ErrorInfo | None = Field(
        default=None, alias="creationError", description="Error details if creation failed"
    )
    server_tools: list[ToolDefinition] | None = Field(
        default=None,
        alias="serverTools",
        description="Tools provided by the server (agent host) for this session",
    )
    active_clients: list[SessionActiveClient] = Field(
        alias="activeClients",
        description="The clients currently providing tools and interactive capabilities to this\nsession. If multiple tools or customizations are provided by the same\nactive client, an agent host MAY deduplicate them when exposed to a model,\nwith a preference given to the client that started the turn.\n\nMembership is host-managed: clients add (or refresh) themselves with\n`session/activeClientSet`, and the host removes them with\n`session/activeClientRemoved` when they unsubscribe, disconnect without\nreconnecting in time, or reconnect without resubscribing to the session.",
    )
    chats: list[ChatSummary] = Field(
        description="Catalog of chats in this session.\n\nOrder is host-authoritative and durable. Catalog order is independent of\n`defaultChat`.",
    )
    default_chat: URI | None = Field(
        default=None,
        alias="defaultChat",
        description="The chat that receives input when the user addresses the session without\nselecting a specific chat. This routing designation does not determine the\nchat's catalog position. Hosts MAY change it over the session's lifetime.",
    )
    config: SessionConfigState | None = Field(
        default=None, description="Session configuration schema and current values"
    )
    customizations: list[Customization] | None = Field(
        default=None,
        description="Top-level customizations active in this session.\n\nAlways one of the {@link Customization} variants:\n\n- Container customizations ({@link PluginCustomization},\n  {@link DirectoryCustomization}) whose children — agents, skills,\n  prompts, rules, hooks, MCP servers — live in each container's\n  {@link ContainerCustomizationBase.children | `children`} array.\n- Top-level {@link McpServerCustomization} entries the host\n  surfaces directly (for example a globally-configured MCP server\n  that isn't bundled in a plugin or directory). MCP servers may\n  also appear as children of a container, and may serve skills in\n  their own {@link McpServerCustomization.children | `children`} array.\n\nClient-published plugins arrive via\n{@link SessionActiveClient.customizations | `activeClients[].customizations`}\nand the host propagates them into this list (typically with the\ncontainer's `clientId` set and `children` populated). Clients\npublish in container shape only; bare MCP servers at the top level\nare server-originated.",
    )
    changesets: list[Changeset] | None = Field(
        default=None,
        description="Catalogue of changesets the server can produce for this session. Each\nentry advertises a subscribable view of file changes (uncommitted,\nsession-wide, per-turn, etc.) and the URI template the client expands\nbefore subscribing. See {@link Changeset} for the full shape and\n{@link /guide/changesets | Changesets} for an overview of the model.",
    )
    input_needed: list[SessionInputRequest] | None = Field(
        default=None,
        alias="inputNeeded",
        description="Outstanding input the session is blocked on, aggregated across every chat\nso a client can discover and answer it from the session channel alone,\nwithout subscribing to individual chats.\n\nEach entry is self-sufficient: it carries the owning chat's URI plus every\nidentifier the client needs to respond. A client answers by dispatching the\nordinary `chat/*` action to that chat's channel — see\n{@link SessionInputRequest} for the per-variant response path. A list\nholding any entry other than\n{@link SessionInputRequestKind.ToolClientExecution} implies\n{@link SessionStatus.InputNeeded} on {@link SessionSummary.status};\nclient-execution entries are work delegated to a client rather than a\nprompt, so they leave the session's activity unchanged.\n\nHost-managed: the host upserts entries with `session/inputNeededSet` as\nchats raise requests and removes them with `session/inputNeededRemoved`\nonce the underlying request resolves.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this session.\n\nClients MAY look for well-known keys here to provide enhanced UI.\nFor example, a `git` key may provide extra git metadata about the session's\nworking directories.",
    )


class TerminalUnclassifiedPart(BaseModel):
    """Unstructured terminal output — content before, between, or after commands,
    or from terminals that do not support command detection."""

    type: Literal["unclassified"] = "unclassified"
    value: str = Field(
        description="Accumulated VT output. Appended to by `terminal/data` when no command is executing.",
    )


class TerminalCommandPart(BaseModel):
    """A single command: its command line and the output it produced.

    While `isComplete` is false the command is still executing; `output` grows
    as `terminal/data` actions arrive. At `terminal/commandFinished` the part
    is mutated in-place with `isComplete: true` and the completion metadata."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    type: Literal["command"] = "command"
    command_id: str = Field(
        alias="commandId",
        description="Stable id matching the `commandId` on the corresponding\n`terminal/commandExecuted` and `terminal/commandFinished` actions.",
    )
    command_line: str = Field(
        alias="commandLine", description="The command line submitted to the shell."
    )
    output: str = Field(
        description="Accumulated VT output. Appended to by `terminal/data` while `isComplete`\nis false. Shell integration escape sequences are stripped by the server.",
    )
    timestamp: float = Field(
        description="Unix timestamp (ms) when execution started, as reported by the server."
    )
    is_complete: bool = Field(alias="isComplete", description="Whether the command has finished.")
    exit_code: float | None = Field(
        default=None,
        alias="exitCode",
        description="Shell exit code. Set at completion. `undefined` if unknown.",
    )
    duration_ms: float | None = Field(
        default=None,
        alias="durationMs",
        description="Wall-clock duration in milliseconds. Set at completion.",
    )


type TerminalContentPart = Annotated[
    TerminalUnclassifiedPart | TerminalCommandPart, Field(discriminator="type")
]
"""A content part within terminal output."""


class TerminalState(BaseModel):
    """Full state for a single terminal, loaded when a client subscribes to the terminal's URI."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    title: str = Field(description="Human-readable terminal title")
    cwd: URI | None = Field(
        default=None, description="Current working directory of the terminal process"
    )
    cols: float | None = Field(default=None, description="Terminal width in columns")
    rows: float | None = Field(default=None, description="Terminal height in rows")
    content: list[TerminalContentPart] = Field(
        description="Typed content parts, replacing the flat `content: string`.\n\nNaive consumers that only need the raw VT stream can reconstruct it with:\n  `content.map(p => p.type === 'command' ? p.output : p.value).join('')`\n\nConsumers that need command boundaries can filter by part type.",
    )
    lifecycle: TerminalLifecycleState = Field(description="Current terminal process lifecycle.")
    claim: TerminalClaim = Field(description="Who currently holds this terminal")
    supports_command_detection: bool | None = Field(
        default=None,
        alias="supportsCommandDetection",
        description="Whether this terminal emits `terminal/commandExecuted` and\n`terminal/commandFinished` actions and populates `command`-typed parts.\n\nClients MUST check this flag before relying on command detection.\nDo NOT use the presence of a `command` part as a feature flag — parts\nare absent in the normal idle state.",
    )
    is_pty: bool | None = Field(
        default=None,
        alias="isPty",
        description="Whether this terminal-style resource is backed by a pseudoterminal.\nWhen `false`, output is plain text and clients do not need to parse\nVT sequences.",
    )


class ResourceWatchStateExcludes(BaseModel):
    """Optional glob patterns or paths relative to `root` to exclude from
    change reporting."""

    items: list[str]


class ResourceWatchStateIncludes(BaseModel):
    """Optional glob patterns or paths relative to `root` to restrict
    change reporting to. Omit to report every change under `root`
    subject to `excludes`."""

    items: list[str]


class ResourceWatchState(BaseModel):
    """Full state for a single resource watch, returned when a client subscribes
    to an `ahp-resource-watch:` URI.

    Watches are otherwise stateless: the watcher exists to deliver
    {@link ResourceWatchChangedAction} events. The state carries only the
    descriptor of what is being watched so a re-subscribing client can
    recover the watch configuration after reconnecting."""

    root: URI = Field(
        description="The URI being watched. For recursive watches this is the root of the\nsubtree; for non-recursive watches this is the single file or\ndirectory.",
    )
    recursive: bool = Field(
        description="`true` if the watcher reports changes for descendants of `root`;\n`false` if it only reports changes to `root` itself (and, when\n`root` is a directory, its direct children).",
    )
    excludes: ResourceWatchStateExcludes | None = Field(
        default=None,
        description="Optional glob patterns or paths relative to `root` to exclude from\nchange reporting.",
    )
    includes: ResourceWatchStateIncludes | None = Field(
        default=None,
        description="Optional glob patterns or paths relative to `root` to restrict\nchange reporting to. Omit to report every change under `root`\nsubject to `excludes`.",
    )


class ChatConfigState(BaseModel):
    """A chat's configuration. `values` holds the chat's `chatMutable` properties
    of the effective schema. For a chat without its own `schema`, other
    properties are session-wide and come from the session's config; a chat with
    its own `schema` does not use the session's config. It does not inherit
    from the session: a chat's `values` change only through
    `chat/configChanged` on the chat.

    Only `chatMutable` properties can be changed with `chat/configChanged`;
    hosts reject other keys. Hosts set the initial `values` when they create
    the chat. When the session has a config, hosts set `config` on every chat."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    schema_: SessionConfigSchema | None = Field(
        default=None,
        alias="schema",
        description="Config schema for this chat's `chatMutable` properties. Absent means the\nsession's schema. Hosts set it, as the chat's own schema, when the chat's\n{@link ChatState.provider | agent provider} differs from the session's; when\npresent, clients use it instead of the session's schema.\n\nStability: 1.0 - Early development.",
    )
    values: dict[str, Any] = Field(
        description="The chat's values for the `chatMutable` properties of the effective\nschema, keyed by property id. A missing key takes that property's\n`default`.",
    )


class PendingMessage(BaseModel):
    """A message queued for future delivery to the agent.

    Steering messages are injected into the current turn mid-flight.
    Queued messages are automatically started as new turns after the
    current turn naturally finishes."""

    id: str = Field(description="Unique identifier for this pending message")
    kind: PendingMessageKind | None = Field(
        default=None, description="Delivery kind, defaults to {@link PendingMessageKind.Queued}."
    )
    message: Message = Field(description="The queued or steering message")


class ChatState(BaseModel):
    """Full state for a single chat, loaded when a client subscribes to the chat's
    URI.

    The lightweight catalog representation of a chat is {@link ChatSummary},
    carried in {@link SessionState.chats | `SessionState.chats`}. `ChatState`
    **denormalizes** every {@link ChatSummary} field directly onto itself so
    subscribers receive one flat object instead of having to merge a nested
    `summary` sub-object. Producers MUST keep the two representations
    consistent: any change to the inlined fields below SHOULD also be
    announced on the parent session via the matching
    {@link SessionChatUpdatedAction | `session/chatUpdated`} action."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    resource: URI = Field(description="Chat URI")
    title: str = Field(description="Chat title")
    status: SessionStatus = Field(description="Current chat status (reuses SessionStatus shape)")
    activity: str | None = Field(
        default=None, description="Human-readable description of what the chat is currently doing"
    )
    modified_at: str = Field(
        alias="modifiedAt",
        description='Last modification timestamp (ISO 8601, e.g. `"2025-03-10T18:42:03.123Z"`)',
    )
    changes: ChangesSummary | None = Field(
        default=None,
        description="Aggregate summary of file changes associated with this chat. Servers may\npopulate this to give clients a quick at-a-glance view of the chat's\nfootprint without requiring the client to subscribe to a changeset.",
    )
    origin: ChatOrigin | None = Field(default=None, description="How this chat came into existence")
    movable: bool | None = Field(
        default=None,
        description="Whether this chat is eligible to be the source of `moveChat`, including\nsame-session ordering.\n\nThe host is authoritative. Absence means `false`. A `true` value does not\nguarantee that a particular request will succeed. A chat referenced by its\nowning session's `defaultChat` MUST NOT be movable.",
    )
    interactivity: ChatInteractivity | None = Field(
        default=None,
        description="How the user can interact with this chat. See {@link ChatInteractivity}.\n\nSupports agent-team patterns where worker chats are read-only or hidden.\nAbsence defaults to {@link ChatInteractivity.Full} for backward\ncompatibility.",
    )
    provider: str | None = Field(
        default=None,
        description="Agent provider ID backing this chat. Absent means the session's\n{@link SessionMetadata.provider | agent provider}; hosts set it when it\ndiffers. The chat's agent provider never changes, but `provider` is\nreported relative to its session, so `chat/moved` may set or clear it.\n`session/chatUpdated` does not carry it. Forks and side chats use the\nsource chat's agent provider.\n\nStability: 1.0 - Early development.",
    )
    working_directories: list[URI] | None = Field(
        default=None,
        alias="workingDirectories",
        description="The subset of the session's\n{@link SessionState.workingDirectories | `workingDirectories`} that this\nchat's agent has tool access to. Every entry MUST be present in the owning\nsession's `workingDirectories`; servers MUST reject a\n`chat/workingDirectorySet` action that violates this constraint.\n\nWhen absent, the chat inherits the full session set. When present but empty\n(not recommended), the chat has no working-directory tool access at all.\n\nDispatch `chat/workingDirectorySet` / `chat/workingDirectoryRemoved` to\nupdate the subset on a running chat.",
    )
    changesets: list[Changeset] | None = Field(
        default=None,
        description="Catalogue of changesets the server can produce for this chat. Each entry\nadvertises a subscribable view of file changes scoped to the chat's\neffective working directories and the URI template the client expands\nbefore subscribing. See {@link Changeset} for the full shape and\n{@link /guide/changesets | Changesets} for an overview of the model.\n\nThis catalogue is intentionally absent from {@link ChatSummary}; clients\nobtain it by subscribing to the chat channel.",
    )
    background_work: list[BackgroundWork] | None = Field(
        default=None,
        alias="backgroundWork",
        description="Work running in the background for this chat, such as shells and\nsubagents. Only active work is listed: hosts remove an entry once the work\nends. An entry may have been started by an earlier turn rather than the\n{@link ChatState.activeTurn | activeTurn}.\n\nLike {@link ChatState.changesets | changesets}, this is intentionally\nabsent from {@link ChatSummary}; clients obtain it by subscribing to the\nchat channel.",
    )
    canvases: list[CanvasReference] | None = Field(
        default=None,
        description="Live canvases currently exposed by this chat.\n\nEntries intentionally contain only subscribable channel references.\nClients subscribe to each resource for the experimental presentation\nstate, including its current live source URL.",
    )
    config: ChatConfigState | None = Field(
        default=None, description="This chat's configuration. See {@link ChatConfigState}."
    )
    turns: list[Turn] = Field(description="Completed turns")
    turns_next_cursor: str | None = Field(
        default=None,
        alias="turnsNextCursor",
        description="Cursor for loading older completed turns into this chat state.\n\nPresence means `turns` is a tail window and more historical turns are\navailable. Pass this opaque cursor to `fetchTurns`; the host MUST insert\nthe loaded turns into state and update or clear this cursor before\nresponding. Absence means the state contains all retained turns.",
    )
    active_turn: ActiveTurn | None = Field(
        default=None, alias="activeTurn", description="Currently in-progress turn"
    )
    steering_message: PendingMessage | None = Field(
        default=None,
        alias="steeringMessage",
        description="Legacy steering input retained only when reading old snapshots.",
    )
    queued_messages: list[PendingMessage] | None = Field(
        default=None,
        alias="queuedMessages",
        description="Pending messages of both kinds, in host acceptance order unless explicitly\nreordered.\n\nThis raw order is not consumption priority. UIs SHOULD group steering\nmessages before queued messages, preserving relative order within each\ngroup without changing the underlying array.",
    )
    draft: Message | None = Field(
        default=None,
        description="The user's in-progress draft input for this chat — the message they are\ncomposing but have not sent yet, including its\n{@link Message.model | model} / {@link Message.agent | agent} selection\nand attachments.\n\nClients MAY periodically sync their local input state into this field so\na draft survives reloads and is visible to other clients viewing the same\nchat. Eager syncing is **not** required — clients SHOULD debounce and MAY\nsync only at convenient points. When presenting input UI for an existing\nchat, clients SHOULD use any `draft` to initialize their input state.\nCleared (set to `undefined`) once the message is sent.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this chat.",
    )


class EmptyState(BaseModel):
    """The state of a channel that has no state fields, such as a telemetry
    channel. It is always the empty object `{}`.

    Every windowed subscription starts with a snapshot, including subscriptions
    to these channels, so a channel can gain state fields in a later revision
    without changing how windowed subscriptions start. With ordinary delivery,
    the server MAY omit a snapshot whose state is an `EmptyState`.

    Stability: 1.0 - Early development."""

    model_config = ConfigDict(extra="allow")


class Snapshot(BaseModel):
    """A point-in-time snapshot of a subscribed resource's state, returned by
    `initialize`, `reconnect`, and `subscribe`, or sent in `channel/snapshot`."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    resource: URI = Field(
        description="The subscribed channel URI (e.g. `ahp-root://`, `ahp-session:/<uuid>`, `ahp-chat:/<uuid>`, or `ahp-canvas:/<uuid>`)",
    )
    state: (
        RootState
        | SessionState
        | TerminalState
        | ChangesetState
        | ResourceWatchState
        | AnnotationsState
        | ChatState
        | CanvasState
        | AutomationState
        | AutomationRunState
        | EmptyState
    ) = Field(
        description="The current state of the resource. A channel with no state fields, such as a\ntelemetry channel, has an {@link EmptyState}. Later protocol versions can add\nnew kinds of state; a client MUST NOT fail on a state that it does not\nrecognize, and ignores that snapshot.",
    )
    from_seq: float = Field(
        alias="fromSeq",
        description="The `serverSeq` at which this snapshot was taken. Subsequent actions will have `serverSeq > fromSeq`.",
    )


class ChannelSnapshotParams(BaseModel):
    """Sends the state of a channel to a windowed subscription.

    On a windowed subscription, the `subscribe` result does not contain a
    snapshot. The server sends this notification instead. It MUST be the first
    data message that the server sends on every windowed subscription, and the
    first after `snapshot` recovery. If it is sent in frames, this applies to
    the joined message. Data messages after it are changes to this state, or new
    data for the channel. For a channel whose state has no fields,
    `snapshot.state` is an {@link EmptyState} and `snapshot.fromSeq` is the
    server's current `serverSeq`.

    This is a data message that counts against the window. The server can send it
    in `channel/frame` notifications, and MUST do so if it is larger than
    `maxFrameBytes`. `snapshot.resource` MUST be the same as `channel`.

    The server does not send this notification on ordinary subscriptions.

    Stability: 1.0 - Early development."""

    channel: URI = Field(description="The URI of the windowed subscription.")
    snapshot: Snapshot = Field(description="The channel's state.")


type ChatAction = (
    ChatTurnStartedAction
    | ChatDeltaAction
    | ChatResponsePartAction
    | ChatToolCallStartAction
    | ChatToolCallDeltaAction
    | ChatToolCallReadyAction
    | ChatToolCallConfirmedAction
    | ChatToolCallCompleteAction
    | ChatToolCallResultConfirmedAction
    | ChatToolCallContentChangedAction
    | ChatToolCallAuthRequiredAction
    | ChatToolCallAuthResolvedAction
    | ChatTurnCompleteAction
    | ChatTurnCancelledAction
    | ChatErrorAction
    | ChatTurnResumeAction
    | ChatActivityChangedAction
    | ChatBackgroundWorkSetAction
    | ChatBackgroundWorkRemovedAction
    | ChatMovableChangedAction
    | ChatChangesetsChangedAction
    | ChatCanvasesChangedAction
    | ChatWorkingDirectorySetAction
    | ChatWorkingDirectoryRemovedAction
    | ChatUsageAction
    | ChatReasoningAction
    | ChatTruncatedAction
    | ChatTurnsLoadedAction
    | ChatPendingMessageSetAction
    | ChatPendingMessageRemovedAction
    | ChatQueuedMessagesReorderedAction
    | ChatDraftChangedAction
    | ChatIsReadChangedAction
    | ChatIsArchivedChangedAction
    | ChatConfigChangedAction
    | ChatMovedAction
    | ChatInputRequestedAction
    | ChatInputAnswerChangedAction
    | ChatInputCompletedAction
)


class ChatInputQuestionBase(BaseModel):
    id: str = Field(description="Stable question identifier used as the key in `answers`")
    title: str | None = Field(default=None, description="Short display title")
    message: str = Field(description="Prompt shown to the user")
    required: bool | None = Field(
        default=None, description="Whether the user must answer this question to accept the request"
    )


class ChatMoveToSessionDestination(BaseModel):
    """Moves a chat within or into an existing session."""

    kind: Literal["session"] = Field(default="session", description="Discriminant")
    session: URI = Field(description="Destination session URI.")
    after: URI | None = Field(
        default=None,
        description="Chat after which to place the requested chat.\n\nThe anchor MUST be a different chat in the destination session. When\nomitted, the requested chat is placed at the beginning of the catalog.",
    )


class ChatMoveToNewSessionDestination(BaseModel):
    """Moves a top-level chat subtree into a newly allocated session."""

    kind: Literal["newSession"] = Field(default="newSession", description="Discriminant")


type ChatMoveDestination = Annotated[
    ChatMoveToSessionDestination | ChatMoveToNewSessionDestination, Field(discriminator="kind")
]
"""Identifies the destination of an atomic chat move."""


class ForkChatSource(BaseModel):
    """Copies source history through a completed turn into the new chat."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    kind: Literal["fork"] = Field(default="fork", description="Discriminant")
    chat: URI = Field(description="URI of the existing source chat.")
    turn_id: str = Field(
        alias="turnId",
        description="Completed turn identifier in the source chat.\n\nContent through this turn is copied into the new chat's visible `turns`.",
    )


class SideChatSource(BaseModel):
    """Supplies source context to a new side chat without copying it into the side
    chat's visible history."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    kind: Literal["sideChat"] = Field(default="sideChat", description="Discriminant")
    chat: URI = Field(description="URI of the existing source chat.")
    turn_id: str = Field(
        alias="turnId",
        description="Stable source-turn identifier in the source chat.\n\nHosts resolve this id against the source chat's current `activeTurn` or its\nretained `turns` when accepting `createChat`. If it names the current\nactive turn, the host snapshots the source chat's retained history plus\nthat turn's current user message and any partial assistant response already\navailable. Once that turn later becomes historical, it is still referenced\nby this same identifier.",
    )
    selection: SideChatSelection | None = Field(
        default=None,
        description="Optional immutable selected-text snapshot to carry into the created side\nchat's origin.\n\nWhen present, the host MUST snapshot and preserve this exact selection when\nit accepts `createChat`; later source-turn deltas do not alter it.",
    )


type ChatSource = Annotated[ForkChatSource | SideChatSource, Field(discriminator="kind")]
"""Identifies a source chat for a new chat."""


class ChildCustomizationBase(BaseModel):
    """Fields shared by the leaf child customizations that live inside a container
    (or, for skills, an MCP server) — {@link AgentCustomization}, {@link SkillCustomization},
    {@link PromptCustomization}, {@link RuleCustomization}, and
    {@link HookCustomization}.

    {@link McpServerCustomization} is also a child but does not extend this
    base because it can appear as a top-level customization too."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Session-unique opaque identifier. Used by every action that targets a\nspecific customization. Minted by whoever publishes the customization\n(typically the agent host).",
    )
    uri: URI = Field(
        description="Source URI for this customization. A plugin URL, a file URI, or a\ndirectory URI.\n\nFor declarations that live inside a larger file — e.g. an MCP\nserver declared inline in a `plugins.json` manifest — `uri` points\nto the containing file and {@link CustomizationBase.range | `range`}\nnarrows it to the declaration's span.",
    )
    name: str = Field(description="Human-readable name.")
    icons: list[Icon] | None = Field(default=None, description="Icons for UI display.")
    range: TextRange | None = Field(
        default=None,
        description="Optional span within {@link CustomizationBase.uri | `uri`} when this\ncustomization is a subset of a larger file (for example, one entry\nin an inline `mcpServers` block of a `plugins.json` manifest).\nAbsent when the customization covers the whole resource.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this customization.\n\nMirrors the MCP `_meta` convention. Optional and opaque to the\nprotocol; producers and consumers agree on its contents\nout-of-band.",
    )
    enabled: bool | None = Field(
        default=None,
        description="Whether this child is individually enabled. Absent means enabled, so a\nproducer only needs to set it to surface a child that exists but is\nturned off on its own.\n\nThis flag is independent of the parent container's: the **effective**\nenabled state of a plugin child is the plugin's derived enabled value and\n`(child.enabled ?? true)`, so a disabled plugin disables every child\nregardless of each child's own flag. A directory child instead uses the\ndirectory's `enabled` value and its own flag. An MCP-served skill uses the\nserver's effective enabled value and its own flag.\n\nA child is turned on or off by id with\n{@link SessionCustomizationToggledAction | `session/customizationToggled`}.",
    )


class ClientCapabilities(BaseModel):
    """Optional capabilities a client declares during `initialize`.

    Each field is a presence flag: an empty object `{}` means "supported",
    absence means "not supported". Sub-fields on individual capabilities
    are reserved for future per-capability options."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    mcp_apps: dict[str, Any] | None = Field(
        default=None,
        alias="mcpApps",
        description="Client can render\n[MCP Apps](https://github.com/modelcontextprotocol/ext-apps) — i.e.\nit can host the View sandbox, run the `ui/*` protocol against it,\nand forward `mcp://`-channel traffic on the App's behalf.\n\nHosts SHOULD only populate\n{@link McpServerCustomization.mcpApp | `McpServerCustomization.mcpApp`}\n(and expose the corresponding\n{@link McpServerCustomization.channel | `mcp://` channel}) when this\ncapability is declared. Clients that omit it MUST treat\nApp-bearing tool calls as ordinary MCP tool calls.",
    )


class CompletionItem(BaseModel):
    """A single completion item returned by the `completions` command.

    When the user accepts an item, the client SHOULD:
    1. Replace the range `[rangeStart, rangeEnd)` in the input with `insertText`
       (or insert `insertText` at the cursor when the range is omitted).
    2. Associate the item's `attachment` with the resulting {@link Message}."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    insert_text: str = Field(
        alias="insertText",
        description="The text inserted into the input when this item is accepted.",
    )
    range_start: float | None = Field(
        default=None,
        alias="rangeStart",
        description="If defined, the start of the range in the input's `text` that is replaced\nby `insertText`. The range is the half-open interval\n`[rangeStart, rangeEnd)` of character offsets, measured in UTF-16 code\nunits.\n\nWhen omitted, the client SHOULD insert `insertText` at the cursor.\n\nNote: this range refers to positions in the *current* input. The\nattachment's own `rangeStart`/`rangeEnd` (when present) refer to\npositions in the final {@link Message.text} after the item is\naccepted.",
    )
    range_end: float | None = Field(
        default=None,
        alias="rangeEnd",
        description="The end of the range in the input's `text` that is replaced by\n`insertText`. See {@link rangeStart}.",
    )
    attachment: MessageAttachment = Field(
        description="The attachment associated with this completion item."
    )


type CompletionItemKind = Literal["userMessage"]
"""The kind of completion items being requested."""


class CompletionsParams(BaseModel):
    """Requests completion items for a partially-typed input (e.g. a user message
    the user is currently composing). Used to power `@`-mention pickers,
    file/symbol references, and similar inline-completion experiences.

    Servers SHOULD treat this command as best-effort and return promptly. The
    client SHOULD debounce calls to avoid flooding the server with requests on
    every keystroke."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: URI = Field(description="The chat URI the completion is being requested for.")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    kind: CompletionItemKind = Field(
        default="userMessage", description="What kind of completion is being requested."
    )
    text: str = Field(
        description="The complete text of the input being completed (e.g. the full user\nmessage text typed so far).",
    )
    offset: float = Field(
        description="The character offset within `text` at which the completion is requested,\nmeasured in UTF-16 code units. MUST satisfy `0 <= offset <= text.length`.",
    )


class CompletionsResult(BaseModel):
    """Result of the `completions` command."""

    items: list[CompletionItem] = Field(
        description="The completion items, in the order the server suggests displaying them."
    )


class ContainerCustomizationBase(BaseModel):
    """Fields shared by container customizations."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Session-unique opaque identifier. Used by every action that targets a\nspecific customization. Minted by whoever publishes the customization\n(typically the agent host).",
    )
    uri: URI = Field(
        description="Source URI for this customization. A plugin URL, a file URI, or a\ndirectory URI.\n\nFor declarations that live inside a larger file — e.g. an MCP\nserver declared inline in a `plugins.json` manifest — `uri` points\nto the containing file and {@link CustomizationBase.range | `range`}\nnarrows it to the declaration's span.",
    )
    name: str = Field(description="Human-readable name.")
    icons: list[Icon] | None = Field(default=None, description="Icons for UI display.")
    range: TextRange | None = Field(
        default=None,
        description="Optional span within {@link CustomizationBase.uri | `uri`} when this\ncustomization is a subset of a larger file (for example, one entry\nin an inline `mcpServers` block of a `plugins.json` manifest).\nAbsent when the customization covers the whole resource.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this customization.\n\nMirrors the MCP `_meta` convention. Optional and opaque to the\nprotocol; producers and consumers agree on its contents\nout-of-band.",
    )
    client_id: str | None = Field(
        default=None,
        alias="clientId",
        description="`clientId` of the client that contributed this container. Absent for\nserver-originated entries.",
    )
    load: CustomizationLoadState | None = Field(
        default=None,
        description="Host-reported load state. Absent means the host has not yet reported\na load state for this container.",
    )
    children: list[ChildCustomization] | None = Field(
        default=None,
        description="Children discovered inside this container.\n\nAbsent means the host has not parsed this container yet. An empty\narray means the host parsed the container and it contributes\nnothing.",
    )


type ContentEncoding = Literal["base64", "utf-8"]
"""Encoding of fetched content data."""


class CreateChatParams(BaseModel):
    """Creates a new chat within a session."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: URI = Field(description="Session URI containing the new chat.")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    chat: URI = Field(description="Chat URI (client-chosen, e.g. `ahp-chat:/<uuid>`).")
    initial_message: Message | None = Field(
        default=None,
        alias="initialMessage",
        description="Optional initial message for the new chat.",
    )
    source: ChatSource | None = Field(
        default=None,
        description='Optional source chat and source turn.\n\nThe source chat MUST belong to this session. Clients MUST only request\n`kind: "fork"` when the selected agent advertises\n`capabilities.multipleChats.fork`, and `kind: "sideChat"` when the\nselected agent advertises `capabilities.multipleChats.sideChat`. Both\nsource forms carry a stable top-level `turnId`. Forks target completed\nturns. Side chats also carry a stable `turnId`, which the host resolves\nagainst the source chat\'s current active turn or retained history. If it\nresolves to the active turn, the host snapshots the currently available\npartial response when accepting `createChat`. When\n`source.kind === "sideChat"` and `source.selection` is present, the host\nalso snapshots and preserves that exact selected text in the created chat\'s\norigin; any `responsePartId` there is provenance only, not a live range.',
    )
    working_directories: list[URI] | None = Field(
        default=None,
        alias="workingDirectories",
        description="Initial working-directory subset for this chat. Every entry MUST be\npresent in the owning session's `workingDirectories`; the server MUST\nreject any entry that is not. When absent, the chat inherits the full\nsession set. Forked chats (those whose `source.kind` is `\"fork\"`) inherit\nthe source chat's `workingDirectories`; this field is ignored for forks.\n\nA client MUST NOT supply this field unless the agent advertises\n{@link AgentCapabilities.multipleWorkingDirectories}.",
    )
    title: str | None = Field(
        default=None, description="Client-selected initial display title for the new chat."
    )
    provider: str | None = Field(
        default=None,
        description="Agent provider ID for the new chat. Absent means the session's agent\nprovider.\n\nRequires {@link InitializeResult.multipleChatProviders}. Hosts reject with\n`InvalidParams` an agent provider that is not in the root state's `agents`\nor that does not advertise `multipleChats`. Forks and side chats\n(`source` present) continue the source chat's history, so they always use\nthe source chat's agent provider: absent means that agent provider, and a\ndifferent value is rejected. Agent capability checks for this request use\nthe chat's agent provider.\n\nStability: 1.0 - Early development.",
    )


class CreateResourceWatchParamsExcludes(BaseModel):
    """Glob patterns or paths relative to `uri` to exclude from reporting.
    Wrapped in `{ items }` for forward compatibility."""

    items: list[str]


class CreateResourceWatchParamsIncludes(BaseModel):
    """Glob patterns or paths relative to `uri` to restrict reporting to.
    Omit to report every change under `uri` subject to `excludes`.
    Wrapped in `{ items }` for forward compatibility."""

    items: list[str]


class CreateResourceWatchParams(BaseModel):
    """Creates a resource watcher on the receiver's filesystem.

    The receiver allocates an `ahp-resource-watch:/<id>` channel URI and
    returns it on {@link CreateResourceWatchResult.channel}. The caller then
    [`subscribe`](/specification/subscriptions#subscribe-request)s to that channel to receive
    `resourceWatch/changed` actions over the standard action envelope.

    The watch lifecycle is tied to subscription: when every subscriber has
    unsubscribed (or the underlying connection drops), the receiver MUST
    release the watcher. There is no explicit dispose command — `unsubscribe`
    is the only handle the caller needs.

    Like the rest of the `resource*` family, `createResourceWatch` is
    symmetrical and MAY be sent in either direction. Access is gated through
    the same permission flow as `resourceRead`/`resourceWrite`."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-root://"] = "ahp-root://"
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    uri: URI = Field(description="URI to watch.")
    recursive: bool | None = Field(
        default=None,
        description="If `true`, the receiver MUST report changes for descendants of `uri`.\nIf `false` (default), only changes to `uri` itself — and, when `uri`\nis a directory, its direct children — are reported.",
    )
    excludes: CreateResourceWatchParamsExcludes | None = Field(
        default=None,
        description="Glob patterns or paths relative to `uri` to exclude from reporting.\nWrapped in `{ items }` for forward compatibility.",
    )
    includes: CreateResourceWatchParamsIncludes | None = Field(
        default=None,
        description="Glob patterns or paths relative to `uri` to restrict reporting to.\nOmit to report every change under `uri` subject to `excludes`.\nWrapped in `{ items }` for forward compatibility.",
    )


class CreateResourceWatchResult(BaseModel):
    """Result of the `createResourceWatch` command."""

    channel: URI = Field(
        description="Receiver-assigned watch channel URI (`ahp-resource-watch:/<id>`). The\ncaller subscribes to this URI to start receiving change events and\nunsubscribes to release the watcher.",
    )


class CreateSessionParams(BaseModel):
    """Creates a new session with the specified agent provider.

    If the session URI already exists, the server MUST return an error with code
    `-32003` (`SessionAlreadyExists`).

    After creation, the client should subscribe to the session URI to receive state
    updates. The server also broadcasts a `root/sessionAdded` notification to all
    clients."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: URI = Field(description="Session URI (client-chosen, e.g. `ahp-session:/<uuid>`)")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    provider: str | None = Field(default=None, description="Agent provider ID")
    working_directories: list[URI] | None = Field(
        default=None,
        alias="workingDirectories",
        description="The working directories the session's agent is granted tool access to.\nA session may span multiple directories; they are equal peers except when\nthe agent advertises a protected-primary capability. An\n{@link MultipleWorkingDirectoriesCapability.immutablePrimary | immutable\nprimary} is fixed, while a\n{@link MultipleWorkingDirectoriesCapability.primaryReplacement | replaceable\nprimary} is changed only with `session/workingDirectoryReplaced`.\n\nA client MUST NOT supply more than one entry unless the agent advertises\n{@link AgentCapabilities.multipleWorkingDirectories}; a server without that\ncapability treats only the first entry as the session's working directory\nand ignores the rest. Dispatch working-directory actions to change the set\nafter the session has started.",
    )
    config: dict[str, Any] | None = Field(
        default=None,
        description="Agent-specific configuration values collected via `resolveSessionConfig`.\nKeys and values correspond to the schema returned by the server.",
    )
    active_client: SessionActiveClient | None = Field(
        default=None,
        alias="activeClient",
        description="Eagerly claim an active client role for the new session.\n\nWhen provided, the server initializes the session with this client as an\nactive client, equivalent to dispatching a `session/activeClientSet`\naction immediately after creation. The `clientId` MUST match the\n`clientId` the creating client supplied in `initialize`.",
    )
    progress_token: str | None = Field(
        default=None,
        alias="progressToken",
        description="Opt-in progress token. When set, the client is offering to receive\n`progress` notifications (see `ProgressParams`) for any long-running work\nthe server does to bring this session up — most notably the lazy,\nfirst-use download of the provider's native SDK. The server echoes this\nexact token on every `progress` frame so the client can correlate it to\nthis `createSession` call (and the UI awaiting it).\n\nThe token MUST be unique across the client's active requests. The server\nMAY ignore it (e.g. when nothing long-running is needed), in which case no\n`progress` notifications are emitted.",
    )


class CreateTcpConnectionParams(BaseModel):
    """Opens a TCP connection from the host to a destination on the host's network.

    The client chooses the channel URI. This command does not subscribe: after it
    succeeds, the client subscribes to the channel with windowed delivery. The
    host MUST NOT send data for the channel before that subscription, and MUST
    limit how much destination data it buffers and how long it keeps a
    connection that is never subscribed to.

    The client MUST NOT send this command unless `InitializeResult.tcpConnections`
    is present. If the channel URI is already in use, the host returns
    `AlreadyExists` and MUST NOT replace the existing connection. If the host
    cannot open the connection, it returns `TcpConnectionOpenFailed`.

    Stability: 1.0 - Early development."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: URI = Field(
        description="The client-chosen URI for the new channel, for example `ahp-tcp:/<uuid>`."
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    host: str = Field(
        description="A DNS name or IP address, resolved on the host's network. Not a URL."
    )
    port: Annotated[int, Field(ge=1, le=65535)] = Field(description="The destination port.")


class CreateTcpConnectionResult(BaseModel):
    """Result of the `createTcpConnection` command.

    An empty object on success.

    Stability: 1.0 - Early development."""

    model_config = ConfigDict(extra="allow")


class CreateTerminalParams(BaseModel):
    """Creates a new terminal on the server.

    After creation, the client should subscribe to the terminal URI to receive
    state updates. The server dispatches `root/terminalsChanged` to update the
    root terminal list."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: URI = Field(description="Terminal URI (client-chosen).")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    claim: TerminalClaim = Field(description="Initial owner of the terminal")
    name: str | None = Field(default=None, description="Human-readable terminal name")
    cwd: URI | None = Field(default=None, description="Initial working directory URI")
    cols: float | None = Field(default=None, description="Initial terminal width in columns")
    rows: float | None = Field(default=None, description="Initial terminal height in rows")


class CustomizationBase(BaseModel):
    """Fields shared by every customization variant."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Session-unique opaque identifier. Used by every action that targets a\nspecific customization. Minted by whoever publishes the customization\n(typically the agent host).",
    )
    uri: URI = Field(
        description="Source URI for this customization. A plugin URL, a file URI, or a\ndirectory URI.\n\nFor declarations that live inside a larger file — e.g. an MCP\nserver declared inline in a `plugins.json` manifest — `uri` points\nto the containing file and {@link CustomizationBase.range | `range`}\nnarrows it to the declaration's span.",
    )
    name: str = Field(description="Human-readable name.")
    icons: list[Icon] | None = Field(default=None, description="Icons for UI display.")
    range: TextRange | None = Field(
        default=None,
        description="Optional span within {@link CustomizationBase.uri | `uri`} when this\ncustomization is a subset of a larger file (for example, one entry\nin an inline `mcpServers` block of a `plugins.json` manifest).\nAbsent when the customization covers the whole resource.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this customization.\n\nMirrors the MCP `_meta` convention. Optional and opaque to the\nprotocol; producers and consumers agree on its contents\nout-of-band.",
    )


class DirectoryEntry(BaseModel):
    """Directory entry returned by `resourceList`."""

    name: str = Field(description="Base name of the entry")
    type: Literal["file", "directory"] = Field(
        description="Whether the entry is a file or directory"
    )


class DispatchActionParams(BaseModel):
    """Fire-and-forget action dispatch (write-ahead). The client applies actions
    optimistically to local state and the server echoes them back as an
    {@link ActionEnvelope} once accepted.

    The client → server method is named `dispatchAction`; the server's reply
    arrives on the server → client `action` notification (params:
    {@link ActionEnvelope})."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: URI = Field(description="Channel URI this action targets")
    client_seq: float = Field(alias="clientSeq", description="Client sequence number")
    action: StateAction = Field(description="The action to dispatch")


class DisposeChatParams(BaseModel):
    """Disposes a chat and cleans up server-side resources."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: URI = Field(description="Channel URI this command targets.")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )


class DisposeSessionParams(BaseModel):
    """Disposes a session and cleans up server-side resources.

    The server broadcasts a `root/sessionRemoved` notification to all clients."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: URI = Field(description="Channel URI this command targets.")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )


class DisposeTerminalParams(BaseModel):
    """Disposes a terminal and kills its process if still running.

    The server dispatches `root/terminalsChanged` to remove the terminal from
    the root terminal list."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: URI = Field(description="Channel URI this command targets.")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )


class FetchAutomationRunsParams(BaseModel):
    """Load one older page into a catalogued automation's run-history state.

    The response only acknowledges the request. The updated full state arrives
    through {@link AutomationSetAction | `automation/set`} on the
    `ahp-automations://` channel, keeping all catalogue subscribers synchronized
    through the normal action stream."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-automations://"] = Field(
        default="ahp-automations://",
        description="Run-history loading is scoped to the catalogue channel.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    automation: URI = Field(description="Target {@link AutomationEntry.resource}.")
    cursor: str | None = Field(
        default=None,
        description="Cursor previously received as {@link AutomationEntry.runsNextCursor}.\nOmit to request the first page not already included by the snapshot.",
    )


class FetchAutomationRunsResult(BaseModel):
    """Empty acknowledgement; the updated automation state is delivered by action."""

    model_config = ConfigDict(extra="allow")


class FetchTurnsParams(BaseModel):
    """Requests that the host load older historical turns into a chat state.

    The command result does not carry turns. Instead, before responding, the host
    MUST dispatch `chat/turnsLoaded` to insert any loaded turns into the chat
    channel's `turns` state, ahead of the already-loaded window, and update or
    clear `turnsNextCursor`.

    Before applying any operation that references a turn outside the currently
    loaded window, the host MUST eagerly load enough older turns into state for
    that operation to reduce against valid state."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: URI = Field(description="Chat URI")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    cursor: str | None = Field(
        default=None,
        description="Opaque cursor from `ChatState.turnsNextCursor`.\n\nThe host MUST reject unrecognised cursors with `InvalidParams`. Omit only\nwhen asking the host to opportunistically load its next older page for the\nchat, if any.",
    )


class FetchTurnsResult(BaseModel):
    """Result of the `fetchTurns` command."""

    model_config = ConfigDict(extra="allow")


type PathStyle = Literal["posix", "windows"]
"""Native filesystem path grammar used by a host environment."""


class HostEnvironment(BaseModel):
    """Describes the connection's default host-side execution environment.

    The descriptor applies to {@link InitializeResult.defaultDirectory},
    session working directories, and `file:` resources handled by the server
    through the `resource*` commands, unless more specific environment metadata
    is available. It does not apply to resources provided by the client.

    A host that exposes mixed environments MUST only populate fields that have a
    single connection-wide default."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    path_style: PathStyle | None = Field(
        default=None,
        alias="pathStyle",
        description="Authoritative native path grammar for resources in this environment.\n\nClients parsing or formatting native paths MUST use this field instead of\ninferring path semantics from their local environment.",
    )


class Implementation(BaseModel):
    """Identifies a protocol implementation — the software (and build) on one end
    of the connection, as distinct from the {@link AgentInfo | agent persona} it
    hosts. Carried as {@link InitializeParams.clientInfo | `clientInfo`} on the
    client side and {@link InitializeResult.serverInfo | `serverInfo`} on the
    server side, mirroring LSP's `clientInfo`/`serverInfo` and MCP's
    `Implementation`.

    This is **informational only**: it exists for logging, telemetry, an
    about/status affordance, and — as a last resort — a known-issue workaround
    for a specific buggy build. It is **not** a feature-detection mechanism.
    Feature availability stays with the capability model
    ({@link ClientCapabilities} and the various `*.capabilities` declarations);
    implementations SHOULD NOT gate protocol behaviour on parsing
    {@link Implementation.version | `version`}."""

    name: str = Field(description="Implementation name, e.g. a product or package identifier.")
    version: str | None = Field(
        default=None,
        description="Implementation version. A [SemVer](https://semver.org) string is\nrecommended but not required.",
    )
    title: str | None = Field(default=None, description="Optional human-readable display name.")


class InitializeParams(BaseModel):
    """Establishes a new connection and negotiates the protocol version.
    This MUST be the first message sent by the client."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-root://"] = "ahp-root://"
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    protocol_versions: list[str] = Field(
        alias="protocolVersions",
        description='Protocol versions the client is willing to speak, ordered from most\npreferred to least preferred. Each entry is a [SemVer](https://semver.org)\n`MAJOR.MINOR.PATCH` string (e.g. `"0.1.0"`).\n\nThe server selects the highest offered SemVer within its supported\ncaret-compatible ranges and returns that exact entry as\n`InitializeResult.protocolVersion`.\nIf the server cannot speak any of the offered versions, it MUST return\nerror code `-32005` (`UnsupportedProtocolVersion`) with required\n`UnsupportedProtocolVersionErrorData` containing `supportedVersions`.',
    )
    client_id: str = Field(alias="clientId", description="Unique client identifier")
    client_info: Implementation | None = Field(
        default=None,
        alias="clientInfo",
        description="Optional identity of the client implementation (name and version).\nInformational only — see {@link Implementation} for how it may and may not\nbe used. Distinct from {@link InitializeParams.clientId | `clientId`},\nwhich is an opaque per-connection identifier used for reconnection, not a\nhuman-readable implementation name.",
    )
    initial_subscriptions: list[URI] | None = Field(
        default=None,
        alias="initialSubscriptions",
        description="URIs to subscribe to during handshake",
    )
    locale: str | None = Field(
        default=None,
        description='IETF BCP 47 language tag indicating the client\'s preferred locale\n(e.g. `"en-US"`, `"ja"`). The server SHOULD use this to localise\nuser-facing strings such as confirmation option labels.',
    )
    capabilities: ClientCapabilities | None = Field(
        default=None,
        description='Optional client capability declarations.\n\nServers SHOULD only advertise features whose corresponding client\ncapability is set here. Absent means "not declared" — the server\nMUST assume the client does not support the feature.',
    )


class TelemetryCapabilities(BaseModel):
    """OTLP telemetry channels the agent host emits.

    Each field, when present, is either a literal channel URI or an
    [RFC 6570](https://datatracker.ietf.org/doc/html/rfc6570) URI template
    a client expands and then subscribes to. Absent fields indicate the host
    does not emit that signal.

    Channel URIs use the `ahp-otlp:` scheme. The scheme identifies the
    protocol (OpenTelemetry over AHP) so clients can recognise the channel
    type by URI alone; the host is free to choose any authority/path that
    makes sense for its implementation. Clients MUST treat the URI as
    opaque (apart from expanding any well-known template variables defined
    below) and subscribe with the resulting concrete URI.

    Payloads delivered on these channels are OTLP/JSON values — see
    [opentelemetry-proto](https://github.com/open-telemetry/opentelemetry-proto)
    for the wire shapes (`ExportLogsServiceRequest`,
    `ExportTraceServiceRequest`, `ExportMetricsServiceRequest`)."""

    logs: URI | None = Field(
        default=None,
        description="Channel URI (or RFC 6570 URI template) for OTLP log records\n(`otlp/exportLogs` notifications).\n\nThe following template variables are defined by this protocol; any\nother variable name MUST be ignored by clients (there is no\nprotocol-defined way to obtain values for unknown variables):\n\n| Variables in template | Meaning                                                                                                 |\n| --------------------- | ------------------------------------------------------------------------------------------------------- |\n| _(none)_              | The host does not support subscriber-side severity filtering. The template is itself a subscribable URI. |\n| `{level}`             | Minimum OTLP severity to deliver. Expand to one of the [OTLP `SeverityNumber`](https://opentelemetry.io/docs/specs/otel/logs/data-model/#field-severitynumber) short names (case-insensitive): `trace`, `debug`, `info`, `warn`, `error`, `fatal`. The server delivers log records whose `severityNumber` falls in the corresponding band or above. |\n\nHosts SHOULD honour the expanded `{level}`; clients MUST still filter\ndefensively in case a host ignores the parameter. Hosts that do not\nadvertise `{level}` deliver all severities.\n\nFuture protocol versions MAY add new well-known variables (e.g. scope\nor attribute filters).",
    )
    traces: URI | None = Field(
        default=None,
        description="Channel URI for OTLP spans (`otlp/exportTraces` notifications). No\ntemplate variables are defined by this protocol version.",
    )
    metrics: URI | None = Field(
        default=None,
        description="Channel URI for OTLP metric data points (`otlp/exportMetrics`\nnotifications). No template variables are defined by this protocol\nversion.",
    )


class TcpConnectionsCapability(BaseModel):
    """Present when the host supports `createTcpConnection`.

    A client creates a connection with `createTcpConnection`, then subscribes to
    its channel with windowed delivery. A TCP channel's state is an
    {@link EmptyState}; its data is sent in `tcp/data` and `tcp/eof`
    notifications. TCP connections do not survive the loss of the AHP connection.

    Stability: 1.0 - Early development."""

    model_config = ConfigDict(extra="allow")


class MultipleChatProvidersCapability(BaseModel):
    """Presence capability for {@link InitializeResult.multipleChatProviders}.

    Stability: 1.0 - Early development."""

    model_config = ConfigDict(extra="allow")


class InitializeResult(BaseModel):
    """Result of the `initialize` command.

    `protocolVersion` is the version the server has selected from the client's
    `protocolVersions` list. The client and server MUST use this version for
    the rest of the connection. If the server cannot speak any of the offered
    versions it MUST return error code `-32005` (`UnsupportedProtocolVersion`)
    with required `UnsupportedProtocolVersionErrorData` containing
    `supportedVersions`, instead of a result."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    protocol_version: str = Field(
        alias="protocolVersion",
        description='Protocol version selected by the server. MUST be one of the entries in\n`InitializeParams.protocolVersions`. Formatted as a [SemVer](https://semver.org)\n`MAJOR.MINOR.PATCH` string (e.g. `"0.1.0"`).',
    )
    server_seq: float = Field(alias="serverSeq", description="Current server sequence number")
    server_info: Implementation | None = Field(
        default=None,
        alias="serverInfo",
        description="Optional identity of the server implementation (name and version).\nInformational only — see {@link Implementation} for how it may and may not\nbe used. Whereas {@link InitializeResult.protocolVersion | `protocolVersion`}\nidentifies the negotiated protocol, `serverInfo` identifies the host\nsoftware behind it.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional implementation-specific extension metadata advertised by the host.\n\nHosts and clients MAY agree on namespaced keys for capabilities that are not\npart of the standardized protocol. Clients MUST ignore keys they do not\nunderstand. Capabilities needed for interoperable behavior SHOULD use typed\nfields on {@link InitializeResult} instead.",
    )
    snapshots: list[Snapshot] = Field(
        description="Snapshots for each `initialSubscriptions` URI. The server MAY leave out a\nchannel whose state has no fields ({@link EmptyState}).",
    )
    environment: HostEnvironment | None = Field(
        default=None,
        description="Default execution environment exposed by this host connection.\n\nAbsence means no environment metadata is available.",
    )
    default_directory: URI | None = Field(
        default=None,
        alias="defaultDirectory",
        description="Suggested default directory for remote filesystem browsing",
    )
    completion_trigger_characters: list[str] | None = Field(
        default=None,
        alias="completionTriggerCharacters",
        description="Characters that, when typed in a {@link Message} input, SHOULD cause\nthe client to issue a `completions` request with\n{@link CompletionItemKind.UserMessage}. Typically includes characters like\n`'@'` or `'/'`.",
    )
    terminal_command_prefix: str | None = Field(
        default=None,
        alias="terminalCommandPrefix",
        description='Prefix that the host recognizes at the start of a user {@link Message.text}\nas a shorthand for executing the remainder as a terminal command. Currently\nthe standardized convention is `"!"`; absence means the host does not\nsupport command prefixes.',
    )
    telemetry: TelemetryCapabilities | None = Field(
        default=None,
        description="OTLP telemetry channels the host emits, if any. Each populated field is\neither a literal `ahp-otlp:` channel URI or an RFC 6570 URI template a\nclient expands before subscribing (currently only the `logs` channel\ndefines a template variable, `{level}`, for subscriber-side severity\nfiltering). Clients MAY ignore signals they cannot process.",
    )
    automations: AutomationCapabilities | None = Field(
        default=None,
        description="Host-owned automation support. Presence means clients may subscribe to\n`ahp-automations://` for {@link AutomationState}; absence means the\nhost does not expose an automation catalogue or automation commands.",
    )
    tcp_connections: TcpConnectionsCapability | None = Field(
        default=None,
        alias="tcpConnections",
        description="Present when the host supports `createTcpConnection`, which opens a TCP\nconnection on the host's network for the client to forward.\n\nStability: 1.0 - Early development.",
    )
    multiple_chat_providers: MultipleChatProvidersCapability | None = Field(
        default=None,
        alias="multipleChatProviders",
        description="Present when chats in one session may be backed by different agent\nproviders (see {@link CreateChatParams.provider} and\n{@link ChatState.provider}).\nClients MUST NOT send `CreateChatParams.provider` without it.\n\nStability: 1.0 - Early development.",
    )


class InvokeChangesetOperationParams(BaseModel):
    """Invokes a server-defined {@link ChangesetOperation} against a changeset,
    a single file, or a line range.

    The server validates that `operationId` exists in the changeset's
    current `operations` list and that the requested `target.kind` is
    contained in the operation's `scopes`. Invalid combinations result in a
    JSON-RPC error.

    State changes resulting from invocation flow back through the normal
    `changeset/*` action stream on the relevant changeset URIs. Clients
    SHOULD NOT synthesise local optimistic changes for invocations unless
    the server explicitly opts in via a future capability."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: URI = Field(description="The expanded changeset URI.")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    operation_id: str = Field(
        alias="operationId",
        description="Matches {@link ChangesetOperation.id} from the changeset's `operations` list.",
    )
    target: ChangesetOperationTarget | None = Field(
        default=None,
        description="Target of the operation. Required iff the chosen scope is\n`'resource'` or `'range'`. Omit for changeset-scoped operations.",
    )


class InvokeChangesetOperationResult(BaseModel):
    """Result of the {@link InvokeChangesetOperationParams | `invokeChangesetOperation`}
    command.

    Success is implicit: the server returns this result when it accepted
    the operation. Failure is signalled by rejecting the JSON-RPC request
    with an appropriate error code, not by any field on this result. The
    operation MAY still produce subsequent failure feedback through the
    {@link ChangesetStatusChangedAction | `changeset/statusChanged`} stream."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    message: StringOrMarkdown | None = Field(
        default=None, description="Optional human-readable message describing the result."
    )
    follow_up: ChangesetOperationFollowUp | None = Field(
        default=None,
        alias="followUp",
        description="Optional follow-up: a URI to open (e.g. a PR), a content ref, etc.",
    )


type JsonRpcErrorCode = Literal[-32700, -32600, -32601, -32602, -32603]
"""Standard JSON-RPC 2.0 error codes."""


class ListAutomationTriggerDefinitionsParams(BaseModel):
    """Discover event-trigger types available for a prospective session template.

    Hosts may vary definitions by provider, workspace, and session
    configuration. Schedule triggers are protocol-defined and therefore do not
    appear in this result. The result describes current authoring and validation
    choices. Saved {@link AutomationEventTrigger} values retain their selected
    event descriptors for display but do not establish current availability."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-root://"] = Field(
        default="ahp-root://",
        description="Trigger definitions are discovered from the root channel.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    provider: str | None = Field(
        default=None,
        description="Prospective provider id matching {@link AgentInfo.provider}, or omitted for the host default.",
    )
    working_directories: list[URI] | None = Field(
        default=None,
        alias="workingDirectories",
        description="Prospective {@link AutomationSessionTemplate.workingDirectories}.",
    )
    session_config: dict[str, Any] | None = Field(
        default=None,
        alias="sessionConfig",
        description="Prospective resolved {@link AutomationSessionTemplate.config}.",
    )


class ListAutomationTriggerDefinitionsResult(BaseModel):
    """Host-defined event trigger types available for the supplied context."""

    items: list[AutomationTriggerDefinition] = Field(
        description="Available event trigger definitions."
    )


class ListSessionsParams(BaseModel):
    """Returns a list of session summaries. Used to populate session lists and sidebars.

    The session list is **not** part of the state tree because it can be arbitrarily
    large. Clients fetch it imperatively and maintain a local cache updated by
    `root/sessionAdded` and `root/sessionRemoved` notifications.

    A large catalogue can be fetched incrementally via the {@link PaginatedParams}
    `limit`/`cursor` inputs (see that type for the full pagination contract). The
    server SHOULD return most-recently-modified entries first, so the first page
    is the immediately useful one. The `root/session*` notifications keep an
    already-fetched page live; pagination governs only the initial and backfill
    fetches."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-root://"] = "ahp-root://"
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    limit: float | None = Field(
        default=None,
        description="Maximum number of entries to return in this page. The server SHOULD respect\nthis bound but MAY return fewer entries and MAY impose its own upper cap.\nOmit to let the server choose the page size.",
    )
    cursor: str | None = Field(
        default=None,
        description="Opaque pagination cursor from a previous {@link PaginatedResult.nextCursor}.\nOmit to fetch the first page. Cursors are server-defined and MUST be treated\nas opaque — do not parse, modify, or persist them across connections. An\nunrecognised cursor SHOULD be rejected with an `InvalidParams` error.",
    )


class SessionChatSummary(BaseModel):
    """Lightweight chat information in a session catalog."""

    resource: URI = Field(description="Canonical chat URI")
    title: str = Field(description="Human-readable chat title")
    origin: ChatOrigin | None = Field(
        default=None, description="How this chat was created, when known"
    )
    interactivity: ChatInteractivity | None = Field(
        default=None,
        description="How the user can interact with this chat.\n\nGeneric clients use this to omit hidden chats and disable input for\nread-only chats. Absence defaults to {@link ChatInteractivity.Full} for\nbackward compatibility.",
    )
    provider: str | None = Field(
        default=None,
        description="Agent provider ID backing this chat. See {@link ChatState.provider}.\n\nStability: 1.0 - Early development.",
    )
    status: SessionStatus | None = Field(
        default=None,
        description="Current chat status, matching {@link ChatSummary.status}.\n\nIncludes the activity bits and the orthogonal {@link SessionStatus.IsRead}\nand {@link SessionStatus.IsArchived} flags. Generic clients use these bits\nto present read, unread, or archived chats in session lists without\nsubscribing to the session or chat channel. Absence means the host did\nnot provide the status; clients MUST treat it as unknown, not as unread\nor unarchived.",
    )
    changes: ChangesSummary | None = Field(
        default=None,
        description="Aggregate summary of file changes associated with this chat.\n\nServers may populate this so session lists can show per-chat change\ncounts without subscribing to the session or chat channel. Updates travel\nwith the rest of the catalog in `root/sessionSummaryChanged`.",
    )


class SessionSummary(BaseModel):
    """Lightweight catalog entry summarizing one session. Surfaced via
    {@link RootChannelCommands.listSessions | `root/listSessions`} and
    `root/sessionAdded`/`root/sessionSummaryChanged` notifications.

    **Aggregation across chats.** Once a session contains more than one chat,
    several `SessionSummary` fields are derived from the underlying
    {@link SessionState.chats | chat catalog}. Producers SHOULD follow these
    rules so clients that only consume the session summary (e.g. a session
    list) still see meaningful state:

    - `status`: take the activity bits (`Idle` / `InProgress` / `InputNeeded` /
      `Error` — bits 0–4) from the
      {@link SessionState.defaultChat | default chat} when present, else from
      the most recently modified chat. **Promote** `InputNeeded` whenever any
      chat in the session needs input, and **promote** `Error` whenever any
      chat is in an error state — both override the default-chat bits. The
      orthogonal flag bits (`IsRead`, `IsArchived`) remain session-scoped.
    - `activity`: mirror the activity string of the default chat, or of the
      chat currently driving the promoted status bits when a non-default chat
      wins (e.g. the chat that raised `InputNeeded`).
    - `modifiedAt`: the max of all chats' `modifiedAt`.
    - `workingDirectories`: the session-level set. Individual chats MAY restrict
      to a subset via {@link ChatSummary.workingDirectories}; aggregating these
      up is meaningless and SHOULD NOT be attempted.
    - `changes`: optional roll-up across all chats. Producers MAY sum the
      per-chat {@link ChatSummary.changes | changes summaries} or report the
      most expensive chat's stats —
      whichever is cheaper for the host to compute.

    Sessions with a single chat trivially satisfy all of the above (the chat's
    values pass through unchanged). The rules only matter once a session
    carries multiple chats."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    provider: str = Field(description="Agent provider ID")
    title: str = Field(description="Session title")
    status: SessionStatus = Field(description="Current session status")
    activity: str | None = Field(
        default=None,
        description="Human-readable description of what the session is currently doing",
    )
    origin: SessionOrigin | None = Field(
        default=None,
        description="Durable {@link AutomationSessionOrigin}, when an automation run created this session.",
    )
    project: ProjectInfo | None = Field(
        default=None, description="Server-owned project for this session"
    )
    working_directories: list[URI] | None = Field(
        default=None,
        alias="workingDirectories",
        description="The working directories the session's agent has tool access to, as\nmaintained by working-directory actions. Directories are equal peers except\nwhen the agent advertises\n{@link MultipleWorkingDirectoriesCapability.immutablePrimary} without\n{@link MultipleWorkingDirectoriesCapability.primaryReplacement} (the first\nentry is then a fixed process root), or advertises `primaryReplacement`\n(the first entry is a protected, replaceable primary slot). Individual chats\nMAY restrict to a subset via\n{@link ChatSummary.workingDirectories | their own `workingDirectories`}; a\nchat that sets none operates against this full set.",
    )
    annotations: AnnotationsSummary | None = Field(
        default=None,
        description="Lightweight summary of this session's inline annotations channel\n(`ahp-annotations:/<uuid>`). Surfaced so badge UI can render\nannotation / entry counts without subscribing. Absent when the session\ndoes not expose an annotations channel.",
    )
    resource: URI = Field(description="Session URI")
    created_at: str = Field(
        alias="createdAt",
        description='Creation timestamp (ISO 8601, e.g. `"2025-03-10T18:42:03.123Z"`)',
    )
    modified_at: str = Field(
        alias="modifiedAt",
        description='Last modification timestamp (ISO 8601, e.g. `"2025-03-10T18:42:03.123Z"`)',
    )
    changes: ChangesSummary | None = Field(
        default=None,
        description="Aggregate summary of file changes associated with this session. Servers\nmay populate this to give clients a quick at-a-glance view of the\nsession's footprint (e.g., for list rendering) without requiring the\nclient to subscribe to a changeset.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Lightweight server-defined metadata clients may use for the session\npresentation. The protocol does not interpret these values; producers\nSHOULD keep the payload small because summaries appear in session lists\nand session notifications.",
    )
    chats: list[SessionChatSummary] | None = Field(
        default=None, description="Lightweight host-authoritative ordered chat catalog."
    )
    default_chat: URI | None = Field(
        default=None,
        alias="defaultChat",
        description="Chat that receives input when none is selected, independent of catalog position.",
    )


class ListSessionsResult(BaseModel):
    """Result of the `listSessions` command."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    next_cursor: str | None = Field(
        default=None,
        alias="nextCursor",
        description="Opaque cursor for the next page. Present when more entries exist beyond the\nreturned page; absent signals the end of the collection. Pass it back as\n{@link PaginatedParams.cursor} to fetch the following page.",
    )
    items: list[SessionSummary] = Field(
        description="The list of session summaries. The server SHOULD order them\nmost-recently-modified first.",
    )


class MessageAttachmentBase(BaseModel):
    """Common fields shared by all {@link MessageAttachment} variants."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    label: str = Field(
        description="A human-readable label for the attachment (e.g. the filename of a file\nattachment). Used for display in UI.",
    )
    range: TextRange | None = Field(
        default=None,
        description="If defined, the range in {@link Message.text} that references this\nattachment. This is a text range, not a byte range.",
    )
    display_kind: str | None = Field(
        default=None,
        alias="displayKind",
        description="Advisory display hint for clients rendering this attachment. Recognized\nvalues include:\n\n- `'image'`: the attachment is an image\n- `'document'`: the attachment is a textual document\n- `'symbol'`: the attachment is a code symbol (e.g. a function or class)\n- `'directory'`: the attachment is a folder\n- `'selection'`: the attachment is a selection within a document\n\nImplementations MAY provide additional values; clients SHOULD fall back\nto a reasonable default when an unknown value is encountered.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional implementation-defined metadata for the attachment.\n\nIf the attachment was produced by the `completions` command, the client\nMUST preserve every property of `_meta` originally returned by the agent\nhost when sending the user message containing the accepted completion.",
    )


class MoveChatParams(BaseModel):
    """Atomically moves a host-authorized chat within or between sessions.

    The source is the chat named by `channel`. When a `session` destination is
    the source's current session, only the requested entry is repositioned in
    that session's public chat catalog. When it names another session, the host
    transfers the requested chat and its complete host-managed descendant
    hierarchy. The optional `after` anchor positions the requested chat in the
    destination catalog; when omitted, the requested chat is placed first.

    A `newSession` destination allocates a session, transfers the complete
    hierarchy, and makes the requested chat that session's non-movable default
    chat. The host owns descendant relationships; AHP does not expose them as
    chat state.

    Clients MUST only request a move when the source chat advertises
    `movable: true` in its `ChatState` or `ChatSummary`. This is structural
    eligibility, not a guarantee that request-specific validation will succeed.

    The host MUST validate the complete operation before committing it and MAY
    reject unsupported destinations or transient source conditions. At minimum,
    the source MUST exist and advertise `movable: true`; the destination and
    optional anchor MUST resolve; and the source MUST NOT anchor itself.
    Rejection leaves ownership, catalog order, chat state, and root summaries
    unchanged.

    A moved chat keeps its agent provider. After the move the host reports
    {@link ChatState.provider | `provider`} on the chat whenever it differs from
    the destination session's agent provider, including when the chat had none
    because it matched its old session. Hosts MAY refuse, as an unsupported
    destination, a move they cannot support, such as one that changes whether
    the chat's agent provider matches its session's.

    A moved chat's `config.values` move with it unchanged. If a move changes
    whether the chat needs its own `config.schema`, the host sets or clears it,
    or refuses the move as an unsupported destination. After a cross-session
    move the host dispatches `chat/moved` on the chat's channel with its new
    session, `provider` and `config.schema`.

    On success every moved chat keeps its URI, state, and immutable
    `ChatOrigin`. The host commits ownership and catalog order before publishing
    `session/chatRemoved`, `session/chatAdded`, `session/chatsReordered`, and
    root summary updates as applicable. Session and root snapshots are the
    durable recovery path after reconnect or an uncertain response."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: URI = Field(description="Source chat URI.")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    destination: ChatMoveDestination = Field(description="Atomic move destination.")


class MoveChatResult(BaseModel):
    """Result of an atomic chat move."""

    session: URI = Field(description="Authoritative owning session URI after the move.")


class OtlpExportLogsParams(BaseModel):
    """Delivers a batch of OTLP log records to a client subscribed to the host's
    logs channel (advertised on `TelemetryCapabilities.logs`).

    The `payload` field is an OTLP/JSON `ExportLogsServiceRequest` value
    verbatim — i.e. an object of shape `{ resourceLogs: ResourceLogs[] }` as
    defined by [opentelemetry-proto](https://github.com/open-telemetry/opentelemetry-proto/blob/main/opentelemetry/proto/collector/logs/v1/logs_service.proto).
    AHP does not redeclare the OTLP type system; clients SHOULD use an
    OpenTelemetry SDK or schema to parse it.

    Like other protocol notifications, this is not stored in the channel's
    state and is not replayed on reconnect. Subscribers receive only batches emitted after
    their `subscribe` succeeds."""

    channel: URI = Field(
        description="Channel URI this notification belongs to (an `ahp-otlp:` URI advertised on `TelemetryCapabilities.logs`).",
    )
    payload: dict[str, Any] = Field(
        description="OTLP/JSON `ExportLogsServiceRequest` value. The top-level field is\n`resourceLogs: ResourceLogs[]`; nested shapes are defined by\nopentelemetry-proto and are not redeclared here.",
    )


class OtlpExportMetricsParams(BaseModel):
    """Delivers a batch of OTLP metric data points to a client subscribed to
    the host's metrics channel (advertised on `TelemetryCapabilities.metrics`).

    The `payload` field is an OTLP/JSON `ExportMetricsServiceRequest` value
    verbatim — i.e. an object of shape `{ resourceMetrics: ResourceMetrics[] }`
    as defined by [opentelemetry-proto](https://github.com/open-telemetry/opentelemetry-proto/blob/main/opentelemetry/proto/collector/metrics/v1/metrics_service.proto)."""

    channel: URI = Field(
        description="Channel URI this notification belongs to (an `ahp-otlp:` URI advertised on `TelemetryCapabilities.metrics`).",
    )
    payload: dict[str, Any] = Field(
        description="OTLP/JSON `ExportMetricsServiceRequest` value. The top-level field is\n`resourceMetrics: ResourceMetrics[]`; nested shapes are defined by\nopentelemetry-proto and are not redeclared here.",
    )


class OtlpExportTracesParams(BaseModel):
    """Delivers a batch of OTLP spans to a client subscribed to the host's
    traces channel (advertised on `TelemetryCapabilities.traces`).

    The `payload` field is an OTLP/JSON `ExportTraceServiceRequest` value
    verbatim — i.e. an object of shape `{ resourceSpans: ResourceSpans[] }`
    as defined by [opentelemetry-proto](https://github.com/open-telemetry/opentelemetry-proto/blob/main/opentelemetry/proto/collector/trace/v1/trace_service.proto)."""

    channel: URI = Field(
        description="Channel URI this notification belongs to (an `ahp-otlp:` URI advertised on `TelemetryCapabilities.traces`).",
    )
    payload: dict[str, Any] = Field(
        description="OTLP/JSON `ExportTraceServiceRequest` value. The top-level field is\n`resourceSpans: ResourceSpans[]`; nested shapes are defined by\nopentelemetry-proto and are not redeclared here.",
    )


class PaginatedParams(BaseModel):
    """Cursor-based pagination inputs, mixed into the params of any list command
    that can page a large result set (e.g. {@link ListSessionsParams |
    `listSessions`}). The paired output is {@link PaginatedResult}.

    Pagination is **opaque and cursor-based**, mirroring the shape `fetchTurns`
    already uses for chat history: the server owns the ordering and keyset, and
    the client walks pages by echoing the cursor from the previous
    {@link PaginatedResult.nextCursor} back on the next request.

    The contract every paginated command shares:

    - To fetch the first page, omit `cursor`. Supply `limit` to bound the page.
    - If the result carries a {@link PaginatedResult.nextCursor}, more entries
      exist — pass it back as `cursor` to fetch the following page. A missing
      `nextCursor` signals the end of the collection.
    - Cursors are **server-defined and opaque**: clients MUST NOT parse, modify,
      or persist them across connections. An unrecognised cursor SHOULD be
      rejected with an `InvalidParams` error.
    - Pagination is **fully additive**: a client that omits `limit`/`cursor` and
      ignores `nextCursor` sees the pre-pagination behaviour (subject to any
      server-imposed cap), and a server that does not paginate ignores the inputs
      and returns everything in a single page."""

    limit: float | None = Field(
        default=None,
        description="Maximum number of entries to return in this page. The server SHOULD respect\nthis bound but MAY return fewer entries and MAY impose its own upper cap.\nOmit to let the server choose the page size.",
    )
    cursor: str | None = Field(
        default=None,
        description="Opaque pagination cursor from a previous {@link PaginatedResult.nextCursor}.\nOmit to fetch the first page. Cursors are server-defined and MUST be treated\nas opaque — do not parse, modify, or persist them across connections. An\nunrecognised cursor SHOULD be rejected with an `InvalidParams` error.",
    )


class PaginatedResult(BaseModel):
    """Cursor-based pagination output, extended by the result of any list command
    that can page a large result set (e.g. {@link ListSessionsResult |
    `listSessions`}). See {@link PaginatedParams} for the full pagination
    contract shared by every paginated command."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    next_cursor: str | None = Field(
        default=None,
        alias="nextCursor",
        description="Opaque cursor for the next page. Present when more entries exist beyond the\nreturned page; absent signals the end of the collection. Pass it back as\n{@link PaginatedParams.cursor} to fetch the following page.",
    )


class PingParams(BaseModel):
    """Verifies that the AHP connection is still alive and keeps it from being
    closed by idle-timeout intermediaries (proxies, load balancers, etc.).

    The server MUST respond regardless of whether the client has completed
    `initialize` or holds any subscriptions. Ping carries no payload in either
    direction; the response itself is the signal."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-root://"] = "ahp-root://"
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )


class ProgressParams(BaseModel):
    """Generic progress notification for a long-running operation.

    A client opts in to progress for a request by including a `progressToken` in
    that request (today: the `progressToken` field on `createSession`). If the
    server does long-running work to service the request — e.g. lazily
    downloading an agent's native SDK the first time a session of that provider
    is materialized — it emits `progress` notifications carrying the same token.

    The notification is operation-agnostic: it says nothing about *what* is
    progressing. The client correlates `progressToken` back to the request it
    originated from (and thus the UI surface awaiting it) and renders its own
    localized indicator. The same channel serves any future long-running
    operation without a new method.

    Semantics:

    - `progress` is monotonically non-decreasing for a given `progressToken`.
    - `total` is present only when the server knows the magnitude up front
      (e.g. a `Content-Length`); when absent the client SHOULD show an
      indeterminate indicator.
    - The operation is complete when `progress === total`. The server MUST emit a
      final frame satisfying `progress === total`; when the total was never
      known, it sets `total` to the final `progress` on that frame. No further
      frames reference the token afterwards.
    - The server MAY emit no progress at all (e.g. the work was already done);
      the client then never shows an indicator.
    - Like all notifications this is ephemeral and is **not** replayed on
      reconnect. A client that never receives the terminal frame SHOULD expire
      the indicator after an idle timeout."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: URI = Field(description="Channel URI this notification belongs to (the root channel).")
    progress_token: str = Field(
        alias="progressToken",
        description="Echoes the `progressToken` the client supplied on the originating request\n(e.g. the `progressToken` field of `createSession`), correlating this frame\nto that call. Unique across the client's active requests.",
    )
    progress: float = Field(
        description="Progress so far, in operation-defined units (e.g. bytes received).\nMonotonically non-decreasing for a given `progressToken`.",
    )
    total: float | None = Field(
        default=None,
        description="Total when known up front (e.g. from a `Content-Length`); omitted ⇒\nindeterminate. The operation is complete once `progress === total`.",
    )
    message: str | None = Field(
        default=None,
        description="Optional human-readable progress message. The client owns its own\n(localized) presentation derived from the originating request; generic\nclients that don't track the token MAY display this instead.",
    )


class SessionAddedParams(BaseModel):
    """Broadcast to all clients subscribed to the root channel when a new session
    is created."""

    channel: URI = Field(description="Channel URI this notification belongs to (the root channel)")
    summary: SessionSummary = Field(description="Summary of the new session")


class SessionRemovedParams(BaseModel):
    """Broadcast to all clients subscribed to the root channel when a session is
    disposed."""

    channel: URI = Field(description="Channel URI this notification belongs to (the root channel)")
    session: URI = Field(description="URI of the removed session")


class SessionSummaryChangedParamsChanges(BaseModel):
    """Mutable summary fields that changed; omitted fields are unchanged.

    Identity fields (`resource`, `provider`, `createdAt`) never change and
    MUST be omitted by senders; receivers SHOULD ignore them if present.
    When `chats` is present, it replaces the complete compact chat catalog."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    provider: str | None = Field(default=None, description="Agent provider ID")
    title: str | None = Field(default=None, description="Session title")
    status: SessionStatus | None = Field(default=None, description="Current session status")
    activity: str | None = Field(
        default=None,
        description="Human-readable description of what the session is currently doing",
    )
    origin: SessionOrigin | None = Field(
        default=None,
        description="Durable {@link AutomationSessionOrigin}, when an automation run created this session.",
    )
    project: ProjectInfo | None = Field(
        default=None, description="Server-owned project for this session"
    )
    working_directories: list[URI] | None = Field(
        default=None,
        alias="workingDirectories",
        description="The working directories the session's agent has tool access to, as\nmaintained by working-directory actions. Directories are equal peers except\nwhen the agent advertises\n{@link MultipleWorkingDirectoriesCapability.immutablePrimary} without\n{@link MultipleWorkingDirectoriesCapability.primaryReplacement} (the first\nentry is then a fixed process root), or advertises `primaryReplacement`\n(the first entry is a protected, replaceable primary slot). Individual chats\nMAY restrict to a subset via\n{@link ChatSummary.workingDirectories | their own `workingDirectories`}; a\nchat that sets none operates against this full set.",
    )
    annotations: AnnotationsSummary | None = Field(
        default=None,
        description="Lightweight summary of this session's inline annotations channel\n(`ahp-annotations:/<uuid>`). Surfaced so badge UI can render\nannotation / entry counts without subscribing. Absent when the session\ndoes not expose an annotations channel.",
    )
    resource: URI | None = Field(default=None, description="Session URI")
    created_at: str | None = Field(
        default=None,
        alias="createdAt",
        description='Creation timestamp (ISO 8601, e.g. `"2025-03-10T18:42:03.123Z"`)',
    )
    modified_at: str | None = Field(
        default=None,
        alias="modifiedAt",
        description='Last modification timestamp (ISO 8601, e.g. `"2025-03-10T18:42:03.123Z"`)',
    )
    changes: ChangesSummary | None = Field(
        default=None,
        description="Aggregate summary of file changes associated with this session. Servers\nmay populate this to give clients a quick at-a-glance view of the\nsession's footprint (e.g., for list rendering) without requiring the\nclient to subscribe to a changeset.",
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Lightweight server-defined metadata clients may use for the session\npresentation. The protocol does not interpret these values; producers\nSHOULD keep the payload small because summaries appear in session lists\nand session notifications.",
    )
    chats: list[SessionChatSummary] | None = Field(
        default=None, description="Lightweight host-authoritative ordered chat catalog."
    )
    default_chat: URI | None = Field(
        default=None,
        alias="defaultChat",
        description="Chat that receives input when none is selected, independent of catalog position.",
    )


class SessionSummaryChangedParams(BaseModel):
    """Broadcast to all clients subscribed to the root channel when an existing
    session's summary changes (title, status, `modifiedAt`, model, working
    directory, read/done state, or diff statistics).

    This notification lets clients that maintain a cached session list — for
    example, the result of a previous `listSessions()` call — stay in sync with
    in-flight sessions without having to subscribe to every session URI
    individually. It is complementary to, not a replacement for,
    `root/sessionAdded` and `root/sessionRemoved`: those signal lifecycle
    (creation/disposal), while this signals summary-level mutations on an
    already-known session.

    Semantics:

    - Only fields present in `changes` have new values; omitted fields are
      unchanged on the client's cached summary.
    - Identity fields (`resource`, `provider`, `createdAt`) never change and
      are not carried.
    - Like all protocol notifications, this is ephemeral: it is **not**
      replayed on reconnect. On reconnect, clients should re-fetch the full
      catalog via `listSessions()` as usual.
    - The server SHOULD emit this notification whenever any mutable field on
      {@link SessionSummary | `SessionSummary`} changes for a session the
      server has surfaced via `listSessions()` or `root/sessionAdded`.
      Servers MAY coalesce or debounce updates for noisy fields (for example,
      `modifiedAt` bumps while a turn is streaming) at their discretion.
    - Clients that have no cached entry for `session` MAY ignore the
      notification; it is not a substitute for `root/sessionAdded`."""

    channel: URI = Field(description="Channel URI this notification belongs to (the root channel)")
    session: URI = Field(description="URI of the session whose summary changed")
    changes: SessionSummaryChangedParamsChanges = Field(
        description="Mutable summary fields that changed; omitted fields are unchanged.\n\nIdentity fields (`resource`, `provider`, `createdAt`) never change and\nMUST be omitted by senders; receivers SHOULD ignore them if present.\nWhen `chats` is present, it replaces the complete compact chat catalog.",
    )


class TcpDataParams(BaseModel):
    """Bytes in the sender's direction: from the client to the destination, or from
    the destination to the client.

    The receiver writes the decoded bytes in the order received. The boundaries
    between `tcp/data` notifications have no meaning. Data is not sent again
    after the AHP connection is lost.

    Stability: 1.0 - Early development."""

    channel: URI = Field(description="The URI of the TCP channel.")
    data: Annotated[str, Field(min_length=1)] = Field(
        description="The bytes, as padded RFC 4648 base64 without whitespace."
    )


class TcpEofParams(BaseModel):
    """Ends the sender's direction after the data that it has already sent, like a
    TCP FIN. The other direction can continue. The sender MUST NOT send more
    `tcp/data` after `tcp/eof`.

    This notification counts against the window, so the sender may have to wait
    for credit before sending it. A receiver MUST release `tcp/data` as it writes
    the bytes, without waiting for `tcp/eof`.

    Stability: 1.0 - Early development."""

    channel: URI = Field(description="The URI of the TCP channel.")


class TcpResetParams(BaseModel):
    """Aborts the connection in both directions, like a TCP RST.

    The sender discards data that it has not yet sent. The receiver discards data
    that it has not yet written, and closes its own side of the connection. The
    host sends `tcp/reset` when the destination connection fails or is reset, or
    when the client sends invalid data. The client sends it to abort the
    connection without waiting for buffered data to be written. After `tcp/reset`,
    neither peer sends more data on the channel.

    Unlike `tcp/data` and `tcp/eof`, this notification does not count against the
    window, so it can be sent when the window is full.

    Stability: 1.0 - Early development."""

    channel: URI = Field(description="The URI of the TCP channel.")


type ProtocolNotification = (
    AuthRequiredParams
    | ChannelFrameParams
    | ChannelCreditParams
    | ChannelSnapshotParams
    | SessionAddedParams
    | SessionRemovedParams
    | SessionSummaryChangedParams
    | ProgressParams
    | OtlpExportLogsParams
    | OtlpExportTracesParams
    | OtlpExportMetricsParams
    | TcpDataParams
    | TcpEofParams
    | TcpResetParams
)
"""Discriminated union of all protocol notifications."""


class ReconnectParams(BaseModel):
    """Re-establishes a dropped connection. The server replays missed actions or
    provides fresh snapshots."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-root://"] = "ahp-root://"
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    client_id: str = Field(
        alias="clientId", description="Client identifier from the original connection"
    )
    last_seen_server_seq: float = Field(
        alias="lastSeenServerSeq", description="Last `serverSeq` the client received"
    )
    subscriptions: list[URI] = Field(description="URIs the client was subscribed to")
    windows: ChannelDeliveryResumeOptions | None = Field(
        default=None,
        description="Windowed subscriptions that the client wants to keep. Each channel MUST\nalso be in `subscriptions` and MUST appear only once. These subscriptions\nare not included in the result's `actions` or `snapshots`.\n\nStability: 1.0 - Early development.",
    )


class ReconnectReplayResult(BaseModel):
    """Reconnect result when the server can replay from the requested sequence.

    The server MUST include all replayed data for ordinary subscriptions in the
    response. Windowed subscriptions recover through their own data messages."""

    type: Literal["replay"] = Field(default="replay", description="Discriminant")
    actions: list[ActionEnvelope] = Field(
        description="Missed action envelopes since `lastSeenServerSeq`"
    )
    missing: list[URI] = Field(
        description="URIs from `ReconnectParams.subscriptions` that the server cannot resume.\nThis includes resources that no longer exist (e.g. disposed sessions or\nterminals) as well as resources the client is no longer permitted to\nobserve. Clients SHOULD drop these from their local subscription set.",
    )
    windows: ChannelDeliveryResumeResult | None = Field(
        default=None,
        description="Windowed subscriptions that the server kept. Their data is sent separately.\nThe server MUST omit this field unless the request contained `windows`,\nand MUST list only channels from the request.\n\nStability: 1.0 - Early development.",
    )


class ReconnectSnapshotResult(BaseModel):
    """Reconnect result when the gap exceeds the replay buffer."""

    type: Literal["snapshot"] = Field(default="snapshot", description="Discriminant")
    snapshots: list[Snapshot] = Field(
        description="Fresh snapshots for each resumed ordinary subscription. Windowed\nsubscriptions are not included; they recover through their own data\nmessages, as described by `windows`. The server MAY leave out a channel\nwhose state has no fields ({@link EmptyState}).",
    )
    windows: ChannelDeliveryResumeResult | None = Field(
        default=None,
        description="Windowed subscriptions that the server kept. Each one has its own\n`recovery` value, which does not depend on this result's type. The server\nMUST omit this field unless the request contained `windows`, and MUST list\nonly channels from the request.\n\nStability: 1.0 - Early development.",
    )


type ReconnectResult = Annotated[
    ReconnectReplayResult | ReconnectSnapshotResult, Field(discriminator="type")
]
"""Result of the `reconnect` command."""


class ResolveSessionConfigParams(BaseModel):
    """Iteratively resolves the session configuration schema. The client sends the
    current partial session config and any user-filled metadata values. The server
    returns a property schema describing what additional metadata is needed,
    contextual to the current selections.

    The client calls this command whenever the user changes a significant input
    (e.g. picks a working directory, toggles a property). Each response returns
    the full current property set (not a delta). The returned `values` contain
    server-resolved defaults to pass to `createSession`."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-root://"] = "ahp-root://"
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    provider: str | None = Field(default=None, description="Agent provider ID")
    working_directory: URI | None = Field(
        default=None, alias="workingDirectory", description="Working directory for the session"
    )
    config: dict[str, Any] | None = Field(
        default=None, description="Current user-filled configuration values"
    )


class ResolveSessionConfigResult(BaseModel):
    """Result of the `resolveSessionConfig` command."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    schema_: SessionConfigSchema = Field(
        alias="schema",
        description="JSON Schema describing available configuration properties given the current context",
    )
    values: dict[str, Any] = Field(
        description="Current configuration values (echoed back with server-resolved defaults applied)",
    )


class ResourceCopyParams(BaseModel):
    """Copies a resource from one URI to another on the server's filesystem.

    If the destination already exists, it is overwritten unless `failIfExists`
    is set.

    Like all `resource*` methods, `resourceCopy` is symmetrical and MAY be
    sent in either direction."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-root://"] = "ahp-root://"
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    source: URI = Field(description="Source URI to copy from")
    destination: URI = Field(description="Destination URI to copy to")
    fail_if_exists: bool | None = Field(
        default=None,
        alias="failIfExists",
        description="If `true`, the server MUST fail if the destination already exists instead\nof overwriting it.",
    )


class ResourceCopyResult(BaseModel):
    """Result of the `resourceCopy` command.

    An empty object on success."""

    model_config = ConfigDict(extra="allow")


class ResourceDeleteParams(BaseModel):
    """Deletes a resource at a URI on the server's filesystem.

    Like all `resource*` methods, `resourceDelete` is symmetrical and MAY be
    sent in either direction."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-root://"] = "ahp-root://"
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    uri: URI = Field(description="URI of the resource to delete")
    recursive: bool | None = Field(
        default=None,
        description="If `true` and the target is a directory, delete it and all its contents\nrecursively. If `false` (default), deleting a non-empty directory MUST fail.",
    )


class ResourceDeleteResult(BaseModel):
    """Result of the `resourceDelete` command.

    An empty object on success."""

    model_config = ConfigDict(extra="allow")


class ResourceListParams(BaseModel):
    """Lists directory entries at a file URI on the server's filesystem.

    This is intended for remote folder pickers and similar UI that needs to let
    users navigate the server's local filesystem.

    The server MUST return success only if the target exists and is a directory.
    If the target does not exist, is not a directory, or cannot be accessed, the
    server MUST return a JSON-RPC error.

    Like all `resource*` methods, `resourceList` is symmetrical and MAY be
    sent in either direction."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-root://"] = "ahp-root://"
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    uri: URI = Field(description="Directory URI on the server filesystem")


class ResourceListResult(BaseModel):
    """Result of the `resourceList` command."""

    entries: list[DirectoryEntry] = Field(
        description="Entries directly contained in the requested directory"
    )


class ResourceMkdirParams(BaseModel):
    """Creates a directory on the server's filesystem with `mkdir -p` semantics.

    The server MUST create any missing parent directories. Creating a
    directory that already exists is a no-op success. If `uri` already
    exists but is **not** a directory, the server MUST fail with
    `AlreadyExists`.

    Like all `resource*` methods, `resourceMkdir` is symmetrical and MAY be
    sent in either direction."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-root://"] = "ahp-root://"
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    uri: URI = Field(description="Directory URI to create (parents created as needed).")


class ResourceMkdirResult(BaseModel):
    """Result of the `resourceMkdir` command.

    An empty object on success."""

    model_config = ConfigDict(extra="allow")


class ResourceMoveParams(BaseModel):
    """Moves (renames) a resource from one URI to another on the server's filesystem.

    If the destination already exists, it is overwritten unless `failIfExists`
    is set.

    Like all `resource*` methods, `resourceMove` is symmetrical and MAY be
    sent in either direction."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-root://"] = "ahp-root://"
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    source: URI = Field(description="Source URI to move from")
    destination: URI = Field(description="Destination URI to move to")
    fail_if_exists: bool | None = Field(
        default=None,
        alias="failIfExists",
        description="If `true`, the server MUST fail if the destination already exists instead\nof overwriting it.",
    )


class ResourceMoveResult(BaseModel):
    """Result of the `resourceMove` command.

    An empty object on success."""

    model_config = ConfigDict(extra="allow")


class ResourceReadParams(BaseModel):
    """Reads the content of a resource by URI.

    Content references keep the state tree small by storing large data (images,
    long tool outputs) by reference rather than inline.

    Binary content (images, etc.) MUST use `base64` encoding. Text content MAY
    use `utf-8` encoding.

    Like all `resource*` methods, `resourceRead` is symmetrical and MAY be
    sent in either direction. Hosts use it to fetch content from a
    client-published URI (e.g. `virtual://my-client/...` plugins); clients
    use it to read host-side files. The receiver enforces access via the
    same permission/`resourceRequest` flow regardless of which peer initiated.

    A peer SHOULD serve reads of the URIs that it publishes as content, such as
    content references and canvas sources. This includes HTTP(S) URLs that the
    other peer might not be able to reach, such as a development server on the
    host's loopback interface.

    A sender MAY read part of a resource by including
    {@link ResourceReadParams.position | `position`} and/or
    {@link ResourceReadParams.length | `length`}.

    - A receiver that honors the range SHOULD return only the requested bytes
      and MUST include {@link ResourceReadResult.size | `size`}, the total size
      of the resource in bytes.
    - A receiver that does not honor the range ignores `position` and `length`
      and returns the whole resource without `size`. A sender MUST treat a
      result without `size` as the whole resource.
    - A ranged result MUST NOT split a UTF-8 sequence, if returned with `utf-8` encoding.
    - A `position` at or past the end of the resource returns empty `data`."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-root://"] = "ahp-root://"
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    uri: str = Field(description="Content URI to read, such as one from a `ContentRef`")
    encoding: ContentEncoding | None = Field(
        default=None,
        description="Preferred encoding for the returned data (default: server-chosen)",
    )
    position: Annotated[int, Field(ge=0)] | None = Field(
        default=None,
        description="Byte offset to start reading at. Defaults to `0`. A receiver that does\nnot honor byte ranges ignores it and returns the whole resource.",
    )
    length: Annotated[int, Field(ge=0)] | None = Field(
        default=None,
        description="Maximum number of bytes to return from {@link position}. Defaults to the\nrest of the resource. A receiver that does not honor byte ranges ignores\nit and returns the whole resource.",
    )


class ResourceReadResult(BaseModel):
    """Result of the `resourceRead` command.

    The server SHOULD honor the `encoding` requested in the params. If the
    server cannot provide the requested encoding, it MUST fall back to either
    `base64` or `utf-8`.

    Unless {@link size} is present, the result contains the whole resource."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    data: str = Field(description="Content encoded as a string")
    encoding: ContentEncoding = Field(description="How `data` is encoded")
    content_type: str | None = Field(
        default=None,
        alias="contentType",
        description='Content type (e.g. `"image/png"`, `"text/plain"`)',
    )
    size: Annotated[int, Field(ge=0)] | None = Field(
        default=None,
        description="Total size of the resource in bytes. Present if and only if the receiver\nhonored the byte range in {@link ResourceReadParams.position} and\n{@link ResourceReadParams.length}; when absent, `data` is the whole\nresource.",
    )


class ResourceRequestResult(BaseModel):
    """Result of the `resourceRequest` command.

    An empty object on success."""

    model_config = ConfigDict(extra="allow")


class ResourceResolveParams(BaseModel):
    """Resolves a resource — the combination of POSIX `stat` and `realpath`.

    `resourceResolve` returns metadata about the resource together with its
    canonical URI after symlink resolution. Use this in place of any
    `resourceExists` shim: a missing resource MUST surface as a `NotFound`
    JSON-RPC error rather than a success with a sentinel value. Callers that
    truly need a boolean check should attempt `resourceResolve` and treat
    `NotFound` as "does not exist".

    Like all `resource*` methods, `resourceResolve` is symmetrical and MAY be
    sent in either direction."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-root://"] = "ahp-root://"
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    uri: URI = Field(description="URI to resolve")
    follow_symlinks: bool | None = Field(
        default=None,
        alias="followSymlinks",
        description="When `true` (default), follow symlinks and report the metadata of the\nlink target — and set `uri` in the result to the canonical (realpath)\nURI. When `false`, stat the link itself (lstat semantics) and report\n`type: 'symlink'`.",
    )


type ResourceType = Literal["file", "directory", "symlink"]
"""Discriminant for {@link ResourceResolveResult.type}."""


class ResourceResolveResult(BaseModel):
    """Result of the `resourceResolve` command."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    uri: URI = Field(
        description="Canonical URI after symlink resolution. Equal to the requested URI when\n`followSymlinks` is `false` or the URI does not traverse a symlink.",
    )
    type: ResourceType = Field(description="Resource kind.")
    size: float | None = Field(
        default=None,
        description="Size in bytes. Omitted for directories when the provider cannot\ncheaply compute it.",
    )
    mtime: str | None = Field(
        default=None, description="Last-modified time in ISO 8601 format, when known."
    )
    ctime: str | None = Field(
        default=None, description="Creation time in ISO 8601 format, when known."
    )
    content_type: str | None = Field(
        default=None,
        alias="contentType",
        description='Sniffed MIME type, when known (e.g. `"text/plain"`, `"image/png"`).',
    )
    etag: str | None = Field(
        default=None,
        description="Opaque per-provider version token. When present, pass it as\n{@link ResourceWriteParams.ifMatch} on a subsequent `resourceWrite` to\ndetect concurrent modifications.",
    )


type ResourceWriteMode = Literal["truncate", "append", "insert"]
"""How {@link ResourceWriteParams.data} is placed within the target file.

Each mode interprets {@link ResourceWriteParams.position} differently:

- `truncate` (default): rooted at the **start** of the file. The file is
  truncated at `position` (0 by default) and `data` is written from that
  offset, so the resulting file is `existing[0..position] + data`. With
  `position` omitted this is a full overwrite.
- `append`: rooted at the **end** of the file. `position` counts bytes
  backwards from EOF, so `position: 0` (the default) writes at EOF —
  POSIX append — and `position: 5` inserts `data` 5 bytes before the
  current EOF, shifting those trailing 5 bytes after the inserted region.
  The server MUST evaluate the effective EOF and write atomically with
  respect to other appenders so concurrent `append` writes do not
  clobber each other.
- `insert`: rooted at the **start** of the file. `position` (0 by default)
  is the byte offset at which `data` is spliced in; bytes at or after
  `position` are shifted right by `data.length`. `insert` always grows
  the file — use `truncate` to overwrite bytes in place."""


class ResourceWriteParams(BaseModel):
    """Writes content to a file on the server's filesystem.

    Binary content (images, etc.) MUST use `base64` encoding. Text content MAY
    use `utf-8` encoding.

    If the file does not exist, it is created. If the file already exists, the
    effect on existing bytes depends on {@link ResourceWriteParams.mode}:
    `truncate` (default) overwrites from the chosen offset onward, `append`
    preserves all existing bytes and adds `data` at a position rooted at EOF,
    and `insert` preserves all existing bytes and splices `data` in at an
    offset rooted at the start of the file.

    Like all `resource*` methods, `resourceWrite` is symmetrical and MAY be
    sent in either direction."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-root://"] = "ahp-root://"
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    uri: URI = Field(description="Target file URI on the server filesystem")
    data: str = Field(description="Content encoded as a string")
    encoding: ContentEncoding = Field(description="How `data` is encoded")
    content_type: str | None = Field(
        default=None,
        alias="contentType",
        description='Content type (e.g. `"text/plain"`, `"image/png"`)',
    )
    create_only: bool | None = Field(
        default=None,
        alias="createOnly",
        description="If `true`, the server MUST fail if the file already exists instead of\noverwriting it. Useful for safe creation of new files.",
    )
    mode: ResourceWriteMode | None = Field(
        default=None,
        description="How `data` is placed within the target file. Defaults to `'truncate'`\n(full overwrite) when omitted. See {@link ResourceWriteMode} for the\nmeaning of each mode and how it interprets {@link position}.",
    )
    position: float | None = Field(
        default=None,
        description="Byte offset interpreted according to {@link mode}. Defaults to `0`.\n- `truncate`: offset from the start of the file at which to truncate\n  before writing.\n- `append`: bytes back from EOF at which to insert `data`.\n- `insert`: offset from the start of the file at which to splice in\n  `data`.",
    )
    if_match: str | None = Field(
        default=None,
        alias="ifMatch",
        description="Optimistic-concurrency token previously returned by\n{@link ResourceResolveResult.etag}. When set, the server MUST fail with\n`Conflict` if the current `etag` does not match — preventing lost\nupdates between a `resourceResolve` and a subsequent `resourceWrite`.",
    )


class ResourceWriteResult(BaseModel):
    """Result of the `resourceWrite` command.

    An empty object on success."""

    model_config = ConfigDict(extra="allow")


class RunAutomationParams(BaseModel):
    """Start a manual run of an automation.

    Manual execution is independent of {@link AutomationDefinition.enabled}.
    The host persists the run before beginning session side effects."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-automations://"] = Field(
        default="ahp-automations://", description="Manual runs are scoped to the catalogue channel."
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    automation: URI = Field(description="Target {@link AutomationEntry.resource}.")
    request_id: str = Field(
        alias="requestId",
        description="Durable client-generated idempotency key. Retrying with the same key and\nautomation MUST return the original run URI rather than create another\nrun.",
    )


class RunAutomationResult(BaseModel):
    """Result identifying the existing or newly created run."""

    resource: URI = Field(
        description="Subscribable `ahp-automation-run:` URI matching {@link AutomationRunState.resource}.",
    )


class SessionConfigCompletionsParams(BaseModel):
    """Queries the server for allowed values of a dynamic session config property.

    Used when a property in the schema returned by `resolveSessionConfig` has
    `enumDynamic: true`. The client sends a search query and receives matching
    values with display metadata."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: Literal["ahp-root://"] = "ahp-root://"
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    provider: str | None = Field(default=None, description="Agent provider ID")
    working_directory: URI | None = Field(
        default=None, alias="workingDirectory", description="Working directory for the session"
    )
    config: dict[str, Any] | None = Field(
        default=None,
        description="Current user-filled configuration values (provides context for the query)",
    )
    property: str = Field(description="Property id from the schema to query values for")
    query: str | None = Field(
        default=None,
        description="Search filter text (empty or omitted returns default/recent values)",
    )


class SessionConfigValueItem(BaseModel):
    """A single value item returned by `sessionConfigCompletions`."""

    value: str = Field(description="The value to store in config")
    label: str = Field(description="Human-readable display label")
    description: str | None = Field(default=None, description="Optional secondary description")


class SessionConfigCompletionsResult(BaseModel):
    """Result of the `sessionConfigCompletions` command."""

    items: list[SessionConfigValueItem] = Field(description="Matching value items")


class SessionInputRequestBase(BaseModel):
    """Fields common to every {@link SessionInputRequest} variant."""

    id: str = Field(
        description="Stable key for this entry, unique within the session's\n{@link SessionState.inputNeeded} list. The host derives it however it likes\n(for example from the chat URI plus the underlying request or tool-call\nid); consumers MUST treat it as opaque. It is the key for the\n`session/inputNeededSet` / `session/inputNeededRemoved` upsert convention.",
    )
    chat: URI = Field(
        description="The chat the underlying request lives in. This is the channel a client\ndispatches its response to — it does not need to have subscribed to that\nchat first.",
    )


class SessionMetadata(BaseModel):
    """Metadata shared between the full {@link SessionState} (delivered when a
    client subscribes to a session's URI) and the lightweight
    {@link SessionSummary} (carried in the root-channel session catalog).

    These fields describe the session at a glance and appear in both places.
    `SessionState` owns the authoritative values for a subscribed session;
    `SessionSummary` mirrors them into the catalog so clients that only render a
    session list don't have to subscribe to every session URI. The host keeps
    the catalog in sync via `root/sessionSummaryChanged`."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    provider: str = Field(description="Agent provider ID")
    title: str = Field(description="Session title")
    status: SessionStatus = Field(description="Current session status")
    activity: str | None = Field(
        default=None,
        description="Human-readable description of what the session is currently doing",
    )
    origin: SessionOrigin | None = Field(
        default=None,
        description="Durable {@link AutomationSessionOrigin}, when an automation run created this session.",
    )
    project: ProjectInfo | None = Field(
        default=None, description="Server-owned project for this session"
    )
    working_directories: list[URI] | None = Field(
        default=None,
        alias="workingDirectories",
        description="The working directories the session's agent has tool access to, as\nmaintained by working-directory actions. Directories are equal peers except\nwhen the agent advertises\n{@link MultipleWorkingDirectoriesCapability.immutablePrimary} without\n{@link MultipleWorkingDirectoriesCapability.primaryReplacement} (the first\nentry is then a fixed process root), or advertises `primaryReplacement`\n(the first entry is a protected, replaceable primary slot). Individual chats\nMAY restrict to a subset via\n{@link ChatSummary.workingDirectories | their own `workingDirectories`}; a\nchat that sets none operates against this full set.",
    )
    annotations: AnnotationsSummary | None = Field(
        default=None,
        description="Lightweight summary of this session's inline annotations channel\n(`ahp-annotations:/<uuid>`). Surfaced so badge UI can render\nannotation / entry counts without subscribing. Absent when the session\ndoes not expose an annotations channel.",
    )


class SubscriptionDeliveryOptions(BaseModel):
    """Delivery preferences for one subscription. They do not allow a server to
    exceed the limits of a windowed subscription."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    max_latency_ms: float | None = Field(
        default=None,
        alias="maxLatencyMs",
        description="The longest time, in milliseconds, that the server should hold updates for\nthis subscription in order to combine them. The server MUST NOT combine\nupdates unless the combined update produces the same state and the client\nstill receives every event that the channel requires. A value of `0` asks\nthe server not to delay updates.",
    )


class SubscribeView(BaseModel):
    """Optional client-requested shape for a subscription snapshot."""

    turns: float | None = Field(
        default=None,
        description="Advisory number of most-recent completed turns to expose in a chat\nsnapshot.\n\nServers MAY return more or fewer turns than requested. When omitted, the\nhost MUST return all retained turns. When older turns remain available, the\nreturned {@link ChatState} carries `turnsNextCursor`; clients pass that\ncursor to `fetchTurns` to ask the host to page more turns into the chat\nstate.",
    )


class SubscribeParams(BaseModel):
    """Subscribe to a URI-identified channel.

    With ordinary delivery, the result contains a snapshot of the channel's
    state; the server MAY omit it for a channel whose state has no fields. With
    windowed delivery, the result contains `flowControl` instead,
    and the snapshot is sent in a `channel/snapshot` notification.

    A client has at most one subscription to each channel. A `subscribe` for a
    channel that the client is already subscribed to changes the existing
    subscription, for example its window, without losing data. Windowed counters
    continue if the subscription was already windowed."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    channel: URI = Field(description="Channel URI this command targets.")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Optional JSON-serializable metadata associated with this request.\nReceivers MUST ignore keys they do not understand.",
    )
    delivery: SubscriptionDeliveryOptions | None = Field(
        default=None,
        description="Asks the server to limit how long it holds updates. If absent, the server\nuses its default behavior.",
    )
    view: SubscribeView | None = Field(
        default=None,
        description="Asks for a smaller snapshot. A server that does not support the requested\nview ignores it. Clients MUST accept more state than they requested.",
    )
    flow_control: SubscriptionFlowControlOptions | None = Field(
        default=None,
        alias="flowControl",
        description="Offers windowed delivery for this subscription. The server accepts by\nreturning `flowControl` in the result. If the result does not contain\n`flowControl`, the subscription uses ordinary delivery.\n\nStability: 1.0 - Early development.",
    )


class SubscribeResult(BaseModel):
    """Result of the `subscribe` command.

    With ordinary delivery, `snapshot` is present, except that the server MAY
    omit it for a channel whose state has no fields. With windowed delivery,
    `flowControl` is present and `snapshot` MUST be absent. The server sends the
    snapshot in a `channel/snapshot` notification."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    snapshot: Snapshot | None = Field(
        default=None,
        description="Snapshot of the subscribed channel's state. Present with ordinary delivery,\nexcept that the server MAY omit it for a channel whose state has no fields\n({@link EmptyState}). With windowed delivery, the snapshot is sent in a\n`channel/snapshot` notification instead.",
    )
    flow_control: ChannelFlowControl | None = Field(
        default=None,
        alias="flowControl",
        description="The limits that the server accepted for windowed delivery. The server sends\nthis result before any data message for the subscription. The client MUST be\nready to process data messages as soon as it receives this result, and can\nsend data messages without waiting for the snapshot.\n\nStability: 1.0 - Early development.",
    )


class ToolCallActionBase(BaseModel):
    """Base interface for all tool-call-scoped actions, carrying the common turn
    and tool call identifiers. The owning chat URI is identified by the
    enclosing {@link ActionEnvelope}'s `channel` field."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    turn_id: str = Field(alias="turnId", description="Turn identifier")
    tool_call_id: str = Field(alias="toolCallId", description="Tool call identifier")
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this tool call.\n\nClients MAY look for well-known keys here to provide enhanced UI.\nFor example, a `ptyTerminal` key with `{ input: string; output: string }`\nindicates the tool operated on a terminal (both `input` and `output` may\ncontain escape sequences).",
    )


class ToolCallBase(BaseModel):
    """Metadata common to all tool call states."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    tool_call_id: str = Field(alias="toolCallId", description="Unique tool call identifier")
    tool_name: str = Field(
        alias="toolName", description="Internal tool name (for debugging/logging)"
    )
    display_name: str = Field(alias="displayName", description="Human-readable tool name")
    intention: str | None = Field(
        default=None,
        description="Human-readable description of what the tool invocation intends to do",
    )
    contributor: ToolCallContributor | None = Field(
        default=None, description="Reference to the contributor of the tool being called."
    )
    meta: dict[str, Any] | None = Field(
        default=None,
        alias="_meta",
        description="Additional provider-specific metadata for this tool call.\n\nThis MAY include a `ui` field corresponding to the MCP Apps (SEP-1865)\n`McpUiToolMeta` found in MCP tool calls, which may be used in combination\nwith the {@link contributor} to serve MCP Apps.",
    )


class ToolCallParameterFields(BaseModel):
    """Properties available once tool call parameters are fully received."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    invocation_message: StringOrMarkdown = Field(
        alias="invocationMessage", description="Message describing what the tool will do"
    )
    tool_input: ToolInput | None = Field(
        default=None,
        alias="toolInput",
        description="Final tool input.\n\nReferenced input is mutable until the tool call leaves\n`pending-confirmation`. When the client confirms with `editedToolInput`,\nthe host MUST replace the resource contents before echoing the accepted\nconfirmation action. Clients MUST NOT cache tool input across confirmation.",
    )


class ToolCallPostConfirmationFields(BaseModel):
    """Fields present on every tool call state that exists **after** confirmation
    has been resolved: {@link ToolCallRunningState}, {@link ToolCallAuthRequiredState},
    {@link ToolCallPendingResultConfirmationState}, and {@link ToolCallCompletedState}.
    `ToolCallPendingConfirmationState` (not yet confirmed) and
    `ToolCallCancelledState` (the denial path — never ran) don't satisfy this
    invariant, so they keep their own `selectedOption` field independently
    rather than extending this one."""

    model_config = ConfigDict(validate_by_name=True, serialize_by_alias=True)

    confirmed: ToolCallConfirmationReason = Field(
        description="How the tool was confirmed for execution"
    )
    selected_option: ConfirmationOption | None = Field(
        default=None,
        alias="selectedOption",
        description="The confirmation option the user selected, if confirmation options were provided",
    )


class ToolCallRiskAssessmentBase(BaseModel):
    kind: ToolCallRiskAssessmentKind = "judge"


class UnsubscribeParams(BaseModel):
    """Stop receiving updates for a channel."""

    channel: URI = Field(description="Channel URI to unsubscribe from")
