"""Configuration models for observability providers."""

from typing import Annotated, Any, Literal

from pydantic import ConfigDict, Field, PrivateAttr, SecretStr
from schemez import Schema


class BaseObservabilityConfig(Schema):
    """Base configuration for observability endpoints."""

    type: str = Field(title="Observability provider type")
    """Observability provider type."""

    enabled: bool = Field(default=True, title="Provider enabled")
    """Provider enabled state."""

    service_name: str | None = Field(
        default=None,
        examples=["agentpool", "my-ai-service", "production-bot"],
        title="Service name",
    )
    environment: str | None = Field(
        default=None,
        examples=["production", "staging", "development"],
        title="Environment",
    )
    protocol: Literal["http/protobuf", "grpc", "http/json"] = Field(
        default="http/protobuf",
        examples=["http/protobuf", "grpc", "http/json"],
        title="Protocol",
    )


class OtelDesktopViewerConfig(BaseObservabilityConfig):
    """Configuration for OTEL desktop viewer endpoint."""

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "OTEL Desktop Viewer"})

    type: Literal["otel-desktop-viewer"] = "otel-desktop-viewer"
    """OTEL desktop viewer endpoint type."""

    _endpoint: str = PrivateAttr(default="http://localhost:4318")
    _headers: dict[str, str] = PrivateAttr(default_factory=dict)


class LogfireObservabilityConfig(BaseObservabilityConfig):
    """Configuration for Logfire endpoint."""

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "Logfire"})

    type: Literal["logfire"] = "logfire"
    """Logfire endpoint type."""

    token: SecretStr | None = Field(default=None, title="Logfire token")
    """Logfire token."""

    region: Literal["us", "eu"] = Field(default="us", examples=["us", "eu"], title="Region")
    """Logfire region. If not set, the token's own region."""

    @property
    def base_url(self) -> str | None:
        """Address of the configured region (None: the one the token names)."""
        if "region" not in self.model_fields_set:
            return None
        return f"https://logfire-{self.region}.pydantic.dev"


class LangsmithObservabilityConfig(BaseObservabilityConfig):
    """Configuration for Langsmith endpoint."""

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "Langsmith"})

    type: Literal["langsmith"] = "langsmith"
    """Langsmith observability configuration."""

    api_key: SecretStr | None = Field(default=None, title="Langsmith API key")
    """Langsmith API key."""

    project_name: str | None = Field(
        default=None,
        examples=["my-project", "ai-agents", "production"],
        title="Project name",
    )

    _endpoint: str = PrivateAttr(default="https://api.smith.langchain.com/otel")
    _headers: dict[str, str] = PrivateAttr(default_factory=dict)

    def model_post_init(self, __context: Any, /) -> None:
        """Compute private attributes from user config."""
        if self.api_key:
            self._headers["x-api-key"] = self.api_key.get_secret_value()
        if self.project_name:
            self._headers["Langsmith-Project"] = self.project_name


class AgentOpsObservabilityConfig(BaseObservabilityConfig):
    """Configuration for AgentOps endpoint."""

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "AgentOps"})

    type: Literal["agentops"] = "agentops"
    """AgentOps observability configuration."""

    api_key: SecretStr | None = Field(default=None, title="AgentOps API key")
    """AgentOps API key."""

    _endpoint: str = PrivateAttr(default="https://api.agentops.ai")
    _headers: dict[str, str] = PrivateAttr(default_factory=dict)

    def model_post_init(self, __context: Any, /) -> None:
        """Compute private attributes from user config."""
        if self.api_key:
            headers = {"Authorization": f"Bearer {self.api_key.get_secret_value()}"}
            object.__setattr__(self, "_headers", headers)


class ArizePhoenixObservabilityConfig(BaseObservabilityConfig):
    """Configuration for Arize Phoenix endpoint."""

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "Arize Phoenix"})

    type: Literal["arize"] = "arize"
    """Arize observability configuration."""

    api_key: SecretStr | None = Field(default=None, title="Arize API key")
    """Arize API key."""

    space_key: str | None = Field(
        default=None,
        examples=["default", "team-space", "production-space"],
        title="Space key",
    )
    """ID of the Arize space (from its settings)."""

    model_id: str | None = Field(
        default=None,
        examples=["gpt-4", "claude-3", "my-model"],
        title="Model ID",
    )
    """Name of the Arize project (formerly: model ID). If not set, the service name."""

    _endpoint: str = PrivateAttr(default="https://otlp.arize.com")
    _headers: dict[str, str] = PrivateAttr(default_factory=dict)
    _resource_attributes: dict[str, str] = PrivateAttr(default_factory=dict)

    def model_post_init(self, __context: Any, /) -> None:
        """Compute private attributes from user config."""
        if self.api_key:
            self._headers["authorization"] = self.api_key.get_secret_value()
        if self.space_key:
            self._headers["arize-space-id"] = self.space_key
        # Arize refuses spans without it
        project = self.model_id or self.service_name or "default"
        self._resource_attributes["openinference.project.name"] = project


class AxiomObservabilityConfig(BaseObservabilityConfig):
    """Configuration for Axiom endpoint."""

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "Axiom"})

    type: Literal["axiom"] = "axiom"
    """Axiom observability configuration."""

    api_token: SecretStr | None = Field(default=None, title="Axiom API token")
    """Axiom API token with ingest permissions."""

    dataset: str = Field(
        examples=["traces", "otel-traces", "my-service-traces"],
        title="Dataset name",
    )
    """Axiom dataset name where traces are sent."""

    region: Literal["us", "eu"] | None = Field(
        default=None,
        examples=["us", "eu"],
        title="Region",
    )
    """Region (edge deployment) of the dataset. If not set, the US one."""

    _endpoint: str = PrivateAttr()
    _headers: dict[str, str] = PrivateAttr(default_factory=dict)

    def model_post_init(self, __context: Any, /) -> None:
        """Compute private attributes from user config."""
        # The exporter appends /v1/traces
        region = "eu-central-1" if self.region == "eu" else "us-east-1"
        object.__setattr__(self, "_endpoint", f"https://{region}.aws.edge.axiom.co")

        headers: dict[str, str] = {}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token.get_secret_value()}"
        headers["X-Axiom-Dataset"] = self.dataset
        object.__setattr__(self, "_headers", headers)


class CustomObservabilityConfig(BaseObservabilityConfig):
    """Configuration for custom OTEL endpoint."""

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "Custom OTEL"})

    type: Literal["custom"] = "custom"
    """Custom OTEL endpoint configuration."""

    endpoint: str = Field(
        examples=["https://otel.example.com", "http://localhost:4318"],
        title="OTEL endpoint",
    )
    """Custom OTEL endpoint URL."""

    headers: dict[str, str] = Field(default_factory=dict, title="Custom headers")
    """Custom headers for the OTEL endpoint."""


# Union of all provider configs
ObservabilityProviderConfig = Annotated[
    LogfireObservabilityConfig
    | OtelDesktopViewerConfig
    | LangsmithObservabilityConfig
    | AgentOpsObservabilityConfig
    | ArizePhoenixObservabilityConfig
    | AxiomObservabilityConfig
    | CustomObservabilityConfig,
    Field(discriminator="type"),
]


class ObservabilityConfig(Schema):
    """Global observability configuration - supports single backend only."""

    enabled: bool = Field(default=True, title="Observability enabled")
    """Whether observability is enabled."""

    provider: ObservabilityProviderConfig | None = Field(
        default=None,
        title="Observability provider",
    )
    """Single observability provider configuration."""
