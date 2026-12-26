"""Simplified observability registry using Logfire with single backend."""

import os
from typing import TYPE_CHECKING
from urllib.parse import quote

import logfire

from agentpool.log import get_logger
from agentpool_config.observability import (
    ArizePhoenixObservabilityConfig,
    CustomObservabilityConfig,
    LogfireObservabilityConfig,
)


if TYPE_CHECKING:
    from collections.abc import Mapping

    from agentpool_config.observability import ObservabilityConfig, ObservabilityProviderConfig

logger = get_logger(__name__)


class ObservabilityRegistry:
    """Simplified registry that configures Logfire for single backend export."""

    def __init__(self) -> None:
        self._configured = False

    def configure_observability(self, observability_config: ObservabilityConfig) -> None:
        """Configure Logfire for single backend export.

        Args:
            observability_config: Configuration for observability
        """
        if not observability_config.enabled or not observability_config.provider:
            logger.debug("Observability disabled or no provider configured")
            return

        if self._configured:
            logger.warning("Observability already configured, skipping")
            return

        config = observability_config.provider
        if not config.enabled:
            logger.debug("Provider is disabled", provider=config.type)
            return

        _setup_otel_environment(config)  # Configure OTEL env variables based on provider
        token = advanced = None
        if isinstance(config, LogfireObservabilityConfig):
            token = config.token.get_secret_value() if config.token else None
            advanced = logfire.AdvancedOptions(base_url=config.base_url)
        logfire.configure(
            service_name=config.service_name,
            environment=config.environment,
            console=False,
            send_to_logfire=(config.type == "logfire"),
            token=token,
            advanced=advanced,
        )
        logfire.instrument_pydantic_ai()
        logfire.instrument_mcp()
        # Note: structlog logs are captured via StructlogProcessor in log.py

        self._configured = True
        logger.info("Configured observability", provider=config.type)


def _as_list(values: Mapping[str, str]) -> str:
    """``values`` as an OTEL environment variable has them (percent-encoded)."""
    return ",".join(f"{name}={quote(value)}" for name, value in values.items())


def _setup_otel_environment(config: ObservabilityProviderConfig) -> None:
    """Set up OTEL environment variables for the configured backend."""
    attributes: dict[str, str] = {}
    if config.service_name:
        attributes["service.name"] = config.service_name
    if config.environment:
        attributes["deployment.environment.name"] = config.environment
    if isinstance(config, ArizePhoenixObservabilityConfig):
        attributes |= config._resource_attributes
    if attributes:
        os.environ["OTEL_RESOURCE_ATTRIBUTES"] = _as_list(attributes)

    if isinstance(config, LogfireObservabilityConfig):
        return  # Logfire sends to its own platform: an endpoint would get each span as well
    if isinstance(config, CustomObservabilityConfig):
        endpoint = config.endpoint
        headers = config.headers
    else:
        endpoint = config._endpoint
        headers = config._headers

    # Set standard OTEL environment variables
    os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = endpoint
    os.environ["OTEL_EXPORTER_OTLP_PROTOCOL"] = config.protocol
    if headers:
        os.environ["OTEL_EXPORTER_OTLP_HEADERS"] = _as_list(headers)
    logger.debug("Set OTEL environment", endpoint=endpoint, protocol=config.protocol)


# Global registry instance
registry = ObservabilityRegistry()
