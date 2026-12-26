"""Tests for the simplified observability system using Logfire."""

import os
from unittest.mock import patch

from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import OTELResourceDetector
from pydantic import SecretStr
import pytest
import requests

from agentpool.observability.observability_registry import ObservabilityRegistry
from agentpool_config.observability import (
    ArizePhoenixObservabilityConfig,
    AxiomObservabilityConfig,
    CustomObservabilityConfig,
    LangsmithObservabilityConfig,
    LogfireObservabilityConfig,
    ObservabilityConfig,
)


@pytest.fixture
def clean_env():
    """Clean OTEL environment variables before and after tests."""
    env_vars = [
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_HEADERS",
        "OTEL_EXPORTER_OTLP_PROTOCOL",
        "OTEL_RESOURCE_ATTRIBUTES",
    ]

    original_values = {}  # Store original values
    for var in env_vars:
        original_values[var] = os.environ.get(var)
        if var in os.environ:
            del os.environ[var]

    yield

    for var, value in original_values.items():  # Restore original values
        if value is not None:
            os.environ[var] = value
        elif var in os.environ:
            del os.environ[var]


@patch("logfire.configure")
def test_registry_configure_logfire(mock_configure, clean_env):
    """Logfire gets its token and region, and no second exporter."""
    registry = ObservabilityRegistry()
    provider = LogfireObservabilityConfig(
        token=SecretStr("test_token"),
        region="eu",
        service_name="test-service",
        environment="test",
    )
    config = ObservabilityConfig(enabled=True, provider=provider)
    registry.configure_observability(config)
    assert "OTEL_EXPORTER_OTLP_ENDPOINT" not in os.environ
    assert "service.name=test-service" in os.environ["OTEL_RESOURCE_ATTRIBUTES"]
    assert "deployment.environment.name=test" in os.environ["OTEL_RESOURCE_ATTRIBUTES"]
    mock_configure.assert_called_once()
    kwargs = mock_configure.call_args.kwargs
    assert (kwargs["send_to_logfire"], kwargs["token"]) == (True, "test_token")
    assert kwargs["advanced"].base_url == "https://logfire-eu.pydantic.dev"


@patch("logfire.configure")
def test_the_region_of_a_logfire_token_counts_if_none_is_set(mock_configure, clean_env):
    provider = LogfireObservabilityConfig(token=SecretStr("pylf_v1_eu_x"))
    ObservabilityRegistry().configure_observability(ObservabilityConfig(provider=provider))
    assert mock_configure.call_args.kwargs["advanced"].base_url is None


@pytest.mark.parametrize(
    ("provider", "url", "headers", "attributes"),
    [
        (
            LangsmithObservabilityConfig(api_key=SecretStr("k"), project_name="a, 50%"),
            "https://api.smith.langchain.com/otel/v1/traces",
            {"x-api-key": "k", "langsmith-project": "a, 50%"},
            {},
        ),
        (
            ArizePhoenixObservabilityConfig(
                api_key=SecretStr("k"), space_key="space", model_id="proj", service_name="s"
            ),
            "https://otlp.arize.com/v1/traces",
            {"authorization": "k", "arize-space-id": "space"},
            {"service.name": "s", "openinference.project.name": "proj"},
        ),
        (
            AxiomObservabilityConfig(api_token=SecretStr("k"), dataset="traces"),
            "https://us-east-1.aws.edge.axiom.co/v1/traces",
            {"authorization": "Bearer k", "x-axiom-dataset": "traces"},
            {},
        ),
        (
            AxiomObservabilityConfig(dataset="traces", region="eu"),
            "https://eu-central-1.aws.edge.axiom.co/v1/traces",
            {"x-axiom-dataset": "traces"},
            {},
        ),
        (
            CustomObservabilityConfig(endpoint="http://localhost:4318"),
            "http://localhost:4318/v1/traces",
            {},
            {},
        ),
    ],
)
@patch("logfire.configure")
def test_traces_go_to_the_documented_address(
    mock_configure, clean_env, provider, url, headers, attributes
):
    """The exporter, which reads the environment, appends the path of the signal."""
    ObservabilityRegistry().configure_observability(ObservabilityConfig(provider=provider))
    sent: list[requests.PreparedRequest] = []

    class _Session(requests.Session):
        def send(self, request, **kwargs):
            sent.append(request)
            response = requests.Response()
            response.status_code = 200
            return response

    OTLPSpanExporter(session=_Session()).export([])
    [request] = sent
    assert request.url == url
    assert request.headers.items() >= headers.items()
    assert OTELResourceDetector().detect().attributes.items() >= attributes.items()


@patch("logfire.configure")
def test_registry_configure_langsmith(mock_configure, clean_env):
    """Test registry configuration with Langsmith backend."""
    registry = ObservabilityRegistry()
    provider = LangsmithObservabilityConfig(
        api_key=SecretStr("ls_key"),
        project_name="test-project",
        service_name="my-service",
    )
    config = ObservabilityConfig(enabled=True, provider=provider)
    registry.configure_observability(config)
    # Check environment variables
    assert os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] == "https://api.smith.langchain.com/otel"
    assert "x-api-key=ls_key" in os.environ["OTEL_EXPORTER_OTLP_HEADERS"]
    # Check that Logfire was configured to NOT send to logfire
    mock_configure.assert_called_once()


@patch("logfire.configure")
def test_registry_configure_custom(mock_configure, clean_env):
    """Test registry configuration with custom backend."""
    registry = ObservabilityRegistry()
    endpoint = "https://my-otel-collector.com:4318"
    provider = CustomObservabilityConfig(
        endpoint=endpoint,
        headers={"X-API-Key": "custom_key"},
        service_name="custom-service",
        environment="prod",
    )
    config = ObservabilityConfig(enabled=True, provider=provider)
    registry.configure_observability(config)
    # Check environment variables
    assert os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] == endpoint
    assert "X-API-Key=custom_key" in os.environ["OTEL_EXPORTER_OTLP_HEADERS"]
    mock_configure.assert_called_once()


@patch("logfire.configure")
def test_registry_disabled(mock_configure, clean_env):
    """Test that disabled observability doesn't configure anything."""
    registry = ObservabilityRegistry()
    config = ObservabilityConfig(enabled=False)
    registry.configure_observability(config)
    mock_configure.assert_not_called()
    assert "OTEL_EXPORTER_OTLP_ENDPOINT" not in os.environ


@patch("logfire.configure")
def test_registry_no_provider(mock_configure, clean_env):
    """Test that no provider doesn't configure anything."""
    registry = ObservabilityRegistry()

    config = ObservabilityConfig(enabled=True, provider=None)
    registry.configure_observability(config)

    mock_configure.assert_not_called()


@patch("logfire.configure")
def test_registry_double_configuration(mock_configure, clean_env):
    """Test that registry prevents double configuration."""
    registry = ObservabilityRegistry()
    provider = LogfireObservabilityConfig(token=SecretStr("test"))
    config = ObservabilityConfig(enabled=True, provider=provider)
    registry.configure_observability(config)  # Configure twice
    registry.configure_observability(config)
    assert mock_configure.call_count == 1  # Should only be called once


if __name__ == "__main__":
    pytest.main([__file__, "-vv"])
