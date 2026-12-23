"""Tests for generated Open Responses API Pydantic models."""

from datetime import date
import json
from pathlib import Path
import re

from pydantic import TypeAdapter, ValidationError
import pytest

from agentpool_server.openai_api_server.open_responses import OPEN_RESPONSES_SPEC, models


SPEC = Path(__file__).parents[2] / "schema" / "open-responses" / "openapi.json"
MODELS_FILE = Path(models.__file__)


def test_pinned_version_matches_spec_and_is_date() -> None:
    spec = json.loads(SPEC.read_text())
    assert OPEN_RESPONSES_SPEC == "2026-04-24"
    assert spec["info"]["version"] == OPEN_RESPONSES_SPEC
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", OPEN_RESPONSES_SPEC)
    parsed = date.fromisoformat(OPEN_RESPONSES_SPEC)
    assert parsed.isoformat() == OPEN_RESPONSES_SPEC


def test_no_numbered_generated_classes() -> None:
    source = MODELS_FILE.read_text()
    numbered = re.findall(r"^class ([A-Za-z]+[0-9]+)\(", source, re.MULTILINE)
    assert numbered == []


def test_response_resource_round_trip() -> None:
    payload = {
        "id": "resp_67ccd3a9da748190baa7f1570fe91ac604becb25c45c1d41",
        "object": "response",
        "created_at": 1741476777,
        "completed_at": 1741476778,
        "status": "completed",
        "model": "gpt-4o-2024-08-06",
        "output": [
            {
                "type": "message",
                "id": "msg_67ccd3acc8d48190a77525dc6de64b4104becb25c45c1d41",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Hello from Open Responses!",
                        "annotations": [],
                    }
                ],
            }
        ],
        "parallel_tool_calls": True,
        "reasoning": {"effort": None, "summary": None},
        "incomplete_details": None,
        "previous_response_id": None,
        "instructions": None,
        "error": None,
        "max_output_tokens": None,
        "max_tool_calls": None,
        "safety_identifier": None,
        "prompt_cache_key": None,
        "store": True,
        "background": False,
        "temperature": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "truncation": "disabled",
        "usage": {
            "input_tokens": 328,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 52,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 380,
        },
        "metadata": {},
        "service_tier": "default",
        "top_logprobs": 0,
    }
    response = models.ResponseResource.model_validate(payload)
    assert len(response.output) == 1
    (message,) = response.output
    assert isinstance(message, models.Message)
    (part,) = message.content
    assert isinstance(part, models.OutputTextContent)
    assert part.text == "Hello from Open Responses!"

    dumped = response.model_dump(mode="json", exclude_unset=True)
    assert dumped == payload
    assert models.ResponseResource.model_validate(dumped) == response


def test_item_union_validates_function_call_and_reasoning() -> None:
    adapter: TypeAdapter[models.ItemField] = TypeAdapter(models.ItemField)

    call = adapter.validate_python({
        "type": "function_call",
        "id": "fc_123",
        "call_id": "call_abc",
        "name": "get_weather",
        "arguments": '{"city": "Berlin"}',
        "status": "completed",
    })
    assert isinstance(call, models.FunctionCall)
    assert call.name == "get_weather"

    reasoning = adapter.validate_python({
        "type": "reasoning",
        "id": "rs_456",
        "summary": [{"type": "summary_text", "text": "Thought about weather."}],
    })
    assert isinstance(reasoning, models.ReasoningBody)
    (summary_part,) = reasoning.summary
    assert isinstance(summary_part, models.SummaryTextContent)
    assert summary_part.text == "Thought about weather."


def test_create_response_body_minimal_request() -> None:
    body = models.CreateResponseBody.model_validate({"model": "x", "input": "hi"})
    assert body.model == "x"
    assert body.input == "hi"


def test_unknown_item_type_is_rejected() -> None:
    adapter: TypeAdapter[models.ItemField] = TypeAdapter(models.ItemField)
    with pytest.raises(ValidationError, match="union_tag_invalid"):
        adapter.validate_python({"type": "unknown_item_kind", "id": "item_1"})
