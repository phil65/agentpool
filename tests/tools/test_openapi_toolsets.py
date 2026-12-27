import re
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import anyenv
from openapi_spec_validator import validate
import pytest

from agentpool_toolsets.openapi import OpenAPITools


if TYPE_CHECKING:
    from jsonschema_path.typing import Schema

    from agentpool.tools.base import Tool


BASE_URL = "https://api.example.com"
PETSTORE_SPEC: Schema = {
    "openapi": "3.0.0",
    "info": {"title": "Pet Store API", "version": "1.0.0"},
    "paths": {
        "/pet/{petId}": {
            "get": {
                "operationId": "get_pet",
                "summary": "Get pet by ID",
                "description": "Get pet by ID",
                "parameters": [
                    {
                        "name": "petId",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "integer"},
                        "description": "ID of pet to find",
                    }
                ],
                "responses": {
                    "200": {
                        "description": "Pet found",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["id", "name"],
                                    "properties": {
                                        "id": {"type": "integer"},
                                        "name": {"type": "string"},
                                    },
                                }
                            }
                        },
                    }
                },
            }
        }
    },
    "servers": [{"url": BASE_URL, "description": "Pet store API server"}],
}


# Create mock httpx2 response
class MockResponse:
    """Mock httpx2 response."""

    def __init__(self):
        self.status_code = 200
        self._text = anyenv.dump_json(PETSTORE_SPEC)

    @property
    def text(self):
        return self._text

    def raise_for_status(self):
        pass


@pytest.fixture
def mock_openapi_spec(tmp_path):
    """Set up OpenAPI spec mocking and local file."""
    validate(PETSTORE_SPEC)
    local_spec = tmp_path / "openapi.json"  # Create local spec file
    local_spec.write_text(anyenv.dump_json(PETSTORE_SPEC))
    url = f"{BASE_URL}/openapi.json"
    return {"local_path": str(local_spec), "remote_url": url}


async def test_openapi_toolset_local(mock_openapi_spec):
    """Test OpenAPI toolset with local file."""
    local_path = mock_openapi_spec["local_path"]
    toolset = OpenAPITools(spec=local_path, base_url=BASE_URL)
    spec = await toolset._load_spec()  # Load and validate spec
    validate(spec)  # type: ignore[arg-type]
    tools = await toolset.get_tools()
    assert len(tools) == 1, f"Expected 1 tool, got {len(tools)}: {tools}"


async def test_openapi_tool_schema_describes_the_parameters(tmp_path):
    """The model gets the names, types and required parameters of an operation."""
    spec = {
        "openapi": "3.0.0",
        "info": {"title": "t", "version": "1"},
        "paths": {
            "/a": {
                "post": {
                    "operationId": "search",
                    "parameters": [
                        {
                            "name": "q",
                            "in": "query",
                            "required": True,
                            "schema": {"type": "string"},
                            "description": "Search text",
                        },
                        {"name": "X-Since", "in": "header", "schema": {"type": "string"}},
                    ],
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["tree"],
                                    "properties": {
                                        "tree": {
                                            "type": "array",
                                            "items": {"$ref": "#/components/schemas/Missing"},
                                        }
                                    },
                                }
                            }
                        }
                    },
                    "responses": {},
                }
            }
        },
    }
    path = tmp_path / "openapi.json"
    path.write_text(anyenv.dump_json(spec))

    (tool,) = await OpenAPITools(spec=str(path), base_url=BASE_URL).get_tools()

    assert tool.schema["function"]["parameters"] == {
        "type": "object",
        "properties": {
            "q": {"type": "string", "description": "Search text"},
            "X-Since": {"type": "string"},
            "tree": {"type": "array", "items": {}},
        },
        "required": ["q", "tree"],
    }


async def _tools_of(tmp_path, paths) -> dict[str, Tool]:
    """The tools for the given `paths` of a spec, by the operation each one calls."""
    spec = {"openapi": "3.0.0", "info": {"title": "t", "version": "1"}, "paths": paths}
    path = tmp_path / "openapi.json"
    path.write_text(anyenv.dump_json(spec))
    tools = await OpenAPITools(spec=str(path), base_url=BASE_URL).get_tools()
    return {tool.meta["operation"]: tool for tool in tools}


async def test_openapi_tool_names_are_allowed_by_model_apis(tmp_path):
    """Other characters than letters, digits, `_` and `-` are replaced, long names shortened."""
    long_id = "list_" + "very_" * 20 + "long"
    tools = await _tools_of(
        tmp_path,
        {
            "/issues": {"get": {"operationId": "issues/list", "responses": {}}},
            "/tasks/{taskId}": {"get": {"responses": {}}},
            "/long": {"get": {"operationId": long_id, "responses": {}}},
            "/longer": {"get": {"operationId": f"{long_id}er", "responses": {}}},
            "/pets": {"get": {"operationId": "find-Pets_2", "responses": {}}},
        },
    )

    assert tools["issues/list"].name == "issues_list"
    assert tools["get_tasks_{taskId}"].name == "get_tasks__taskId_"
    assert tools["find-Pets_2"].name == "find-Pets_2"
    assert tools[long_id].name.startswith("list_very_")
    names = [tool.name for tool in tools.values()]
    assert len(set(names)) == len(tools) == 5
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name) for name in names)
    assert [tool.schema["function"]["name"] for tool in tools.values()] == names


@pytest.mark.parametrize("order", [1, -1])
async def test_openapi_operations_do_not_share_a_tool_name(tmp_path, order):
    """An operation keeps an id that is allowed, and each name stays the same in any order."""
    paths = {
        "/a": {"get": {"operationId": "issues/list", "responses": {}}},
        "/b": {"get": {"operationId": "issues.list", "responses": {}}},
        "/c": {"get": {"operationId": "issues_list", "responses": {}}},
    }
    tools = await _tools_of(tmp_path, dict(list(paths.items())[::order]))

    assert {op: tool.name for op, tool in tools.items()} == {
        "issues/list": "issues_list_0b699fb9",
        "issues.list": "issues_list_8f0f83b0",
        "issues_list": "issues_list",
    }


async def test_openapi_toolset_remote(mock_openapi_spec, caplog, monkeypatch):
    """Test OpenAPI toolset with remote spec."""
    caplog.set_level("DEBUG")
    url = mock_openapi_spec["remote_url"]
    mock_response = MockResponse()

    # Mock sync httpx2.get (used by schemez load_openapi_spec)
    mock_sync_get = MagicMock(return_value=mock_response)
    monkeypatch.setattr("httpx2.get", mock_sync_get)

    # Mock async client for runtime requests
    mock_client = MagicMock()
    mock_async_get = AsyncMock(return_value=mock_response)
    mock_client.get = mock_async_get

    def mock_client_factory(*args, **kwargs):
        return mock_client

    monkeypatch.setattr("httpx2.AsyncClient", mock_client_factory)
    toolset = OpenAPITools(spec=url, base_url=BASE_URL)
    spec = await toolset._load_spec()
    validate(spec)  # type: ignore[arg-type]
    mock_sync_get.assert_called_once()  # Verify sync get was called for spec loading
    tools = await toolset.get_tools()
    assert len(tools) == 1, f"Expected 1 tool, got {len(tools)}: {tools}"


if __name__ == "__main__":
    pytest.main([__file__, "-vv"])
