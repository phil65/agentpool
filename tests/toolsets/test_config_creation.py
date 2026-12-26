"""Listing a JSON schema with the config creation toolset."""

import json
from typing import TYPE_CHECKING, Any

import pytest
from upathtools.filesystems.file_filesystems import JsonSchemaFileSystem

from agentpool_toolsets.config_creation import ConfigCreationTools


if TYPE_CHECKING:
    from pathlib import Path


SCHEMA = {
    "type": "object",
    "properties": {"agents": {"type": "object", "properties": {"name": {"type": "string"}}}},
    "required": ["agents"],
    "$defs": {"Node": {"type": "object", "properties": {"$defs": {"type": "integer"}}}},
}


@pytest.fixture(params=["bare names", "whole paths"])
def tools(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The toolset, with both ways upathtools versions name the entries of a listing."""
    file = tmp_path / "schema.json"
    file.write_text(json.dumps(SCHEMA))
    original = JsonSchemaFileSystem._ls

    async def ls(self: JsonSchemaFileSystem, path: str, **kwargs: Any):
        parent = path.strip("/")
        items = [dict(item) for item in await original(self, path, **kwargs)]
        for item in items:
            name = str(item["name"]).rsplit("/", 1)[-1]
            whole = parent and request.param == "whole paths"
            item["name"] = f"{parent}/{name}" if whole else name
        return items

    monkeypatch.setattr(JsonSchemaFileSystem, "_ls", ls)
    return ConfigCreationTools(schema_path=file)


@pytest.mark.parametrize("path", ["/$defs", "$defs/", "/$defs/Node/properties", "/properties"])
async def test_list_schema_shows_names_below_the_path(tools: ConfigCreationTools, path: str):
    listing = await tools.list_schema(path)
    names = [line.split()[1] for line in listing.splitlines()[2:]]
    expected = {"$defs": "Node", "properties": "agents"}.get(path.strip("/"), "$defs")
    assert names == [expected]


async def test_list_schema_describes_the_entries(tools: ConfigCreationTools):
    assert "agents [object] (required)" in await tools.list_schema("/properties")
    assert "📄 $defs [integer]" in await tools.list_schema("/$defs/Node/properties")
    root = await tools.list_schema()
    assert "📁 $defs" in root
    assert "📁 properties" in root
