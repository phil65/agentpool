"""Untrusted YAML (front matter, model-written configs) must not construct Python objects."""

import pytest

from agentpool.models.file_parsing import extract_frontmatter
from agentpool.skills.skill import parse_frontmatter
from agentpool_sync.parsers.markdown_parser import MarkdownSyncParser


# `os.getpid` would run (and return an int) with the unsafe loader.
PAYLOAD = "---\nname: x\ndescription: !!python/object/apply:os.getpid []\n---\nbody\n"


def test_skill_frontmatter_rejects_python_tags():
    with pytest.raises(ValueError, match="Invalid YAML"):
        parse_frontmatter(PAYLOAD)


def test_agent_file_frontmatter_rejects_python_tags():
    with pytest.raises(ValueError, match="Invalid YAML"):
        extract_frontmatter(PAYLOAD, "agent.md")


def test_sync_parser_ignores_python_tags():
    payload = "---\nsync: !!python/object/apply:os.getpid []\n---\nbody\n"
    assert MarkdownSyncParser().parse(payload) is None


def test_plain_frontmatter_still_parses():
    metadata, body = parse_frontmatter("---\nname: x\ndate: 2026-01-01\n---\nbody\n")
    assert metadata["name"] == "x"
    assert body.strip() == "body"


async def test_config_creation_rejects_python_tags(tmp_path):
    from agentpool_toolsets.config_creation import ConfigCreationTools

    schema = tmp_path / "schema.json"
    schema.write_text('{"type": "object"}')
    tools = ConfigCreationTools(schema_path=schema)
    result = await tools.create_config("a: !!python/object/apply:os.getpid []\n")
    assert result.startswith("Failed to parse YAML")
    assert "valid" in await tools.create_config("a: 1\n")
