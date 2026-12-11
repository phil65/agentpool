"""Front matter of skills, agent files and synced docs is untrusted: no Python tags."""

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
