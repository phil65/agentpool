"""Tests for skills functionality."""

from pathlib import Path
import tempfile
from textwrap import dedent
from typing import TYPE_CHECKING

import pytest
from upathtools import UPath

from agentpool.skills.registry import SkillsRegistry
from agentpool.skills.skill import Skill, parse_frontmatter


if TYPE_CHECKING:
    from collections.abc import Generator


@pytest.fixture
def temp_skills_dir() -> Generator[Path]:
    """Create a temporary directory with test skills."""
    with tempfile.TemporaryDirectory() as temp_dir:
        skills_dir = Path(temp_dir) / "test_skills"
        skills_dir.mkdir()

        # Create a test skill
        test_skill_dir = skills_dir / "test_skill"
        test_skill_dir.mkdir()

        skill_content = dedent("""
        ---
        name: test_skill
        description: A test skill for unit testing
        ---

        # Test Skill Instructions

        This is a test skill that demonstrates the skills system.

        ## Usage

        Use this skill when testing the skills functionality.
        """).strip()

        (test_skill_dir / "SKILL.md").write_text(skill_content)

        yield skills_dir


@pytest.fixture
def isolated_registry(temp_skills_dir):
    """Create a registry that only searches the test directory."""
    # Override the DEFAULT_SKILL_PATHS to prevent discovery of global skills
    original_paths = SkillsRegistry.DEFAULT_SKILL_PATHS
    SkillsRegistry.DEFAULT_SKILL_PATHS = []
    try:
        registry = SkillsRegistry(skills_dirs=[temp_skills_dir])
        yield registry
    finally:
        SkillsRegistry.DEFAULT_SKILL_PATHS = original_paths


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("---\nname: s\ndescription: D\nallowed-tools: Read Grep\n---\nbody", ("D", "Read Grep")),
        (
            "---\nname: s\ndescription: D\nallowed-tools:\n  - Read\n  - Bash(git *)\n---\nbody",
            ("D", "Read Bash(git *)"),
        ),
        ("---\ndescription: D\n---\nbody", ("D", None)),
        ("\ufeff---\r\nname: s\r\ndescription: D\r\n---\r\nbody", ("D", None)),
        (
            "---\nname: s\ndescription: Cuts A --- and never B\nallowed-tools: Read\n--- \nbody",
            ("Cuts A --- and never B", "Read"),
        ),
    ],
)
async def test_frontmatter_claude_code_accepts(
    tmp_path: Path, content: str, expected: tuple[str, str | None]
) -> None:
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "SKILL.md").write_bytes(content.encode())
    registry = SkillsRegistry(skills_dirs=[])
    await registry.register_skills_from_path(tmp_path)
    for skill in (registry["s"], Skill.from_skill_dir(UPath(tmp_path / "s"))):
        assert (skill.description, skill.allowed_tools) == expected
        assert await skill.load_instructions() == "body"


@pytest.mark.parametrize("content", ["name: s", "---\nname: s\n", "---\nname: s ---\n"])
def test_frontmatter_that_is_not_closed(content: str) -> None:
    with pytest.raises(ValueError, match=r"SKILL\.md"):
        parse_frontmatter(content)
