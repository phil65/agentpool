"""Parsing logic for file-based agent definitions.

Supports loading agents from markdown files with YAML frontmatter in various formats:
- Claude Code: https://code.claude.com/docs/en/sub-agents.md
- OpenCode: https://github.com/sst/opencode
- AgentPool (native): Full NativeAgentConfig fields in frontmatter
"""

from importlib.util import find_spec
import re
from typing import TYPE_CHECKING, Any, Literal, assert_never

from upathtools import to_upath

from agentpool.log import get_logger


if TYPE_CHECKING:
    from pydantic import BaseModel

    from agentpool.models.agents import NativeAgentConfig
    from agentpool.models.file_agents import FileAgentConfig


logger = get_logger(__name__)
AgentFileFormat = Literal["claude", "opencode", "native"]

# Claude Code model alias mapping
CLAUDE_MODEL_ALIASES: dict[str, str] = {
    "sonnet": "anthropic:claude-sonnet-4-20250514",
    "opus": "anthropic:claude-opus-4-20250514",
    "haiku": "anthropic:claude-haiku-3-5-20241022",
}

# Claude Code permissionMode to ToolConfirmationMode mapping
PERMISSION_MODE_MAP: dict[str, Literal["always", "never", "per_tool"]] = {
    "default": "per_tool",
    "acceptEdits": "never",
    "bypassPermissions": "never",
    # 'plan' and 'ignore' don't map well, default to per_tool
}

# Fields the Claude Code and OpenCode parsers map themselves or have no use for
_CLAUDE_FIELDS = {"name", "description", "model", "permissionMode", "skills", "color"}
_OPENCODE_FIELDS = {
    "name",
    "description",
    "model",
    "mode",
    "temperature",
    "maxSteps",
    "disable",
    "permission",
    "color",
}


def extract_frontmatter(content: str, file_path: str) -> tuple[dict[str, Any], str]:
    """Extract YAML frontmatter and body from markdown content.

    Args:
        content: Full markdown file content
        file_path: Path for error messages

    Returns:
        Tuple of (metadata dict, system prompt body)

    Raises:
        ValueError: If frontmatter is missing or invalid
    """
    import yamling

    frontmatter_match = re.match(r"^---\s*\n(.*?)\n---\s*\n?", content, re.DOTALL)
    if not frontmatter_match:
        raise ValueError(f"No YAML frontmatter found in {file_path}")

    try:
        metadata = yamling.load_yaml(frontmatter_match.group(1), mode="safe")
    except yamling.YAMLError as e:
        raise ValueError(f"Invalid YAML frontmatter in {file_path}: {e}") from e

    if not isinstance(metadata, dict):
        raise ValueError(f"YAML frontmatter must be a dictionary in {file_path}")  # noqa: TRY004

    system_prompt = content[frontmatter_match.end() :].strip()
    return metadata, system_prompt


def _is_environment(value: Any) -> bool:
    """Whether ``environment`` is where tools run, not the name or variables of a deployment."""
    match value:
        case str():  # A directory for AgentPool
            return bool(re.match(r"(~|\.{0,2}|[A-Za-z]:)[/\\]|[~.]$", value))
        case {"type": str()}:  # Also an unknown type: its tools must not run locally instead
            return True
        case _:
            return False


def _known_capabilities(metadata: dict[str, Any]) -> list[Any]:
    """The ``capabilities`` that are pydantic-ai's, not the agent's skills in words."""
    from agentpool_config.pydantic_ai_capabilities import CapabilityRegistry

    entries = metadata.get("capabilities")
    if not isinstance(entries, list):
        return []
    custom_types = metadata.get("capability_types")
    known = CapabilityRegistry(custom_types if isinstance(custom_types, dict) else None)
    return [
        entry
        for entry in entries
        if (next(iter(entry), None) if isinstance(entry, dict) else entry) in known
    ]


def _has_field(value: Any, *models: type[BaseModel]) -> bool:
    """Whether ``value`` is a mapping with a field of one of the models (or empty)."""
    return isinstance(value, dict) and (
        not value or any(not model.model_fields.keys().isdisjoint(value) for model in models)
    )


def _is_tool_list(value: Any) -> bool:
    """Whether ``tools`` are AgentPool's, not other tools' names.

    Names can look like import paths (``microsoft.docs.mcp``): then there is no such module.
    """
    if not isinstance(value, list) or not value:
        return False
    return any(isinstance(tool, dict) for tool in value) or all(
        isinstance(tool, str)
        and re.fullmatch(r"\w+([.:]\w+)+", tool)
        and find_spec(re.split("[.:]", tool)[0])
        for tool in value
    )


def _looks_like_config(tools: Any) -> bool:
    """Whether ``tools`` that aren't AgentPool's may be meant to be: a tool or import path."""
    entries = tools if isinstance(tools, list) else [tools]
    return any(
        isinstance(entry.get("type"), str)
        if isinstance(entry, dict)
        else isinstance(entry, str) and re.fullmatch(r"\w+([.:]\w+)+", entry)
        for entry in entries
    )


def _is_native(field: str, value: Any, metadata: dict[str, Any]) -> bool:
    """Whether a field has AgentPool's meaning.

    Agent files of other tools use some of the names for something else (Claude Code,
    claude-flow, OpenCode, Copilot, Gemini CLI, ...). These must not stop the pool. A field
    that is AgentPool's is kept as it is, so that a mistake in it is an error: an agent
    must not lose its tools or its checks silently.
    """
    from agentpool.models.agents import NativeAgentConfig
    from agentpool_config.hooks import HooksConfig
    from agentpool_config.knowledge import Knowledge
    from agentpool_config.session import MemoryConfig, SessionQuery

    match field:
        case "tools":
            native = _is_tool_list(value)
        case "hooks":  # Claude Code: {PreToolUse: ...}, claude-flow: {pre: script}
            native = _has_field(value, HooksConfig)
        case "capabilities":
            native = bool(_known_capabilities(metadata))
        case "environment":
            native = _is_environment(value)
        case "triggers" | "connections":  # claude-flow: {keywords: [...], ...}
            native = isinstance(value, list) and any(
                isinstance(entry, dict) and "type" in entry for entry in value
            )
        case "mcp_servers" | "workers":  # Gemini CLI, Codex: {name: server}
            native = isinstance(value, list)
        case "knowledge":
            native = _has_field(value, Knowledge)
        case "session":
            native = isinstance(value, str) or _has_field(value, SessionQuery, MemoryConfig)
        case "type":
            native = value == "native"
        case "toolsets":  # Former name of `tools`: refused rather than lost
            native = True
        case _:
            native = field in NativeAgentConfig.model_fields
    return native


def detect_format(metadata: dict[str, Any]) -> AgentFileFormat:
    """Detect the file format based on frontmatter content.

    Args:
        metadata: Parsed YAML frontmatter

    Returns:
        Detected format: "claude", "opencode", or "agentpool"
    """
    # OpenCode indicators
    is_opencode = (
        any(key in metadata for key in ["mode", "temperature", "maxSteps", "disable"])
        or ("tools" in metadata and isinstance(metadata["tools"], dict))
        or ("permission" in metadata and isinstance(metadata["permission"], dict))
    )
    if is_opencode:
        return "opencode"

    # Native format indicators (agentpool specific fields)
    native_fields = {"toolsets", "session", "knowledge", "workers", "triggers"}
    present = native_fields & metadata.keys()
    # `workers:` without a value is a native field, too
    if any(metadata[f] is None or _is_native(f, metadata[f], metadata) for f in present):
        return "native"

    # Default to Claude Code format
    return "claude"


def _native_fields(
    metadata: dict[str, Any],
    system_prompt: str,
    file_path: str,
    *,
    handled: set[str],
) -> dict[str, Any]:
    """Get the AgentPool fields a Claude Code or OpenCode file has in addition to its own.

    What has another meaning there (see :func:`_is_native`) or is unknown is reported.

    Args:
        metadata: Parsed YAML frontmatter
        system_prompt: Markdown body content, wins over a ``system_prompt`` field
        file_path: Path for logging
        handled: The fields of the file's own format that need no warning

    Returns:
        Dict of NativeAgentConfig kwargs
    """
    kwargs: dict[str, Any] = {}
    ignored: list[str] = []
    for field, value in metadata.items():
        if field in handled or value is None:
            continue
        if field == "system_prompt" and system_prompt:
            ignored.append(field)
        elif field == "capabilities" and (known := _known_capabilities(metadata)):
            kwargs[field] = known
            ignored.extend(f"{field}: {entry}" for entry in value if entry not in known)
        elif _is_native(field, value, metadata):
            kwargs[field] = value
        elif field == "tools" and _looks_like_config(value):  # A missing module, say
            logger.warning("Ignoring tools", tools=value, file_path=file_path)
        elif field == "tools":
            logger.debug("Tool names are not supported", tools=value, file_path=file_path)
        else:
            ignored.append(field)
    if ignored:
        logger.warning("Ignoring unsupported fields", fields=ignored, file_path=file_path)
    return kwargs


def _model(metadata: dict[str, Any], file_path: str) -> Any | None:
    """The model a Claude Code or OpenCode file names (None: it inherits one)."""
    match metadata.get("model"):
        case None | "" | "inherit":
            return None
        case str(name):
            return CLAUDE_MODEL_ALIASES.get(name, name)
        case list() as names:  # Copilot's, the first one available
            logger.warning("Ignoring a list of models", models=names, file_path=file_path)
            return None
        case config:
            return config


def parse_claude_format(
    metadata: dict[str, Any],
    system_prompt: str,
    file_path: str,
    *,
    skills_registry: Any | None = None,
) -> dict[str, Any]:
    """Parse Claude Code format frontmatter.

    Args:
        metadata: Parsed YAML frontmatter
        system_prompt: Markdown body content
        file_path: Path for logging
        skills_registry: Optional skills registry for loading skills

    Returns:
        Dict of NativeAgentConfig kwargs
    """
    config_kwargs: dict[str, Any] = {}

    # Description
    if description := metadata.get("description"):
        config_kwargs["description"] = description

    # Model handling
    if model := _model(metadata, file_path):
        config_kwargs["model"] = model

    # Permission mode mapping
    if permission_mode := metadata.get("permissionMode"):
        if mapped := PERMISSION_MODE_MAP.get(permission_mode):
            config_kwargs["requires_tool_confirmation"] = mapped
        else:
            logger.warning(
                "Unknown permissionMode, using default",
                permission_mode=permission_mode,
                file_path=file_path,
            )

    # Skills handling
    if (skills_str := metadata.get("skills")) and skills_registry is not None:
        skill_names = [s.strip() for s in skills_str.split(",")]
        for skill_name in skill_names:
            if skill_name not in skills_registry:
                logger.warning(
                    "Skill not found in registry, ignoring",
                    skill_name=skill_name,
                    file_path=file_path,
                )

    # System prompt from markdown body
    if system_prompt:
        config_kwargs["system_prompt"] = system_prompt

    # Pass through agentpool specific fields
    config_kwargs.update(_native_fields(metadata, system_prompt, file_path, handled=_CLAUDE_FIELDS))
    return config_kwargs


# OpenCode permission keys -> regex of the AgentPool tool names they cover
OPENCODE_PERMISSION_TOOLS: dict[str, str] = {
    "edit": (
        "^(write|edit|agentic_edit|edit_batch|multi_edit|regex_replace_lines"
        "|apply_patch|patch|delete_path)$"
    ),
    "bash": "^(bash|sandbox_bash|execute_command|execute_code)$",
    "webfetch": "^(webfetch|web_fetch|fetch|download_file)$",
}


def _opencode_permission_hooks(permission: Any, file_path: str) -> list[dict[str, Any]]:
    """Map an OpenCode ``permission`` block onto pre_tool_use hook configs.

    ``deny`` blocks the covered tools, ``ask`` asks the user before every call
    (whatever the agent's confirmation mode), ``allow`` keeps the default. Command
    patterns (``bash: {"git diff": allow, "*": ask}``) are not supported: the
    strictest of their decisions applies to the whole tool (fail closed).
    """
    if not isinstance(permission, dict):
        logger.warning(
            "Unsupported OpenCode permission", permission=permission, file_path=file_path
        )
        return []
    strictness = {"allow": 0, "ask": 1, "deny": 2}
    hooks: list[dict[str, Any]] = []
    for key, value in permission.items():
        matcher = OPENCODE_PERMISSION_TOOLS.get(key)
        decisions = list(value.values()) if isinstance(value, dict) else [value]
        if matcher is None or not decisions or any(d not in strictness for d in decisions):
            logger.warning(
                "Unsupported OpenCode permission rule", key=key, value=value, file_path=file_path
            )
            continue
        decision = max(decisions, key=strictness.__getitem__)
        if isinstance(value, dict) and len(value) > 1:
            logger.warning(
                "OpenCode permission patterns not supported, applying the strictest rule",
                key=key,
                decision=decision,
                file_path=file_path,
            )
        if decision == "allow":
            continue
        hooks.append({
            "type": "callable",
            "import_path": "agentpool.hooks.permission.fixed_decision",
            "matcher": matcher,
            "arguments": {"decision": decision, "reason": f"OpenCode permission {key}: {decision}"},
        })
    return hooks


def parse_opencode_format(
    metadata: dict[str, Any],
    system_prompt: str,
    file_path: str,
) -> dict[str, Any]:
    """Parse OpenCode format frontmatter.

    Args:
        metadata: Parsed YAML frontmatter
        system_prompt: Markdown body content
        file_path: Path for logging

    Returns:
        Dict of NativeAgentConfig kwargs
    """
    config_kwargs: dict[str, Any] = {}

    # Description
    if description := metadata.get("description"):
        config_kwargs["description"] = description

    # Model handling
    if model := _model(metadata, file_path):
        config_kwargs["model"] = model

    # Temperature (logged, not directly supported)
    if temperature := metadata.get("temperature"):
        logger.debug(
            "OpenCode temperature not directly supported",
            temperature=temperature,
            file_path=file_path,
        )

    # MaxSteps (logged, not directly supported)
    if max_steps := metadata.get("maxSteps"):
        logger.debug(
            "OpenCode maxSteps not directly supported", max_steps=max_steps, file_path=file_path
        )

    # Disable (logged, not directly supported)
    if disable := metadata.get("disable"):
        logger.debug(
            "OpenCode disable not directly supported", disable=disable, file_path=file_path
        )

    # Mode (informational only)
    if mode := metadata.get("mode"):
        logger.debug("OpenCode mode informational only", mode=mode, file_path=file_path)

    # Permission handling (granular per-tool): "deny" / "ask" become pre_tool_use hooks
    # for the matching tools, so a denied tool is blocked and an "ask" one always asks.
    permission = metadata.get("permission")
    if permission and (hooks := _opencode_permission_hooks(permission, file_path)):
        config_kwargs["hooks"] = {"pre_tool_use": hooks}

    # System prompt from markdown body
    if system_prompt:
        config_kwargs["system_prompt"] = system_prompt

    # Pass through agentpool specific fields; the permission hooks run before the file's own
    native = _native_fields(metadata, system_prompt, file_path, handled=_OPENCODE_FIELDS)
    if "hooks" in config_kwargs and "hooks" in native:
        own = native["hooks"]
        before = own.get("pre_tool_use") or []
        if isinstance(before, list):  # Else refused, like any other mistake
            before = [*config_kwargs["hooks"]["pre_tool_use"], *before]
        native["hooks"] = own | {"pre_tool_use": before}
    config_kwargs.update(native)
    return config_kwargs


def parse_native_format(metadata: dict[str, Any], system_prompt: str) -> dict[str, Any]:
    """Parse native format frontmatter.

    This format allows full NativeAgentConfig fields in the frontmatter,
    with the markdown body used as system prompt.

    Args:
        metadata: Parsed YAML frontmatter
        system_prompt: Markdown body content

    Returns:
        Dict of NativeAgentConfig kwargs
    """
    # Start with all metadata (it's already in NativeAgentConfig format)
    config_kwargs = dict(metadata)

    # Add system prompt from body if present and not already defined
    if system_prompt and "system_prompt" not in config_kwargs:
        config_kwargs["system_prompt"] = system_prompt

    return config_kwargs


def parse_agent_file(
    file_path: str,
    *,
    file_format: AgentFileFormat | Literal["auto"] = "auto",
    skills_registry: Any | None = None,
    default_model: str | None = None,
) -> NativeAgentConfig:
    """Parse agent markdown file to NativeAgentConfig.

    Supports Claude Code, OpenCode, and native formats with auto-detection.
    Also supports local and remote paths via UPath.

    Args:
        file_path: Path to .md file with YAML frontmatter (local or remote)
        file_format: File format to use ("auto" for detection, or explicit format)
        skills_registry: Optional skills registry for loading skills
        default_model: The model of a file that inherits its model or names none

    Returns:
        Parsed NativeAgentConfig

    Raises:
        ValueError: If file cannot be parsed, or names no model and there is no default
    """
    from agentpool.models.agents import NativeAgentConfig

    path = to_upath(file_path)
    content = path.read_text("utf-8")

    # Extract frontmatter and body
    metadata, system_prompt = extract_frontmatter(content, file_path)

    # Detect or use specified format
    detected_format = detect_format(metadata) if file_format == "auto" else file_format
    match detected_format:
        case "claude":
            config_kwargs = parse_claude_format(
                metadata, system_prompt, file_path, skills_registry=skills_registry
            )
        case "opencode":
            config_kwargs = parse_opencode_format(metadata, system_prompt, file_path)
        case "native":
            config_kwargs = parse_native_format(metadata, system_prompt)
        case _ as unreachable:
            assert_never(unreachable)

    if "model" not in config_kwargs:  # `model: inherit`, or none: the reference's
        if default_model is None:
            msg = (
                f"{file_path} inherits its model or names none: set `model` in its "
                "file_agents entry"
            )
            raise ValueError(msg)
        config_kwargs["model"] = default_model
    return NativeAgentConfig(**config_kwargs)


def parse_file_agent_reference(
    reference: str | FileAgentConfig,
    *,
    skills_registry: Any | None = None,
) -> NativeAgentConfig:
    """Parse a file agent reference (path string or config) to NativeAgentConfig.

    Args:
        reference: Either a path string (auto-detect format) or FileAgentConfig
            with explicit type discriminator
        skills_registry: Optional skills registry for loading skills

    Returns:
        Parsed NativeAgentConfig
    """
    if isinstance(reference, str):
        # Simple path string: auto-detect format
        return parse_agent_file(reference, skills_registry=skills_registry)

    # Explicit config: use type as format
    return parse_agent_file(
        reference.path,
        file_format=reference.type,
        skills_registry=skills_registry,
        default_model=reference.model,
    )
