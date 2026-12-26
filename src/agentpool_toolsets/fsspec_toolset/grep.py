"""Grep functionality for filesystem search operations."""

import asyncio
from fnmatch import fnmatch
import glob
from pathlib import Path
import posixpath
import re
import shlex
from typing import TYPE_CHECKING, Any, Literal

import anyenv

from agentpool.log import get_logger
from agentpool.utils.lines import file_lines
from agentpool.utils.listing_filter import filter_listing
from agentpool_toolsets.fsspec_toolset.helpers import DEFAULT_MAX_SIZE


if TYPE_CHECKING:
    from exxec.base import ExecutionEnvironment
    from fsspec.asyn import AsyncFileSystem


logger = get_logger(__name__)


GrepBackend = Literal["fsspec", "ripgrep", "grep"]


# Default patterns to exclude from grep searches
DEFAULT_EXCLUDE_PATTERNS = [
    ".venv/",
    "venv/",
    ".env/",
    "env/",
    "node_modules/",
    ".git/",
    "__pycache__/",
    ".pytest_cache/",
    ".mypy_cache/",
    ".tox/",
    ".nox/",
    ".coverage/",
    "htmlcov/",
    "dist/",
    "build/",
    ".idea/",
    ".vscode/",
    "*.egg-info",
    "*.pyc",
    "*.pyo",
    "*.pyd",
    ".DS_Store",
    "Thumbs.db",
]


async def detect_grep_backend(env: ExecutionEnvironment) -> GrepBackend:
    """Detect available grep backend in the execution environment.

    Args:
        env: ExecutionEnvironment to check for available tools

    Returns:
        Best available backend (ripgrep > GNU grep > Python)
    """
    from anyenv.os_commands import get_os_command_provider

    provider = get_os_command_provider(env.os_type)
    which_cmd = provider.get_command("which")

    # Try ripgrep first
    cmd = which_cmd.create_command("rg")
    result = await env.execute_command(cmd)
    if which_cmd.parse_command(result.stdout or "", result.exit_code or 0):
        return "ripgrep"

    # Try GNU grep
    cmd = which_cmd.create_command("grep")
    result = await env.execute_command(cmd)
    if which_cmd.parse_command(result.stdout or "", result.exit_code or 0):
        return "grep"

    return "fsspec"


# Directories of tools and dependencies: excluded wherever they are in a path
_TOOL_DIRS = frozenset({
    ".venv",
    "venv",
    ".env",
    "env",
    "node_modules",
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".tox",
    ".nox",
})
# Build output. Projects can lie in directories of these names: see `_named_parts`
_OUTPUT_DIRS = frozenset({"dist", "build", "htmlcov"})
# Left out also inside an excluded directory
_NEVER_SEARCHED = frozenset({".git/", "__pycache__/"})


def _path_parts(path: str) -> tuple[str, ...]:
    normalized = posixpath.normpath(path.replace("\\", "/"))  # Without "..", "." and "//"
    return tuple(part for part in normalized.split("/") if part not in {"", "."})


def _named_parts(path: str, cwd: str | None) -> tuple[str, ...]:
    """The segments of ``path`` that say what is searched, not where the project lies.

    Those below the working directory. Of a path elsewhere only the last one, and none of a
    directory the working directory lies in.
    """
    parts = _path_parts(path)
    base = _path_parts(cwd) if cwd else ()
    # Case doesn't count: Windows drive letters come in both
    lower, lower_base = [[part.lower() for part in p] for p in (parts, base)]
    if base and lower[: len(base)] == lower_base:
        return parts[len(base) :]
    if base and lower_base[: len(parts)] == lower:
        return ()
    return parts if not path.startswith(("/", "\\")) and path[1:2] != ":" else parts[-1:]


def _is_inside_excluded_dir(path: str, cwd: str | None) -> bool:
    """Whether ``path`` is, or lies in, a directory searches leave out by default.

    Who names such a path wants its files, also if they are gitignored.
    """
    in_tool_dir = not _TOOL_DIRS.isdisjoint(_path_parts(path))
    return in_tool_dir or not _OUTPUT_DIRS.isdisjoint(_named_parts(path, cwd))


def _filter_exclude_patterns(
    path: str, exclude_patterns: list[str], cwd: str | None = None
) -> list[str]:
    """Drop the patterns that would hide what a search in ``path`` is for.

    These are the directories the path itself lies in and, inside an excluded directory, the
    other default ones too: packages in ``node_modules`` keep their code in ``dist``.
    """
    inside = _is_inside_excluded_dir(path, cwd)
    every = _path_parts(path)
    # GNU grep applies --exclude-dir to the searched directory itself too: its name never counts
    parts = {*_named_parts(path, cwd), *_TOOL_DIRS.intersection(every), *every[-1:]}
    return [
        pattern
        for pattern in exclude_patterns
        if pattern.rstrip("/") not in parts
        and not (
            inside
            and pattern.endswith("/")
            and pattern in DEFAULT_EXCLUDE_PATTERNS
            and pattern not in _NEVER_SEARCHED
        )
    ]


async def _is_file(env: ExecutionEnvironment, path: str) -> bool:
    """Whether ``path`` is a file for the commands of ``env`` (its file system may differ)."""
    from exxec import LocalExecutionEnvironment

    if isinstance(env, LocalExecutionEnvironment):  # Windows has no ``test``
        return await asyncio.to_thread(Path(env.cwd or ".", path).is_file)
    try:
        result = await env.execute_command(f"test -f {shlex.quote(path)}", timeout=10)
    except Exception:  # noqa: BLE001
        return False
    return result.exit_code == 0


async def grep_with_subprocess(
    env: ExecutionEnvironment,
    pattern: str,
    path: str,
    *,
    backend: GrepBackend | None = None,
    case_sensitive: bool = False,
    max_matches: int = 100,
    max_output_bytes: int = DEFAULT_MAX_SIZE,
    exclude_patterns: list[str] | None = None,
    use_gitignore: bool = True,
    context_lines: int = 0,
    file_pattern: str = "**/*",
    timeout: int = 60,
    cwd: str | None = None,
) -> dict[str, Any]:
    """Execute grep using ExecutionEnvironment (ripgrep or GNU grep).

    Args:
        env: ExecutionEnvironment to run the command in
        pattern: Regex pattern to search for
        path: Directory or file path to search
        backend: Grep backend to use (auto-detected if None)
        case_sensitive: Whether search is case-sensitive
        max_matches: Maximum number of matches in total (more are reported as truncated)
        max_output_bytes: Maximum total output bytes
        exclude_patterns: Patterns to exclude from search
        use_gitignore: Whether to respect .gitignore files
        context_lines: Number of context lines before/after match
        file_pattern: Glob pattern to filter files (e.g. "**/*.py")
        timeout: Command timeout in seconds
        cwd: Working directory the path was resolved with (default: the environment's)

    Returns:
        Dictionary with matches, match_count, and was_truncated flag
    """
    if backend is None:
        backend = await detect_grep_backend(env)

    if backend == "fsspec":
        raise ValueError("Subprocess grep requested but no grep/ripgrep found")

    cwd = cwd or env.cwd
    base_exclude = exclude_patterns or DEFAULT_EXCLUDE_PATTERNS
    # Filter out patterns that the user is explicitly searching inside
    exclude = _filter_exclude_patterns(path, base_exclude, cwd)
    # Disable gitignore if explicitly searching inside an ignored directory
    # (e.g., searching .venv/ when .venv is in .gitignore)
    effective_use_gitignore = use_gitignore and not _is_inside_excluded_dir(path, cwd)

    if backend == "ripgrep":
        cmd_list = _build_ripgrep_command(
            pattern,
            path,
            case_sensitive,
            max_matches,
            exclude,
            effective_use_gitignore,
            context_lines,
            file_pattern,
        )
    else:
        include = _gnu_include_glob(file_pattern)
        # GNU grep applies its filters to a file named on the command line too
        name = path.replace("\\", "/").rpartition("/")[2]
        filtered = include is not None or any(fnmatch(name, pattern) for pattern in exclude)
        if filtered and await _is_file(env, path):
            exclude, include = [], None
        if include is False:
            return {
                "error": f"grep cannot filter by {file_pattern!r} (only file name globs)",
                "matches": "",
                "match_count": 0,
                "was_truncated": False,
            }
        cmd_list = _build_gnu_grep_command(
            pattern, path, case_sensitive, max_matches, exclude, context_lines, include
        )
    # Convert list to shell command string
    command = " ".join(shlex.quote(arg) for arg in cmd_list)
    try:
        result = await env.execute_command(command, timeout=timeout)
        # Exit code 0 = matches found, 1 = no matches, 2+ = error
        if result.exit_code not in {0, 1, None}:
            error_msg = result.stderr or f"Process exited with code {result.exit_code}"
            return {
                "error": f"grep error: {error_msg}",
                "matches": "",
                "match_count": 0,
                "was_truncated": False,
            }

        # Both tools limit matches per file (`--max-count`): the parsers cap the total
        parse = _parse_ripgrep_json_output if backend == "ripgrep" else _parse_gnu_grep_output
        return parse(
            result.stdout or "",
            max_output_bytes,
            max_matches=max_matches,
            context_lines=context_lines,
        )

    except Exception as e:
        logger.exception("Error running grep command")
        return {
            "error": f"Error running grep: {e}",
            "matches": "",
            "match_count": 0,
            "was_truncated": False,
        }


def _build_ripgrep_command(
    pattern: str,
    path: str,
    case_sensitive: bool,
    max_matches: int,
    exclude_patterns: list[str],
    use_gitignore: bool,
    context_lines: int = 0,
    file_pattern: str = "**/*",
) -> list[str]:
    """Build ripgrep command with JSON output."""
    cmd = [
        "rg",
        "--json",  # Use JSON output for robust parsing
        "--no-binary",
        "--max-count",
        str(max_matches + 1),  # Per file; one extra to detect truncation (total: parser)
    ]

    if not case_sensitive:
        cmd.append("--smart-case")

    if not use_gitignore:
        cmd.append("--no-ignore")

    # Add context lines if requested
    if context_lines > 0:
        cmd.extend(["--context", str(context_lines)])

    # The include glob comes first: later globs take precedence, so excludes still win
    if file_pattern not in _MATCH_ALL_GLOBS:
        cmd.extend(["--glob", file_pattern])
    for pattern_exclude in exclude_patterns:
        cmd.extend(["--glob", f"!{pattern_exclude}"])

    cmd.extend(["-e", pattern, path])

    return cmd


_MATCH_ALL_GLOBS = frozenset({"*", "**", "**/*"})


def _gnu_include_glob(file_pattern: str) -> str | Literal[False] | None:
    """Translate a glob into a GNU grep `--include` glob (matched against file names).

    Returns None for "all files" and False if the glob filters by directory,
    which `--include` cannot express.
    """
    if file_pattern in _MATCH_ALL_GLOBS:
        return None
    name_glob = file_pattern.removeprefix("**/")
    return False if "/" in name_glob or "**" in name_glob else name_glob


def _build_gnu_grep_command(
    pattern: str,
    path: str,
    case_sensitive: bool,
    max_matches: int,
    exclude_patterns: list[str],
    context_lines: int = 0,
    include: str | None = None,
) -> list[str]:
    """Build GNU grep command."""
    cmd = [
        "grep",
        "-r",
        "-n",
        "-H",  # File name also when the path is a single file
        "--null",  # NUL after the file name: separates it from `:` (match) / `-` (context)
        "-I",  # Skip binary files
        "-E",  # Extended regex
        f"--max-count={max_matches + 1}",
    ]
    if include:
        cmd.append(f"--include={include}")

    if not case_sensitive and pattern.islower():
        cmd.append("-i")

    # Add context lines if requested
    if context_lines > 0:
        cmd.append(f"--context={context_lines}")

    for pattern_exclude in exclude_patterns:
        if pattern_exclude.endswith("/"):
            dir_pattern = pattern_exclude.rstrip("/")
            cmd.append(f"--exclude-dir={dir_pattern}")
        else:
            cmd.append(f"--exclude={pattern_exclude}")

    cmd.extend(["-e", pattern, path])

    return cmd


def _parse_ripgrep_json_output(
    stdout: str,
    max_output_bytes: int,
    *,
    max_matches: int | None = None,
    context_lines: int = 0,
) -> dict[str, Any]:
    """Parse ripgrep JSON output and format as markdown table.

    Ripgrep --json outputs one JSON object per line with type field:
    - "match": actual match with path, line_number, lines.text
    - "context": context lines around matches
    - "begin"/"end": file boundaries
    - "summary": final statistics
    """
    entries: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            data = anyenv.load_json(line, return_type=dict)
        except anyenv.JsonLoadError:
            continue
        entry_type = data.get("type")
        if entry_type in ("match", "context"):
            match_data = data.get("data", {})
            entries.append({
                "path": match_data.get("path", {}).get("text", ""),
                "line": match_data.get("line_number", 0),
                "content": match_data.get("lines", {}).get("text", "").rstrip("\n"),
                "is_match": entry_type == "match",
            })
    return _format_matches(*_limit_entries(entries, max_output_bytes, max_matches, context_lines))


def _limit_entries(
    entries: list[dict[str, Any]],
    max_output_bytes: int,
    max_matches: int | None,
    context_lines: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Keep entries up to `max_matches` matches in total and `max_output_bytes`.

    Truncated means something was left out: a match beyond the limit, or an entry over
    the size limit. Context lines after the last kept match belong to it only within
    `context_lines`; the others lead up to a cut match and are dropped too.
    """
    kept: list[dict[str, Any]] = []
    total_bytes = 0
    match_count = 0
    last_match: dict[str, Any] | None = None
    for entry in entries:
        limit_reached = max_matches is not None and match_count >= max_matches
        if limit_reached:
            if entry["is_match"]:
                return kept, True
            if last_match is None or not (
                entry["path"] == last_match["path"]
                and entry["line"] <= last_match["line"] + context_lines
            ):
                continue
        entry_size = len(entry["path"]) + len(str(entry["line"])) + len(entry["content"]) + 10
        if total_bytes + entry_size > max_output_bytes:
            return kept, True
        kept.append(entry)
        total_bytes += entry_size
        if entry["is_match"]:
            match_count += 1
            last_match = entry
    return kept, False


def _parse_gnu_grep_output(
    stdout: str,
    max_output_bytes: int,
    *,
    max_matches: int | None = None,
    context_lines: int = 0,
) -> dict[str, Any]:
    """Parse GNU grep output and format as markdown table.

    GNU grep output format (with `--null`): `file<NUL>linenum:content` for matches and
    `file<NUL>linenum-content` for context lines.
    """
    line_pattern = re.compile(r"^(.*?)\0(\d+)([:-])(.*)$")
    entries = [
        {"path": path, "line": int(line_num), "content": content, "is_match": sep == ":"}
        for line in stdout.splitlines()
        if line.strip() and line != "--" and (match := line_pattern.match(line))
        for path, line_num, sep, content in [match.groups()]
    ]
    return _format_matches(*_limit_entries(entries, max_output_bytes, max_matches, context_lines))


def _format_matches(matches: list[dict[str, Any]], was_truncated: bool) -> dict[str, Any]:
    """Format match (and context) entries as a markdown table."""
    match_count = sum(1 for m in matches if m["is_match"])
    if not matches:
        return {"matches": "", "match_count": 0, "was_truncated": was_truncated}

    has_context = match_count < len(matches)
    table_lines = ["| File | Line | Content |", "|------|------|---------|"]
    for m in matches:
        content = m["content"].replace("|", "\\|")
        if len(content) > 100:  # noqa: PLR2004
            content = content[:97] + "..."
        # Mark match lines with indicator if there are context lines
        prefix = "→ " if has_context and m["is_match"] else ""
        table_lines.append(f"| {m['path']} | {m['line']} | {prefix}{content} |")

    return {
        "matches": "\n".join(table_lines),
        "match_count": match_count,
        "was_truncated": was_truncated,
    }


async def grep_with_fsspec(  # noqa: PLR0915
    fs: AsyncFileSystem,
    pattern: str,
    path: str,
    *,
    file_pattern: str = "**/*",
    case_sensitive: bool = False,
    max_matches: int = 100,
    max_output_bytes: int = DEFAULT_MAX_SIZE,
    context_lines: int = 0,
    cwd: str | None = None,
) -> dict[str, Any]:
    """Execute grep using fsspec filesystem (Python implementation).

    Args:
        fs: FSSpec filesystem instance
        pattern: Regex pattern to search for
        path: Directory or file path to search
        file_pattern: Glob pattern to filter files (below a directory)
        case_sensitive: Whether search is case-sensitive
        max_matches: Maximum total matches across all files
        max_output_bytes: Maximum total output bytes
        context_lines: Number of context lines before/after match
        cwd: Working directory (``dist`` or ``build`` above it are no build output)

    Returns:
        Dictionary with matches as markdown table
    """
    try:
        flags = 0 if case_sensitive else re.IGNORECASE
        regex = re.compile(pattern, flags)
    except re.error as e:
        return {"error": f"Invalid regex pattern: {e}"}

    matches: list[dict[str, Any]] = []
    match_count = 0
    total_bytes = 0
    was_truncated = False
    try:
        if await fs._isfile(path):
            file_paths = [path]
        else:
            # The base is a path, not a pattern ([id] directories of web routes)
            glob_path = f"{glob.escape(path.rstrip('/'))}/{file_pattern}"
            file_paths = await filter_listing(
                fs,
                path,
                await fs._glob(glob_path),
                use_ignore_files=not _is_inside_excluded_dir(path, cwd),
            )
        for file_path in file_paths:
            if was_truncated or total_bytes >= max_output_bytes:
                was_truncated = True
                break

            # Skip directories
            if await fs._isdir(file_path):
                continue

            try:
                file_content = await fs._cat_file(file_path)  # Not _cat: no glob expansion
                # Skip binary files
                if b"\x00" in file_content[:8192]:
                    continue
                text = file_content.decode("utf-8", errors="replace")
                lines = file_lines(text)

                last_emitted = 0  # Last line number (1-based) added for this file
                for idx, line in enumerate(lines):
                    if not regex.search(line):
                        continue
                    # Truncated only if there is a match beyond the limit
                    if match_count >= max_matches or total_bytes >= max_output_bytes:
                        was_truncated = True
                        break
                    start = max(idx - context_lines, last_emitted)
                    end = min(idx + context_lines + 1, len(lines))
                    for i in range(start, end):
                        content = lines[i].rstrip()
                        entry_size = len(file_path) + len(str(i + 1)) + len(content) + 10
                        if total_bytes + entry_size > max_output_bytes:
                            was_truncated = True
                            break
                        is_match = i == idx or (i > idx and bool(regex.search(lines[i])))
                        matches.append({
                            "path": file_path,
                            "line": i + 1,
                            "content": content,
                            "is_match": is_match,
                        })
                        total_bytes += entry_size
                        last_emitted = i + 1
                    if was_truncated:
                        break
                    match_count += 1

            except Exception as e:  # noqa: BLE001
                logger.debug("Error reading file during grep", file=file_path, error=str(e))
                continue

    except Exception as e:
        logger.exception("Error in fsspec grep")
        return {"error": f"Grep failed: {e}"}

    return _format_matches(matches, was_truncated)
