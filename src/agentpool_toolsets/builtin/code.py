"""Provider for code formatting and linting tools."""

from pathlib import Path, PurePath
import time
from typing import TYPE_CHECKING

from upathtools import is_directory

from agentpool.agents.context import AgentContext  # noqa: TC001
from agentpool.log import get_logger
from agentpool.resource_providers import ResourceProvider
from agentpool.utils.file_locks import file_lock
from agentpool.utils.listing_filter import filter_listing_detail
from agentpool_toolsets.fsspec_toolset.diagnostics import (
    DiagnosticsManager,
    format_diagnostics_table,
    format_run_summary,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from exxec.base import ExecutionEnvironment
    from fsspec.asyn import AsyncFileSystem

    from agentpool.tools.base import Tool
    from agentpool_toolsets.fsspec_toolset.diagnostics import DiagnosticsConfig, DiagnosticsResult

logger = get_logger(__name__)


def _describe_run_without_issues(result: DiagnosticsResult, path: str) -> str:
    """Say whether a run without issues means that the code is clean."""
    if not result.runs:
        return f"Not checked: no diagnostic tool is available for {path}"
    status = "No issues found." if result.success else "Diagnostics incomplete."
    return f"{status} {format_run_summary(result)}"


class CodeTools(ResourceProvider):
    """Provider for code analysis and transformation tools."""

    def __init__(
        self,
        env: ExecutionEnvironment | None = None,
        name: str = "code",
        cwd: str | None = None,
        diagnostics_config: DiagnosticsConfig | None = None,
    ) -> None:
        """Initialize with an optional execution environment.

        Args:
            env: Execution environment to operate on. If None, falls back to agent.env
            name: Name for this toolset provider
            cwd: Optional cwd to resolve relative paths against (falls back to env.cwd)
            diagnostics_config: Configuration for diagnostic tools (server selection, etc.)
        """
        super().__init__(name=name)
        self._explicit_env = env
        self._explicit_cwd = cwd
        self._diagnostics_config = diagnostics_config
        self._tools: list[Tool] | None = None

    def _get_env(self, agent_ctx: AgentContext) -> ExecutionEnvironment:
        """Get execution environment (explicit or from agent)."""
        return self._explicit_env or agent_ctx.agent.env

    def _get_cwd(self, agent_ctx: AgentContext) -> str | None:
        """Get working directory (explicit, from env, or from agent.env)."""
        if self._explicit_cwd:
            return self._explicit_cwd
        env = self._get_env(agent_ctx)
        return env.cwd

    def _get_fs(self, agent_ctx: AgentContext) -> AsyncFileSystem:
        """Get filesystem (from env or fallback to local)."""
        env = self._get_env(agent_ctx)
        return env.get_fs()

    def _resolve_path(self, path: str, agent_ctx: AgentContext) -> str:
        """Resolve a potentially relative path to an absolute path.

        Gets cwd from explicit cwd, env.cwd, or agent.env.cwd.
        If cwd is set and path is relative, resolves relative to cwd.
        Otherwise returns the path as-is.
        """
        cwd = self._get_cwd(agent_ctx)
        if cwd and not (path.startswith("/") or (len(path) > 1 and path[1] == ":")):
            return str(Path(cwd) / path)
        return path

    async def get_tools(self) -> Sequence[Tool]:
        """Get code analysis tools."""
        if self._tools is not None:
            return self._tools

        # Always register - checks for env at runtime (self.execution_env or agent.env).
        # Both run external tools (ruff, biome, prettier, ty, mypy, ...) in the environment,
        # which may load project config and plugins: execute tools that need confirmation
        # in "per_tool" mode, not read-only search tools.
        self._tools = [
            self.create_tool(tool, category="execute", requires_confirmation=True)
            for tool in (self.format_code, self.run_diagnostics)
        ]
        return self._tools

    async def format_code(  # noqa: D417
        self, agent_ctx: AgentContext, path: str, language: str | None = None
    ) -> str:
        """Format and lint a file in place, returning a concise summary.

        Uses the settings of the file's project. Fixes of the linter are saved too, issues
        it can't fix are listed.

        Args:
            path: Path to the file to format
            language: Programming language, for a file whose name doesn't tell it

        Returns:
            Short status message about formatting/linting results
        """
        from agentpool_toolsets.builtin.formatting import (
            FileFormatter,
            FormattingError,
            find_formatter,
        )

        resolved = self._resolve_path(path, agent_ctx)
        start = time.perf_counter()
        try:
            fs = self._get_fs(agent_ctx)
            async with file_lock(fs, resolved):
                content = await fs._cat_file(resolved)
                original = content.encode() if isinstance(content, str) else content
                text = original.decode("utf-8")
                files = FileFormatter(self._get_env(agent_ctx), fs)
                found = find_formatter(files.registry, resolved, text, language)
                if found is None:
                    kind = language or PurePath(path).suffix or "unknown"
                    return f"❌ Unsupported language: {kind}"
                changed, issues = await files.format_file(resolved, original, *found)
        except FileNotFoundError:
            return f"❌ File not found: {path}"
        except UnicodeDecodeError:
            return f"❌ Failed: {path} isn't UTF-8 text"
        except FormattingError as e:
            return f"❌ Failed, {path} is unchanged: {e}"
        except Exception as e:  # noqa: BLE001
            return f"❌ Error: {type(e).__name__}: {e}"

        changes = "formatted and saved" if changed else "no changes needed"
        lint_status = "has issues" if issues else "not linted" if issues is None else "clean"
        duration = f"{time.perf_counter() - start:.2f}s"
        summary = f"✅ {path}: {changes}, {lint_status} ({duration})"
        return f"{summary}\n\n{issues}" if issues else summary

    async def run_diagnostics(self, agent_ctx: AgentContext, path: str) -> str:  # noqa: D417
        """Run LSP diagnostics (type checking, linting) on files.

        Uses available CLI diagnostic tools (ty, pyrefly, oxlint, biome, cargo check)
        to check code for errors, warnings, and style issues. For Rust files the whole
        crate or workspace is checked.

        Args:
            path: Path to file or directory to check. For directories, checks all
                  supported files recursively.

        Returns:
            Formatted diagnostic output showing errors, warnings, and info messages.
            Returns a message if no diagnostics tools are available.

        Note:
            Only available when CodeTools is initialized with an ExecutionEnvironment.
            Automatically detects available diagnostic tools and runs appropriate
            ones based on file extensions.
        """
        resolved = self._resolve_path(path, agent_ctx)
        fs = self._get_fs(agent_ctx)
        env = self._get_env(agent_ctx)
        # Create diagnostics manager with config
        manager = DiagnosticsManager(env, config=self._diagnostics_config)

        # Progress callback that emits tool_call_progress events
        async def progress_callback(
            message: str,
            *,
            server_id: str | None = None,
            command: str | None = None,
            status: str = "running",
        ) -> None:
            items = []
            if command:
                items.append(f"```bash\n{command}\n```")
            await agent_ctx.events.tool_call_progress(message, items=items or None)

        # Check if path is directory or file
        try:
            is_dir = await fs._isdir(resolved)
        except Exception:  # noqa: BLE001
            is_dir = False

        if is_dir:
            # Collect all files in directory
            try:
                files = await fs._find(resolved, detail=True)
                files = await filter_listing_detail(fs, resolved, files)
                file_paths = [
                    p
                    for p, info in files.items()
                    if not await is_directory(fs, p, entry_type=info["type"])
                ]
            except Exception as e:  # noqa: BLE001
                return f"Error scanning directory: {e}"

            if not file_paths:
                return f"No files found in: {path}"

            result = await manager.run_for_files(file_paths, progress=progress_callback)
        else:
            # Single file
            try:
                result = await manager.run_for_file(resolved, progress=progress_callback)
            except FileNotFoundError:
                return f"File not found: {path}"
            except Exception as e:  # noqa: BLE001
                return f"Error running diagnostics: {e}"

        # Format output
        if not result.diagnostics:
            return _describe_run_without_issues(result, path)

        formatted = format_diagnostics_table(result.diagnostics)
        summary = format_run_summary(result)
        await agent_ctx.events.tool_call_progress(summary, status="in_progress", items=[formatted])
        return f"{summary}\n\n{formatted}"
