"""Mgrep semantic search toolset implementation.

Provides semantic code search using mgrep (https://github.com/mixedbread-ai/mgrep).
Manages the mgrep watcher lifecycle via ExecutionEnvironment abstractions.
"""

from __future__ import annotations

import shlex
from typing import TYPE_CHECKING, Any, Self

from llmling_agent.log import get_logger
from llmling_agent.resource_providers import ResourceProvider


if TYPE_CHECKING:
    from types import TracebackType

    from anyenv.code_execution import ExecutionEnvironment

    from llmling_agent.tools.base import Tool


logger = get_logger(__name__)


class MgrepTools(ResourceProvider):
    """Provider for mgrep semantic search tools.

    Starts `mgrep watch` on context entry to keep the index in sync,
    and stops it on exit. Provides semantic search as a tool.

    Requires mgrep to be installed (`npm install -g @mixedbread/mgrep`).
    """

    def __init__(
        self,
        env: ExecutionEnvironment | None = None,
        cwd: str | None = None,
        api_key: str | None = None,
        store: str | None = None,
        name: str = "mgrep",
    ) -> None:
        """Initialize mgrep tools provider.

        Args:
            env: Execution environment to use (defaults to LocalExecutionEnvironment)
            cwd: Working directory for mgrep (defaults to current directory)
            api_key: Mixedbread API key (alternative to browser login)
            store: Store name for indexing (defaults to mgrep's default)
            name: Provider name
        """
        super().__init__(name=name)
        self._env = env
        self._owned_env = False
        self.cwd = cwd
        self.api_key = api_key
        self.store = store
        self._watch_process_id: str | None = None
        self._tools: list[Tool] | None = None

    def _get_env(self) -> ExecutionEnvironment:
        """Get or create execution environment."""
        if self._env is None:
            from anyenv.code_execution import LocalExecutionEnvironment

            self._env = LocalExecutionEnvironment()
            self._owned_env = True
        return self._env

    def _build_env_vars(self) -> dict[str, str]:
        """Build environment variables for mgrep commands."""
        env_vars: dict[str, str] = {}
        if self.api_key:
            env_vars["MXBAI_API_KEY"] = self.api_key
        if self.store:
            env_vars["MXBAI_STORE"] = self.store
        return env_vars

    async def __aenter__(self) -> Self:
        """Start mgrep watcher on context entry."""
        await super().__aenter__()

        env = self._get_env()
        if self._owned_env:
            await env.__aenter__()

        # Start mgrep watch as background process
        env_vars = self._build_env_vars()
        try:
            self._watch_process_id = await env.process_manager.start_process(
                command="mgrep",
                args=["watch"],
                cwd=self.cwd,
                env=env_vars if env_vars else None,
            )
            logger.info(
                "Started mgrep watcher",
                process_id=self._watch_process_id,
                cwd=self.cwd,
            )
        except Exception as e:
            logger.warning("Failed to start mgrep watcher: %s", e)
            # Don't fail - search might still work if already indexed

        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Stop mgrep watcher on context exit."""
        env = self._get_env()

        # Kill the watcher process
        if self._watch_process_id:
            try:
                await env.process_manager.kill_process(self._watch_process_id)
                await env.process_manager.release_process(self._watch_process_id)
                logger.info("Stopped mgrep watcher", process_id=self._watch_process_id)
            except Exception as e:
                logger.warning("Failed to stop mgrep watcher: %s", e)
            self._watch_process_id = None

        # Cleanup owned environment
        if self._owned_env and self._env is not None:
            await self._env.__aexit__(exc_type, exc_val, exc_tb)

        await super().__aexit__(exc_type, exc_val, exc_tb)

    async def get_tools(self) -> list[Tool]:
        """Get mgrep search tools."""
        if self._tools is not None:
            return self._tools

        self._tools = [
            self.create_tool(
                self.semantic_search,
                category="search",
                read_only=True,
                idempotent=True,
                open_world=True,
            ),
        ]
        return self._tools

    async def semantic_search(
        self,
        query: str,
        path: str | None = None,
        max_results: int = 10,
        show_content: bool = False,
        sync: bool = False,
    ) -> dict[str, Any]:
        """Search files semantically using natural language.

        Uses mgrep for semantic code search - describe what you're looking for
        in natural language rather than exact patterns.

        Args:
            query: Natural language search query (e.g., "where do we set up auth?")
            path: Optional path to search within (relative to cwd)
            max_results: Maximum number of results to return
            show_content: Whether to include file content in results
            sync: Force sync files before searching

        Returns:
            Search results with file paths and line ranges
        """
        env = self._get_env()

        # Build mgrep command
        args = ["-m", str(max_results)]
        if show_content:
            args.append("--content")
        if sync:
            args.append("--sync")

        # Query must be quoted for shell
        args.append(shlex.quote(query))

        if path:
            args.append(shlex.quote(path))

        command = f"mgrep {' '.join(args)}"

        # Add env vars inline if needed
        env_vars = self._build_env_vars()
        if env_vars:
            env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_vars.items())
            command = f"{env_prefix} {command}"

        try:
            result = await env.execute_command(command)

            if result.success:
                return {
                    "success": True,
                    "output": result.stdout or "",
                    "query": query,
                    "path": path,
                }
            return {
                "success": False,
                "error": result.stderr or "Search failed",
                "output": result.stdout or "",
                "query": query,
            }

        except Exception as e:
            logger.exception("mgrep search failed")
            return {
                "success": False,
                "error": str(e),
                "query": query,
            }
