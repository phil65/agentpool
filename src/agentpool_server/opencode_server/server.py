"""OpenCode-compatible FastAPI server.

This server implements the OpenCode API endpoints to allow OpenCode SDK clients
to interact with AgentPool agents.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, Request  # noqa: TC002
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response

from agentpool.models.manifest import AgentsManifest
from agentpool_server.opencode_server.routes import (
    agent_router,
    app_router,
    config_router,
    file_router,
    global_router,
    lsp_router,
    message_router,
    permission_router,
    pty_router,
    question_router,
    session_router,
    tui_router,
)
from agentpool_server.opencode_server.state import ServerState


class OpenCodeJSONResponse(JSONResponse):
    """Custom JSON response that excludes None values (like OpenCode does)."""

    def render(self, content: Any) -> bytes:
        from fastapi.encoders import jsonable_encoder

        return super().render(jsonable_encoder(content, exclude_none=True))


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Set as AbstractSet

    from agentpool.storage.manager import TitleGeneratedEvent


VERSION = "0.1.0"


async def check_pypi_version(package: str = "agentpool") -> str | None:
    """Check PyPI for the latest version of a package.

    Args:
        package: Package name to check

    Returns:
        Latest version string, or None if check fails
    """
    import httpx

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"https://pypi.org/pypi/{package}/json")
            if response.status_code == 200:  # noqa: PLR2004
                data: dict[str, Any] = response.json()
                info: dict[str, Any] = data.get("info", {})
                version: str | None = info.get("version")
                return version
    except Exception:  # noqa: BLE001
        pass
    return None


def compare_versions(current: str, latest: str) -> bool:
    """Check if latest version is newer than current.

    Args:
        current: Current version string
        latest: Latest version string

    Returns:
        True if latest is newer than current
    """
    from packaging.version import Version

    try:
        return Version(latest) > Version(current)
    except Exception:  # noqa: BLE001
        return False


def create_app(  # noqa: PLR0915
    *,
    manifest: AgentsManifest,
    working_dir: str | None = None,
    main_agent_name: str | None = None,
) -> FastAPI:
    """Create the FastAPI application.

    Args:
        manifest: Agent configuration manifest.
        working_dir: Working directory for file operations. Defaults to cwd.
        main_agent_name: Name of the main agent to use (defaults to manifest default).

    Returns:
        Configured FastAPI application.
    """
    import logfire

    # Pool will be created and entered in lifespan
    state = ServerState(
        working_dir=working_dir or str(Path.cwd()),
        manifest=manifest,
        main_agent_name=main_agent_name,
    )

    # Watchers for VCS and file events
    git_branch_watcher: Any = None
    project_file_watcher: Any = None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:  # noqa: PLR0915
        nonlocal git_branch_watcher, project_file_watcher
        import logging

        from watchfiles import Change

        from agentpool import AgentPool
        from agentpool.utils.file_watcher import FileWatcher, GitBranchWatcher
        from agentpool_server.opencode_server.models.events import (
            FileWatcherUpdatedEvent,
            Todo,
            TodoUpdatedEvent,
            VcsBranchUpdatedEvent,
        )

        log = logging.getLogger(__name__)

        # --- Create and enter the default pool (for server-level operations) ---
        # Note: Each session will create its own pool for isolation
        default_pool = AgentPool(manifest, main_agent_name=main_agent_name)
        await default_pool.__aenter__()
        state._default_pool = default_pool

        # --- Set up todo change callback ---
        async def on_todo_change(tracker: Any) -> None:
            """Broadcast todo updates to all active sessions."""
            todos = [
                Todo(id=e.id, content=e.content, status=e.status, priority=e.priority)
                for e in tracker.entries
            ]
            for session_id in state.sessions:
                event = TodoUpdatedEvent.create(session_id=session_id, todos=todos)
                await state.broadcast_event(event)

        default_pool.todos.on_change = on_todo_change

        # --- Set up title generation callback ---
        async def on_title_generated(event: TitleGeneratedEvent) -> None:
            """Update session when title is generated by StorageManager."""
            from agentpool_server.opencode_server.converters import opencode_to_session_data
            from agentpool_server.opencode_server.models.events import SessionUpdatedEvent

            log.info("on_title_generated called: %s, title=%s", event.session_id, event.title)
            session_id = event.session_id
            if session_id in state.sessions:
                session = state.sessions[session_id]
                updated_session = session.model_copy(update={"title": event.title})
                state.sessions[session_id] = updated_session
                # Get agent from session's pool if available, else default
                session_pool = state.get_session_pool(session_id)
                agent_name = session_pool.main_agent.name if session_pool else state.agent.name
                session_data = opencode_to_session_data(
                    updated_session,
                    agent_name=agent_name,
                    pool_id=default_pool.manifest.config_file_path,
                )
                await default_pool.sessions.store.save(session_data)
                await state.broadcast_event(SessionUpdatedEvent.create(updated_session))
            else:
                log.warning("Session %s not found in state.sessions", session_id)

        if default_pool.storage:
            default_pool.storage.title_generated.connect(on_title_generated)

        log = logging.getLogger(__name__)

        # --- Git branch watcher ---
        async def on_branch_change(branch: str | None) -> None:
            """Broadcast branch change to all subscribers."""
            log.info("Broadcasting vcs.branch.updated event: %s", branch)
            event = VcsBranchUpdatedEvent.create(branch=branch)
            await state.broadcast_event(event)

        log.info("Setting up GitBranchWatcher for: %s", state.working_dir)
        git_branch_watcher = GitBranchWatcher(
            repo_path=state.working_dir,
            callback=on_branch_change,
        )
        await git_branch_watcher.start()
        log.info("GitBranchWatcher started, current branch: %s", git_branch_watcher.current_branch)

        # --- Project file watcher ---
        # Map watchfiles Change types to OpenCode event types
        change_type_map: dict[Change, str] = {
            Change.added: "add",
            Change.modified: "change",
            Change.deleted: "unlink",
        }

        # Get ignore patterns from config
        ignore_patterns: list[str] = []
        if state.config and state.config.watcher and state.config.watcher.ignore:
            ignore_patterns = state.config.watcher.ignore

        def should_ignore(file_path: str) -> bool:
            """Check if a file path should be ignored."""
            import fnmatch

            # Always ignore .git
            if "/.git/" in file_path or file_path.endswith("/.git"):
                return True
            # Check user-configured patterns
            rel_path = file_path
            if state.working_dir and file_path.startswith(state.working_dir):
                rel_path = file_path[len(state.working_dir) :].lstrip("/")
            return any(fnmatch.fnmatch(rel_path, pat) for pat in ignore_patterns)

        async def on_file_change(changes: AbstractSet[tuple[Change, str]]) -> None:
            """Broadcast file changes to all subscribers."""
            for change_type, file_path in changes:
                if should_ignore(file_path):
                    continue
                event_type = change_type_map.get(change_type, "change")
                log.info("Broadcasting file.watcher.updated: %s %s", event_type, file_path)
                event = FileWatcherUpdatedEvent.create(file=file_path, event=event_type)  # type: ignore[arg-type]
                await state.broadcast_event(event)

        log.info("Setting up project FileWatcher for: %s", state.working_dir)
        project_file_watcher = FileWatcher(
            paths=[state.working_dir],
            callback=on_file_change,
            debounce=500,  # 500ms debounce to batch rapid changes
        )
        await project_file_watcher.start()
        log.info("Project FileWatcher started")

        # --- Version update check (triggered when first client connects) ---
        async def check_for_updates() -> None:
            """Check PyPI for updates and notify via toast."""
            from agentpool import __version__ as current_version
            from agentpool_server.opencode_server.models.events import TuiToastShowEvent

            latest = await check_pypi_version("agentpool")
            if latest and compare_versions(current_version, latest):
                log.info("Update available: %s -> %s", current_version, latest)
                event = TuiToastShowEvent.create(
                    title="Update Available",
                    message=f"agentpool {latest} is available (current: {current_version})",
                    variant="info",
                    duration=10000,
                )
                await state.broadcast_event(event)

        # Register callback to run when first SSE client connects
        state.on_first_subscriber = check_for_updates

        yield

        # Shutdown - clean up
        default_pool.todos.on_change = None
        if git_branch_watcher:
            await git_branch_watcher.stop()
        if project_file_watcher:
            await project_file_watcher.stop()
        # Clean up LSP servers
        if state.lsp_manager is not None:
            await state.lsp_manager.stop_all()

        # Close all session pools
        await state.close_all_session_pools()

        # Exit the default pool
        await default_pool.__aexit__(None, None, None)
        state._default_pool = None

    app = FastAPI(
        title="OpenCode-Compatible API",
        description="AgentPool server with OpenCode API compatibility",
        version=VERSION,
        lifespan=lifespan,
        default_response_class=OpenCodeJSONResponse,
    )

    # Add CORS middleware (required for OpenCode TUI)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Store state on app for access in routes
    app.state.server_state = state

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        body = await request.body()
        print(f"Validation error for {request.url}")
        print(f"Body: {body.decode()}")
        print(f"Errors: {exc.errors()}")
        return JSONResponse(
            status_code=422,
            content={"detail": exc.errors(), "body": body.decode()},
        )

    # Register routers
    app.include_router(global_router)
    app.include_router(app_router)
    app.include_router(config_router)
    app.include_router(session_router)
    app.include_router(message_router)
    app.include_router(file_router)
    app.include_router(agent_router)
    app.include_router(permission_router)
    app.include_router(question_router)
    app.include_router(pty_router)
    app.include_router(tui_router)
    app.include_router(lsp_router)

    # OpenAPI doc redirect
    @app.get("/doc")
    async def get_doc() -> RedirectResponse:
        """Redirect to OpenAPI docs."""
        return RedirectResponse(url="/docs")

    # Proxy catch-all for OpenCode's hosted web UI
    # This must be registered LAST so it doesn't catch API routes
    @app.api_route("/{path:path}", methods=["GET", "HEAD", "OPTIONS"])
    async def proxy_web_ui(request: Request, path: str) -> Response:
        """Proxy unmatched GET requests to OpenCode's hosted web UI.

        This allows users to open http://localhost:4096 in a browser and get
        the full OpenCode web interface, which then makes API calls back to
        this local server for all data operations.
        """
        import httpx

        # Build target URL
        url = f"https://app.opencode.ai/{path}"
        if request.url.query:
            url += f"?{request.url.query}"

        async with httpx.AsyncClient(timeout=30.0) as client:
            # Forward the request
            response = await client.request(
                method=request.method,
                url=url,
                headers={"host": "app.opencode.ai"},
                follow_redirects=True,
            )

            # Filter out hop-by-hop headers that shouldn't be forwarded
            excluded_headers = {
                "content-encoding",
                "content-length",
                "transfer-encoding",
                "connection",
            }
            headers = {
                k: v for k, v in response.headers.items() if k.lower() not in excluded_headers
            }

            return Response(
                content=response.content,
                status_code=response.status_code,
                headers=headers,
                media_type=response.headers.get("content-type"),
            )

    logfire.instrument_fastapi(app)
    return app


class OpenCodeServer:
    """OpenCode-compatible server wrapper.

    Provides a convenient interface for running the server.
    """

    def __init__(
        self,
        manifest: AgentsManifest,
        *,
        host: str = "127.0.0.1",
        port: int = 4096,
        working_dir: str | None = None,
        main_agent_name: str | None = None,
    ) -> None:
        """Initialize the server.

        Args:
            manifest: Agent configuration manifest.
            host: Host to bind to.
            port: Port to listen on.
            working_dir: Working directory for file operations.
            main_agent_name: Name of the main agent to use.
        """
        self.host = host
        self.port = port
        self.manifest = manifest
        self.working_dir = working_dir
        self.main_agent_name = main_agent_name
        self._app: FastAPI | None = None

    @property
    def app(self) -> FastAPI:
        """Get or create the FastAPI application."""
        if self._app is None:
            self._app = create_app(
                manifest=self.manifest,
                working_dir=self.working_dir,
                main_agent_name=self.main_agent_name,
            )
        return self._app

    def run(self) -> None:
        """Run the server (blocking)."""
        import uvicorn

        uvicorn.run(self.app, host=self.host, port=self.port)

    async def run_async(self) -> None:
        """Run the server asynchronously."""
        import uvicorn

        config = uvicorn.Config(self.app, host=self.host, port=self.port, ws="websockets-sansio")
        server = uvicorn.Server(config)
        await server.serve()


def run_server(
    manifest: AgentsManifest,
    *,
    host: str = "127.0.0.1",
    port: int = 4096,
    working_dir: str | None = None,
    main_agent_name: str | None = None,
) -> None:
    """Run the OpenCode-compatible server.

    Args:
        manifest: Agent configuration manifest.
        host: Host to bind to.
        port: Port to listen on.
        working_dir: Working directory for file operations.
        main_agent_name: Name of the main agent to use.
    """
    server = OpenCodeServer(
        manifest,
        host=host,
        port=port,
        working_dir=working_dir,
        main_agent_name=main_agent_name,
    )
    server.run()


if __name__ == "__main__":
    from agentpool import config_resources
    from agentpool.models.manifest import AgentsManifest

    manifest = AgentsManifest.from_file(config_resources.CLAUDE_CODE_ASSISTANT)
    run_server(manifest)
