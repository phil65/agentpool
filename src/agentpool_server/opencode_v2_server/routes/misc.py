"""Endpoints for OpenCode features AgentPool has no counterpart for.

Listing endpoints answer with empty collections so clients render normally; mutating
endpoints answer with a typed ``ServiceUnavailableError`` (503). Covered: plugins,
integrations, credentials, generation (text/image/video/speech/transcription/decisions),
voice, client MCP, persistent PTYs, media/blobs, session assets, automations, artifacts,
references, web search, usage limits, plugin RPC, push notifications, spaces, the browser
tunnel and debugging. Machines, environment secrets, MCP Apps and scratch locations answer
``ForbiddenError`` (403), like an OpenCode server with those features off.
Feature flags: none are on.
"""

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse, Response

from agentpool_server.opencode_v2_server.deps import DirectoryDep, StateDep, V2Response, ok
from agentpool_server.opencode_v2_server.errors import ApiError, unavailable
from agentpool_server.opencode_v2_server.events import dump_model
from agentpool_server.opencode_v2_server.location import public_ref
from opencode_v2_sdk.models import (
    BlobListResponse,
    BlobListResponseCursor,
    BlobNotFoundErrorEncoded,
    CredentialListResponse,
    ExperimentalArtifactsListResponse,
    ExperimentalArtifactsProvidersResponse,
    ExperimentalAutomationListResponse,
    ExperimentalFlagGetResponse,
    ExperimentalPersistentPtyListResponse,
    ExperimentalPushGetResponse,
    ExperimentalUsageLimitsResponse,
    ForbiddenErrorEncoded,
    IntegrationListResponse,
    PluginListResponse,
    PushInfo,
    PushSettings,
    ReferenceListResponse,
    RpcErrorEncoded,
    WebsearchProvidersResponse,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine


router = APIRouter(tags=["misc"], default_response_class=V2Response)


# --- listings (empty) ----------------------------------------------------------------------


@router.get("/api/plugin")
async def plugin_list(directory: DirectoryDep) -> Response:
    """Plugins (AgentPool extends agents via toolsets, not OpenCode plugins)."""
    return ok(PluginListResponse(location=public_ref(directory), data=[]))


@router.get("/api/integration")
async def integration_list(directory: DirectoryDep) -> Response:
    """Provider integrations (credentials come from the AgentPool configuration)."""
    return ok(IntegrationListResponse(location=public_ref(directory), data=[]))


@router.get("/api/credential")
async def credential_list() -> Response:
    """Stored credentials (none: credentials come from the AgentPool configuration)."""
    return ok(CredentialListResponse(data=[]))


@router.get("/api/reference")
async def reference_list(directory: DirectoryDep) -> Response:
    """Referenced external repositories."""
    return ok(ReferenceListResponse(location=public_ref(directory), data=[]))


@router.get("/api/websearch/provider")
async def websearch_providers(directory: DirectoryDep) -> Response:
    """Web search providers (web search is provided by agent toolsets)."""
    return ok(WebsearchProvidersResponse(location=public_ref(directory), data=[]))


@router.get("/api/experimental/usage/limits")
async def usage_limits(state: StateDep, directory: DirectoryDep) -> Response:
    """Plan usage limits of the main agent (e.g. Claude Code's rate-limit windows)."""
    from agentpool_server.opencode_v2_server.quota import usage_info

    node = state.catalog.get_node(state.catalog.default_agent_name())
    data = await usage_info(node)
    return ok(ExperimentalUsageLimitsResponse(location=public_ref(directory), data=data))


@router.get("/api/experimental/automation")
async def automation_list() -> Response:
    """Scheduled automations (use AgentPool jobs/triggers instead)."""
    return ok(ExperimentalAutomationListResponse(data=[]))


@router.get("/api/experimental/artifacts")
async def artifacts_list(directory: DirectoryDep) -> Response:
    """Artifacts."""
    return ok(ExperimentalArtifactsListResponse(location=public_ref(directory), data=[]))


@router.get("/api/experimental/artifacts/providers")
async def artifacts_providers(directory: DirectoryDep) -> Response:
    """Artifact providers."""
    return ok(ExperimentalArtifactsProvidersResponse(location=public_ref(directory), data=[]))


@router.get("/api/experimental/session/{session_id}/terminal")
async def persistent_pty_list(session_id: str) -> Response:
    """Persistent session terminals (not supported; see ``serverInfo.capabilities``)."""
    return ok(ExperimentalPersistentPtyListResponse(data=[]))


@router.get("/api/experimental/migration/v1")
async def migration_status() -> Response:
    """V1 data migration status (nothing to migrate)."""
    return JSONResponse({"status": "completed"})


@router.get("/api/experimental/flag")
async def flag_get(directory: DirectoryDep) -> Response:
    """Feature flags: none are on (flags not listed are off)."""
    return ok(ExperimentalFlagGetResponse(location=public_ref(directory), data={}))


@router.get("/api/experimental/push")
async def push_get() -> Response:
    """Push notifications: no devices registered, nothing paused."""
    info = PushInfo(settings=PushSettings(paused=False), devices=[], sessions={})
    return ok(ExperimentalPushGetResponse(data=info))


@router.get("/api/debug/location")
async def debug_locations(state: StateDep) -> Response:
    """Locations with loaded sessions."""
    directories = sorted({s.directory for s in state.sessions.values()} | {state.working_dir})
    return JSONResponse([dump_model(public_ref(d)) for d in directories])


@router.delete("/api/debug/location", status_code=204)
async def debug_evict(directory: DirectoryDep) -> Response:
    """Evict a location (nothing is cached per location)."""
    return Response(status_code=204)


@router.get("/api/experimental/media/{media_hash}")
async def media_get(media_hash: str) -> Response:
    """Media blobs are not stored separately (attachments are inline)."""
    message = f"Media not found: {media_hash}"
    raise ApiError(404, BlobNotFoundErrorEncoded(blob_id=media_hash, message=message))


@router.get("/api/experimental/blob")
async def blob_list() -> Response:
    """Stored blobs: none (attachments are inline)."""
    return ok(BlobListResponse(data=[], cursor=BlobListResponseCursor()))


@router.get("/api/experimental/blob/{blob_id}")
@router.patch("/api/experimental/blob/{blob_id}")
@router.delete("/api/experimental/blob/{blob_id}")
@router.get("/api/experimental/blob/{blob_id}/content")
async def blob_get(blob_id: str) -> Response:
    """Blobs are not stored separately (attachments are inline), so none is found."""
    raise ApiError(
        404, BlobNotFoundErrorEncoded(blob_id=blob_id, message=f"Blob not found: {blob_id}")
    )


@router.post("/api/rpc/{rpc_id}/{method}")
async def rpc_call(rpc_id: str, method: str) -> Response:
    """Plugin RPC: no OpenCode plugins run here, so every call fails with ``RpcError``."""
    message = f"No plugin {rpc_id!r} (method {method!r}) on this server"
    raise ApiError(400, RpcErrorEncoded(type="NotFound", message=message))


# --- machines ------------------------------------------------------------------------------

MACHINES_DISABLED = "Machines are not supported by AgentPool (OpenCode's machines flag is off)"


@router.get("/api/experimental/machine")
@router.post("/api/experimental/machine")
@router.get("/api/experimental/machine/link")
@router.delete("/api/experimental/machine/{name}")
@router.post("/api/experimental/machine/{name}/update")
@router.post("/api/experimental/machine/file/ticket")
@router.get("/api/experimental/machine/file/read")
@router.get("/api/experimental/machine/file/list")
async def machines() -> Response:
    """Machines (linking other OpenCode servers): refused like a server with the flag off."""
    raise ApiError(403, ForbiddenErrorEncoded(message=MACHINES_DISABLED))


# --- environment secrets, MCP Apps and scratch locations -----------------------------------

ENV_SECRETS_DISABLED = (
    "Environment secrets are not supported by AgentPool (OpenCode's env_secrets flag is off)"
)
MCP_APPS_DISABLED = "MCP Apps are not enabled"
SCRATCH_LOCATION_DISABLED = (
    "Scratch locations are not supported by AgentPool (OpenCode's no_project flag is off)"
)


@router.get("/api/experimental/secret")
@router.put("/api/experimental/secret")
@router.delete("/api/experimental/secret")
async def env_secrets() -> Response:
    """Environment secrets: refused like a server with the ``env_secrets`` flag off."""
    raise ApiError(403, ForbiddenErrorEncoded(message=ENV_SECRETS_DISABLED))


@router.post("/api/experimental/mcp/{server}/app/resource")
@router.post("/api/experimental/mcp/{server}/app/call")
async def mcp_app(server: str) -> Response:
    """MCP App views (``ui://`` resources, app tool calls): refused like OpenCode without apps."""
    raise ApiError(403, ForbiddenErrorEncoded(message=MCP_APPS_DISABLED))


@router.post("/api/experimental/location/scratch")
async def location_scratch() -> Response:
    """Project-less scratch locations: refused like a server with ``no_project`` off."""
    raise ApiError(403, ForbiddenErrorEncoded(message=SCRATCH_LOCATION_DISABLED))


# --- unsupported mutations -----------------------------------------------------------------

UNSUPPORTED: list[tuple[str, str, str]] = [
    ("GET", "/api/plugin/gui", "plugins"),
    ("POST", "/api/plugin/check", "plugins"),
    ("POST", "/api/plugin/update", "plugins"),
    ("POST", "/api/experimental/blob", "blobs"),
    ("POST", "/api/experimental/generate/text", "generation"),
    ("POST", "/api/experimental/generate", "generation"),
    ("POST", "/api/experimental/generate/image", "image generation"),
    ("POST", "/api/experimental/generate/speech", "speech generation"),
    ("POST", "/api/experimental/generate/transcription", "transcription"),
    ("POST", "/api/experimental/generate/video", "video generation"),
    ("GET", "/api/experimental/generate/video/{video_id}", "video generation"),
    ("POST", "/api/experimental/generate/decisions", "decision generation"),
    ("GET", "/api/experimental/voice/models", "voice"),
    ("POST", "/api/experimental/voice/session", "voice"),
    ("GET", "/api/integration/{integration_id}", "integrations"),
    ("POST", "/api/experimental/integration/wellknown", "integrations"),
    ("POST", "/api/integration/{integration_id}/connect/key", "integrations"),
    ("POST", "/api/integration/{integration_id}/connect/external", "integrations"),
    ("POST", "/api/integration/{integration_id}/connect/oauth", "integrations"),
    ("GET", "/api/integration/{integration_id}/connect/oauth/{attempt_id}", "integrations"),
    ("DELETE", "/api/integration/{integration_id}/connect/oauth/{attempt_id}", "integrations"),
    (
        "POST",
        "/api/integration/{integration_id}/connect/oauth/{attempt_id}/complete",
        "integrations",
    ),
    ("POST", "/api/integration/{integration_id}/connect/command", "integrations"),
    ("GET", "/api/integration/{integration_id}/connect/command/{attempt_id}", "integrations"),
    ("DELETE", "/api/integration/{integration_id}/connect/command/{attempt_id}", "integrations"),
    ("POST", "/api/credential", "credentials"),
    ("PATCH", "/api/credential/{credential_id}", "credentials"),
    ("DELETE", "/api/credential/{credential_id}", "credentials"),
    ("POST", "/api/credential/{credential_id}/activate", "credentials"),
    ("PUT", "/api/experimental/mcp/{server}", "MCP configuration"),
    ("DELETE", "/api/experimental/mcp/{server}", "MCP configuration"),
    ("POST", "/api/experimental/client-mcp/token", "client MCP"),
    ("GET", "/api/experimental/client-mcp", "client MCP"),
    ("GET", "/api/experimental/session/{session_id}/terminal/read", "persistent PTY"),
    ("POST", "/api/experimental/session/{session_id}/terminal", "persistent PTY"),
    ("POST", "/api/experimental/persistent-pty/shutdown", "persistent PTY"),
    ("POST", "/api/experimental/persistent-pty/handoff", "persistent PTY"),
    ("GET", "/api/experimental/persistent-pty/{pty_id}", "persistent PTY"),
    ("PUT", "/api/experimental/persistent-pty/{pty_id}", "persistent PTY"),
    ("DELETE", "/api/experimental/persistent-pty/{pty_id}", "persistent PTY"),
    ("GET", "/api/experimental/persistent-pty/{pty_id}/snapshot", "persistent PTY"),
    ("POST", "/api/experimental/persistent-pty/{pty_id}/connect-token", "persistent PTY"),
    ("GET", "/api/experimental/persistent-pty/{pty_id}/connect", "persistent PTY"),
    ("POST", "/api/experimental/automation", "automations"),
    ("GET", "/api/experimental/automation/{automation_id}", "automations"),
    ("PATCH", "/api/experimental/automation/{automation_id}", "automations"),
    ("DELETE", "/api/experimental/automation/{automation_id}", "automations"),
    ("POST", "/api/experimental/automation/{automation_id}/pause", "automations"),
    ("POST", "/api/experimental/automation/{automation_id}/resume", "automations"),
    ("POST", "/api/experimental/automation/{automation_id}/run", "automations"),
    ("GET", "/api/experimental/session/{session_id}/asset", "session assets"),
    ("POST", "/api/experimental/artifacts", "artifacts"),
    ("GET", "/api/experimental/artifacts/{artifact_id}", "artifacts"),
    ("PATCH", "/api/experimental/artifacts/{artifact_id}", "artifacts"),
    ("DELETE", "/api/experimental/artifacts/{artifact_id}", "artifacts"),
    ("GET", "/api/experimental/artifacts/{artifact_id}/view/{path:path}", "artifacts"),
    ("POST", "/api/websearch", "web search"),
    ("POST", "/api/debug/heap-dump", "heap dumps"),
    ("PUT", "/api/experimental/push/device/{device_id}", "push notifications"),
    ("PATCH", "/api/experimental/push/device/{device_id}", "push notifications"),
    ("DELETE", "/api/experimental/push/device/{device_id}", "push notifications"),
    ("PUT", "/api/experimental/push/device/{device_id}/session/{session_id}", "push notifications"),
    (
        "DELETE",
        "/api/experimental/push/device/{device_id}/session/{session_id}",
        "push notifications",
    ),
    ("PUT", "/api/experimental/push/session/{session_id}", "push notifications"),
    ("DELETE", "/api/experimental/push/session/{session_id}", "push notifications"),
    ("PUT", "/api/experimental/push/settings", "push notifications"),
    ("POST", "/api/experimental/space/write", "spaces"),
    ("POST", "/api/experimental/space/sync", "spaces"),
    ("POST", "/api/experimental/space/subscribe", "spaces"),
    ("POST", "/api/experimental/space/unsubscribe", "spaces"),
    ("POST", "/api/experimental/space/reset", "spaces"),
    ("GET", "/api/experimental/browser/tunnel", "browser tunnel"),
]


def _unsupported_handler(service: str) -> Callable[[], Coroutine[Any, Any, Response]]:
    async def handler() -> Response:
        raise unavailable(service)

    handler.__doc__ = f"{service.capitalize()} are not supported by AgentPool (503)."
    return handler


for _method, _path, _service in UNSUPPORTED:
    router.add_api_route(
        _path,
        _unsupported_handler(_service),
        methods=[_method],
        response_model=None,
        include_in_schema=True,
    )
