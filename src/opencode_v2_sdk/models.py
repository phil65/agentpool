"""OpenCode V2 HTTP API models (generated from opencode v2.6.0, do not edit)."""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from pydantic import Base64Bytes, BaseModel, ConfigDict, Field
from opencode_v2_sdk._strict import CLOSED_EXTRA


type AbsolutePath = str

type AgentColor = str

type AgentID = str

type ProviderID = str


class ModelRef(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: str
    provider_id: ProviderID = Field(alias="providerID")
    variant: str | None = None


class ProviderCompactionSummary(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["summary"] = "summary"


class ProviderCompactionNative(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["native"] = "native"


type ProviderCompaction = Annotated[
    ProviderCompactionSummary | ProviderCompactionNative, Field(discriminator="type")
]

type ProviderCacheTTL = Annotated[
    str, Field(pattern="^[+-]?(?:\\d+(?:\\.\\d+)?|\\.\\d+)(?:[Ee][+-]?\\d+)?(?:ms|s|m|h|d)$")
]


class ProviderCacheWarmingVariant2(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    interval: Literal["auto"] | str | None = None
    duration: str | None = None


type ProviderCacheWarming = bool | ProviderCacheWarmingVariant2


class ProviderCache(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    ttl: ProviderCacheTTL | None = None
    warming: ProviderCacheWarming | None = None


type ProviderTransport = Literal["http", "websocket"]

type ProviderEncoding = Literal["zstd", "gzip", "none"]


class ProviderTls(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    cert: str = Field(description="PEM client certificate, usually `{file:/path/to/client.pem}`")
    key: str = Field(description="PEM private key, usually `{file:/path/to/client.key}`")
    passphrase: str | None = None


class ProviderSettings(BaseModel):
    model_config = ConfigDict(extra="allow", serialize_by_alias=True)

    timeout: int | float | Literal[False] | None = None
    header_timeout: int | float | Literal[False] | None = Field(default=None, alias="headerTimeout")
    chunk_timeout: int | float | Literal[False] | None = Field(default=None, alias="chunkTimeout")
    compaction: ProviderCompaction | None = None
    cache: ProviderCache | None = None
    transport: ProviderTransport | None = None
    encoding: ProviderEncoding | None = None
    tls: ProviderTls | None = None


class ProviderRequest(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    settings: ProviderSettings
    headers: dict[str, str]
    body: dict[str, Any]


class AgentInfoInstructionsVariant2(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    selected: str
    unselected: str


type PermissionEffect = Literal["allow", "deny", "ask"]


class PermissionRule(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    action: str
    resource: str
    effect: PermissionEffect


type PermissionRuleset = list[PermissionRule]


class AgentInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: AgentID
    name: str
    model: ModelRef | None = None
    request: ProviderRequest
    system: str | None = None
    instructions: str | AgentInfoInstructionsVariant2 | None = None
    description: str | None = None
    mode: Literal["subagent", "primary", "all"]
    hidden: bool
    color: AgentColor | None = None
    steps: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None
    permissions: PermissionRuleset


class AgentNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["AgentNotFoundError"] = Field(default="AgentNotFoundError", alias="_tag")
    agent_id: str = Field(alias="agentID")
    message: str


type ArtifactCapability = Literal[
    "static", "spa", "server-code", "sqlite", "kv", "blob", "cron", "durable-objects"
]

type ArtifactID = Annotated[str, Field(pattern="^art_")]

type ArtifactProviderIDEncoded = str

type SessionID = Annotated[str, Field(pattern="^ses")]

type ArtifactVisibility = Literal["local", "private", "public"]


class ArtifactTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float
    updated: float


class ArtifactInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: ArtifactID
    provider: ArtifactProviderIDEncoded
    session_id: SessionID | None = Field(default=None, alias="sessionID")
    title: str
    entry: str
    url: str
    visibility: ArtifactVisibility | None = None
    time: ArtifactTime


class ArtifactContent(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    info: ArtifactInfo
    files: dict[str, str]
    omitted: dict[str, float]
    source: Literal["live", "snapshot"]


class ArtifactCreateInput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    title: str
    files: dict[str, str]
    entry: str | None = None
    provider: str | None = None
    visibility: ArtifactVisibility | None = None
    session_id: SessionID | None = Field(default=None, alias="sessionID")


class ArtifactProvider(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: ArtifactProviderIDEncoded
    name: str
    capabilities: list[ArtifactCapability]
    audiences: list[ArtifactVisibility]
    default_audience: ArtifactVisibility = Field(alias="defaultAudience")
    default: bool


class ArtifactUpdateInput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    title: str | None = None
    files: dict[str, str]
    entry: str | None = None
    session_id: SessionID | None = Field(default=None, alias="sessionID")


class ArtifactNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["ArtifactNotFoundError"] = Field(default="ArtifactNotFoundError", alias="_tag")
    artifact_id: str = Field(alias="artifactID")
    message: str


class AutomationTargetVariant1(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    session: SessionID
    subagent: Any = None
    model: Any = None


class AutomationTargetVariant2(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    subagent: AgentID
    session: Any = None
    model: Annotated[str, Field(pattern="^[^/#]+\\/[^#]+(?:#[^#]+)?$")] | None = Field(
        default=None,
        description='A model written "providerID/modelID", or "providerID/modelID#variant" to include a variant.',
    )


type AutomationTarget = AutomationTargetVariant1 | AutomationTargetVariant2


class AutomationActionPrompt(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["prompt"] = "prompt"
    prompt: str
    to: AutomationTarget


class AutomationActionCode(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["code"] = "code"
    code: str
    args: Any = None


class AutomationActionShell(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["shell"] = "shell"
    command: Annotated[str, Field(min_length=1)]


type AutomationAction = Annotated[
    AutomationActionPrompt | AutomationActionCode | AutomationActionShell,
    Field(discriminator="type"),
]


class AutomationPromptActionInput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["prompt"] = "prompt"
    prompt: Annotated[str, Field(min_length=1)] = Field(
        description="The message the target Session receives, with enough context to act on it without this conversation.",
    )
    to: AutomationTarget | None = None


class AutomationCodeActionInput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["code"] = "code"
    code: Annotated[str, Field(min_length=1)] = Field(
        description='Code Mode JavaScript run on each trigger with no model (32 KB output cap). Call tools statically as tools.<ns>.<tool>(...) or tools["ns-name"].tool(...); each is authorized once at creation to run unattended. A shell command still running at its timeout is stopped and the call throws; it never moves to the background. Receives input = { state, now, runs, args } (also globals): state starts null, now is epoch ms, runs counts earlier runs. Event triggers also receive input.event = { id, timestamp, data }; data follows the event type\'s payloadSchema. Return nothing, or { state?, done?, send? }. JSON state is kept for the next run; done: true stops. lastOutput shows the delivery target and any logs. Return at most one send per run. { send: { prompt } } steers the creating session; { send: { prompt, to: { subagent, model? } } } starts a permitted child that does not report back, where model "providerID/modelID" (or "providerID/modelID#variant") picks the child\'s model. No session IDs. Omit send to stay quiet. A rejected send commits neither state nor done. Example code string: if (runs < 2) return; return { done: true, send: { prompt: "Three checks elapsed. Review the build." } }',
    )
    args: Any = Field(default=None, description="JSON passed to every run as input.args.")


class AutomationShellActionInput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["shell"] = "shell"
    command: Annotated[str, Field(min_length=1)] = Field(
        description="The fixed shell command to run on each trigger without a model."
    )


type AutomationActionInput = Annotated[
    AutomationPromptActionInput | AutomationCodeActionInput | AutomationShellActionInput,
    Field(discriminator="type"),
]
"""What it does: { type: "prompt", prompt, to? } sends a prompt; { type: "code", code, args? } runs Code Mode; { type: "shell", command } runs a fixed shell command."""


class AutomationTriggerAt(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["at"] = "at"
    at: str = Field(
        description='An instant with an offset, a wall-clock time in tz such as "2026-10-27T09:00", or "in 10 minutes".',
    )
    tz: str | None = Field(
        default=None,
        description="IANA time zone. Defaults to the configured timezone, then the server's local zone.",
    )


type AutomationDuration = str
"""A duration such as "90 seconds", "5 minutes" or "2 hours"."""


class AutomationTriggerEvery(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["every"] = "every"
    every: AutomationDuration
    tz: str | None = Field(
        default=None,
        description="IANA time zone. Defaults to the configured timezone, then the server's local zone.",
    )


class AutomationTriggerCron(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["cron"] = "cron"
    cron: str
    tz: str | None = Field(
        default=None,
        description="IANA time zone. Defaults to the configured timezone, then the server's local zone.",
    )


class AutomationTriggerEvent(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["event"] = "event"
    server: Annotated[str, Field(min_length=1)]
    event: Annotated[str, Field(min_length=1)]
    args: dict[str, Any] | None = None


type AutomationTrigger = Annotated[
    AutomationTriggerAt | AutomationTriggerEvery | AutomationTriggerCron | AutomationTriggerEvent,
    Field(discriminator="type"),
]
"""When it runs: { type: "at", at: "in 20 minutes" | "2026-10-27T09:00" }, { type: "every", every: "1 hour" } or { type: "cron", cron: "0 9 * * 1-5" }, each with an optional tz. Or { type: "event", server, event, args? } for a connected MCP server advertising push delivery."""


class AutomationCreatePayload(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID | None = Field(default=None, alias="sessionID")
    directory: str | None = Field(
        default=None,
        description="Where it runs when there is no Session. Defaults to the server user's home folder.",
    )
    name: Annotated[str, Field(min_length=1)] = Field(description="A short label shown in lists.")
    trigger: AutomationTrigger
    action: AutomationActionInput
    expires: str | None = Field(
        default=None,
        description='When it stops for good: an instant, a wall-clock time in tz, or "in 8 hours".',
    )
    timeout: str | None = Field(
        default=None,
        description='Max run duration for code and shell only, like "10 minutes" (no limit if unset).',
    )
    state: Any = Field(
        default=None,
        description="Initial JSON state (`input.state` for code actions). Defaults to `null`.",
    )


type AutomationID = Annotated[str, Field(pattern="^aut_")]

type ProjectID = str

type AutomationTrigger1 = Annotated[
    AutomationTriggerAt | AutomationTriggerEvery | AutomationTriggerCron | AutomationTriggerEvent,
    Field(discriminator="type"),
]

type AutomationStatus = Literal["active", "paused", "done"]

type AutomationOutcome = Literal["fired", "late", "skipped", "disabled", "failed", "expired"]


class AutomationInfoTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float
    updated: float


class AutomationInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: AutomationID
    name: str
    project_id: ProjectID = Field(alias="projectID")
    session_id: SessionID | None = Field(default=None, alias="sessionID")
    directory: str
    trigger: AutomationTrigger1
    tz: str
    action: AutomationAction
    expires: float | None = None
    status: AutomationStatus
    next_due_at: float | None = Field(default=None, alias="nextDueAt")
    run_count: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(alias="runCount")
    last_run_at: float | None = Field(default=None, alias="lastRunAt")
    last_outcome: AutomationOutcome | None = Field(default=None, alias="lastOutcome")
    last_output: str | None = Field(default=None, alias="lastOutput")
    timeout: AutomationDuration | None = None
    running: bool | None = None
    state: Any = None
    time: AutomationInfoTime


class AutomationUpdatePayload(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    name: Annotated[str, Field(min_length=1)] | None = Field(
        default=None, description="A short label shown in lists."
    )
    trigger: AutomationTrigger | None = None
    action: AutomationActionInput | None = None
    expires: str | Literal[False] | None = Field(
        default=None,
        description='When it stops for good: an instant, a wall-clock time in tz, "in 8 hours", or false to remove.',
    )
    timeout: str | Literal[False] | None = Field(
        default=None,
        description='Max run duration for code and shell only, like "10 minutes", or false to remove.',
    )
    state: Any = None


class AutomationNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["AutomationNotFoundError"] = Field(default="AutomationNotFoundError", alias="_tag")
    automation_id: str = Field(alias="automationID")
    message: str


type BlobID = Annotated[str, Field(pattern="^blob_[0-9a-f]{12}[0-9A-Za-z]{14}$")]
"""A stored blob, such as a generated video or an uploaded image"""

type BlobMetadata = dict[str, Any]


class BlobAudioTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float
    updated: float


class BlobAudio(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    type: Literal["audio"] = "audio"
    id: BlobID
    session_id: SessionID | None = Field(
        default=None,
        alias="sessionID",
        description="The session the blob was made in. A label only: deleting the session keeps the blob.",
    )
    mime: str
    bytes: float
    name: str | None = None
    metadata: BlobMetadata | None = None
    time: BlobAudioTime
    duration_ms: float | None = Field(
        default=None,
        alias="durationMs",
        description="Length in milliseconds, read from the bytes when stored. Missing when the headers don't say.",
    )


class BlobFileTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float
    updated: float


class BlobFile(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    type: Literal["file"] = "file"
    id: BlobID
    session_id: SessionID | None = Field(
        default=None,
        alias="sessionID",
        description="The session the blob was made in. A label only: deleting the session keeps the blob.",
    )
    mime: str
    bytes: float
    name: str | None = None
    metadata: BlobMetadata | None = None
    time: BlobFileTime


class BlobImageTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float
    updated: float


class BlobSize(BaseModel):
    """Display size in pixels, rotation applied, read from the bytes when stored"""

    model_config = ConfigDict(extra=CLOSED_EXTRA)

    width: float
    height: float


class BlobImage(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    type: Literal["image"] = "image"
    id: BlobID
    session_id: SessionID | None = Field(
        default=None,
        alias="sessionID",
        description="The session the blob was made in. A label only: deleting the session keeps the blob.",
    )
    mime: str
    bytes: float
    name: str | None = None
    metadata: BlobMetadata | None = None
    time: BlobImageTime
    size: BlobSize | None = Field(default=None, description="Missing when the headers don't say.")


class BlobVideoTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float
    updated: float


class BlobVideo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    type: Literal["video"] = "video"
    id: BlobID
    session_id: SessionID | None = Field(
        default=None,
        alias="sessionID",
        description="The session the blob was made in. A label only: deleting the session keeps the blob.",
    )
    mime: str
    bytes: float
    name: str | None = None
    metadata: BlobMetadata | None = None
    time: BlobVideoTime
    size: BlobSize | None = Field(default=None, description="Missing when the headers don't say.")
    duration_ms: float | None = Field(
        default=None,
        alias="durationMs",
        description="Length in milliseconds, read from the bytes when stored. Missing when the headers don't say.",
    )


type BlobInfo = Annotated[BlobImage | BlobVideo | BlobAudio | BlobFile, Field(discriminator="type")]

type BlobListCursor = str
"""Opaque pagination cursor returned as cursor.previous or cursor.next in the previous response."""


class BlobListResponseCursor(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    previous: BlobListCursor | None = None
    next: BlobListCursor | None = None


class BlobListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: list[BlobInfo]
    cursor: BlobListResponseCursor


class BlobUpdatePayload(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    name: str | None = None
    metadata: BlobMetadata | None = Field(
        default=None, description="Replaces the blob's metadata. At most 100 KB as JSON."
    )


class BlobNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["BlobNotFoundError"] = Field(default="BlobNotFoundError", alias="_tag")
    blob_id: str = Field(alias="blobID")
    message: str


class CommandInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    name: str
    description: str | None = None


class CommandExecutionErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["CommandExecutionError"] = Field(default="CommandExecutionError", alias="_tag")
    command: str
    message: str


class CommandNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["CommandNotFoundError"] = Field(default="CommandNotFoundError", alias="_tag")
    command: str
    message: str


type ConfigModelShort = Annotated[str, Field(pattern="^[^/#]+\\/[^#]+(?:#[^#]+)?$")]


class ConfigAgentEncodedModelVariant2(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    provider_id: Annotated[str, Field(pattern="^[^/#]+$")] = Field(alias="providerID")
    model: Annotated[str, Field(pattern="^[^#]+$")]
    variant: Annotated[str, Field(pattern="^[^#]+$")] | None = None


class ConfigAgentEncodedRequest(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    headers: dict[str, str] | None = None
    body: dict[str, Any] | None = None


class ConfigAgentEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    model: ConfigModelShort | ConfigAgentEncodedModelVariant2 | None = None
    request: ConfigAgentEncodedRequest | None = None
    system: str | None = None
    description: str | None = None
    mode: Literal["subagent", "primary", "all"] | None = None
    hidden: bool | None = None
    color: Annotated[str, Field(pattern="^#[0-9a-fA-F]{6}$")] | None = None
    steps: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None
    disabled: bool | None = None
    permissions: PermissionRuleset | None = None


class ConfigCommandEncodedModelVariant2(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    provider_id: Annotated[str, Field(pattern="^[^/#]+$")] = Field(alias="providerID")
    model: Annotated[str, Field(pattern="^[^#]+$")]
    variant: Annotated[str, Field(pattern="^[^#]+$")] | None = None


class ConfigCommandEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    template: str
    description: str | None = None
    agent: str | None = None
    model: ConfigModelShort | ConfigCommandEncodedModelVariant2 | None = None
    subagent: bool | None = None
    subtask: bool | None = Field(default=None, description="Deprecated alias for subagent.")


type ConfigCompactionPercent = Annotated[str, Field(pattern="^([1-9]\\d?(\\.\\d+)?)%$")]


class ConfigDirectoryEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["directory"] = "directory"
    path: AbsolutePath


class ConfigInfoEncodedModelVariant2(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    provider_id: Annotated[str, Field(pattern="^[^/#]+$")] = Field(alias="providerID")
    model: Annotated[str, Field(pattern="^[^#]+$")]
    variant: Annotated[str, Field(pattern="^[^#]+$")] | None = None


class ConfigInfoEncodedEnterprise(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    url: str | None = None


class ConfigInfoEncodedPoliciesItem(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    action: Literal[
        "provider.use",
        "tool.use",
        "experimental.tool.auto",
        "experimental.permission.save",
        "experimental.server.pair",
        "integration.connect",
        "integration.use",
        "mcp.use",
        "skill.use",
        "plugin.use",
        "websearch.use",
    ]
    resource: str
    effect: Literal["allow", "deny"]


class ConfigInfoEncodedWatcher(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    ignore: list[str] | None = None


class ConfigFormatterEntryEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    disabled: bool | None = None
    command: list[str] | None = None
    environment: dict[str, str] | None = None
    extensions: list[str] | None = None


class ConfigInfoEncodedLspVariant2ValueVariant1(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    disabled: Literal[True] = True


class ConfigLSPServerEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    command: list[str]
    extensions: list[str] | None = None
    disabled: bool | None = None
    env: dict[str, str] | None = None
    initialization: dict[str, Any] | None = None


class ConfigInfoEncodedMediaImage(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    auto_resize: bool | None = None
    max_width: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None
    max_height: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None
    max_base64_bytes: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None


class ConfigInfoEncodedMedia(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    image: ConfigInfoEncodedMediaImage | None = None


class ConfigInfoEncodedToolOutput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    max_lines: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None
    max_bytes: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None


class ConfigInfoEncodedMcpTimeout(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    startup: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None
    catalog: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None
    execution: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None


class McpLocalConfigEncodedTimeout(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    startup: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None
    catalog: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None
    execution: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None


type McpProtocol = Literal["legacy", "auto", "2026-07-28"]
"""MCP protocol negotiation. "auto" (default) probes for the 2026-07-28 revision and falls back to legacy when the server does not support it. "legacy" opens with the initialize handshake and speaks protocol revisions up to 2025-11-25. "2026-07-28" requires that revision and fails otherwise."""


class McpLocalConfigEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["local"] = "local"
    command: list[str]
    cwd: str | None = None
    environment: dict[str, str] | None = None
    disabled: bool | None = None
    codemode: bool | None = None
    timeout: McpLocalConfigEncodedTimeout | None = None
    protocol: McpProtocol | None = None
    pool: bool | None = None


class McpOAuthConfigEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    client_id: str | None = None
    client_secret: str | None = None
    scope: str | None = None
    callback_port: Annotated[int, Field(ge=1, le=65535)] | None = None
    redirect_uri: str | None = None
    auth_server_metadata_url: str | None = None


class McpRemoteConfigEncodedTimeout(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    startup: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None
    catalog: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None
    execution: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None


class McpRemoteConfigEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["remote"] = "remote"
    url: str
    headers: dict[str, str] | None = None
    oauth: McpOAuthConfigEncoded | Literal[False] | None = None
    identity: str | None = None
    disabled: bool | None = None
    codemode: bool | None = None
    timeout: McpRemoteConfigEncodedTimeout | None = None
    protocol: McpProtocol | None = None
    pool: bool | None = None


class ConfigInfoEncodedMcp(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    timeout: ConfigInfoEncodedMcpTimeout | None = None
    servers: (
        dict[
            str,
            Annotated[McpLocalConfigEncoded | McpRemoteConfigEncoded, Field(discriminator="type")],
        ]
        | None
    ) = None


class ConfigInfoEncodedCompactionKeep(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    tokens: Annotated[int, Field(ge=0, le=9007199254740991)] | None = None


class ConfigInfoEncodedCompaction(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    auto: bool | None = None
    background: bool | None = None
    keep: ConfigInfoEncodedCompactionKeep | None = None
    buffer: ConfigCompactionPercent | Annotated[int, Field(ge=0, le=9007199254740991)] | None = None


class ConfigReferenceGitEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    repository: str
    branch: str | None = None
    description: str | None = None
    hidden: bool | None = None


class ConfigReferenceLocalEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    path: str
    description: str | None = None
    hidden: bool | None = None


type WebSearchID = str


class ConfigWebSearchInfoEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    provider: Literal["random"] | WebSearchID


class ConfigPluginEntryEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    package: str
    options: dict[str, Any] | None = None


class ConfigWorktree(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    directory: str


class ConfigWarmingEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    prompt: str | None = None
    interval: Literal["auto"] | str | None = None
    duration: str | None = None


type ModelReasoningField = Literal["reasoning", "reasoning_content", "reasoning_text"] | str

type ModelMaxTokensField = Literal["max_completion_tokens", "max_tokens"]

type ModelCacheFormat = Literal["anthropic", "alibaba"]

type ModelMediaInput = Literal["assets", "state", "root"]


class ProviderCompatibility(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    reasoning_field: ModelReasoningField | None = Field(default=None, alias="reasoningField")
    require_reasoning: bool | None = Field(default=None, alias="requireReasoning")
    max_tokens_field: ModelMaxTokensField | None = Field(default=None, alias="maxTokensField")
    require_finish_reason: bool | None = Field(default=None, alias="requireFinishReason")
    require_assistant_after_tool: bool | None = Field(
        default=None, alias="requireAssistantAfterTool"
    )
    supports_prompt_cache_key: bool | None = Field(default=None, alias="supportsPromptCacheKey")
    stream_usage: bool | None = Field(default=None, alias="streamUsage")
    cache_format: ModelCacheFormat | None = Field(default=None, alias="cacheFormat")
    require_signature: bool | None = Field(default=None, alias="requireSignature")
    media_input: ModelMediaInput | None = Field(default=None, alias="mediaInput")


class ConfigProviderSettings(BaseModel):
    model_config = ConfigDict(extra="allow", serialize_by_alias=True)

    timeout: int | float | Literal[False] | None = None
    header_timeout: int | float | Literal[False] | None = Field(default=None, alias="headerTimeout")
    chunk_timeout: int | float | Literal[False] | None = Field(default=None, alias="chunkTimeout")
    compaction: ProviderCompaction | None = None
    cache: ProviderCache | None = None
    transport: ProviderTransport | None = None
    encoding: ProviderEncoding | None = None
    tls: ProviderTls | None = None


type ConfigProviderDiscoveryFormat = Literal["openai", "openrouter", "litellm"]
"""How to read the gateway's model list: `openai` reads model IDs, `openrouter` also limits, modalities, tool and reasoning support and prices, `litellm` reads LiteLLM's `/v1/model/info`."""


class ConfigProviderEncodedDiscovery(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    format: ConfigProviderDiscoveryFormat
    path: Annotated[str, Field(pattern=re.compile("^\\/(?![/\\\\])[^\\\\\\s]*$"))] | None = Field(
        default=None,
        description="The model list's URL path on the host of `settings.baseURL`, such as `/v1/models`. It isn't appended to the base URL's path. Defaults to the base URL's path plus `/models`, or for `litellm` that path without a trailing `/v1` plus `/v1/model/info`.",
    )


type ModelType = (
    Literal[
        "chat", "decision", "image", "video", "realtime", "embedding", "transcription", "speech"
    ]
    | str
)


class ModelCompatibility(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    reasoning_field: ModelReasoningField | None = Field(default=None, alias="reasoningField")
    require_reasoning: bool | None = Field(default=None, alias="requireReasoning")
    max_tokens_field: ModelMaxTokensField | None = Field(default=None, alias="maxTokensField")
    require_finish_reason: bool | None = Field(default=None, alias="requireFinishReason")
    require_assistant_after_tool: bool | None = Field(
        default=None, alias="requireAssistantAfterTool"
    )
    supports_prompt_cache_key: bool | None = Field(default=None, alias="supportsPromptCacheKey")
    stream_usage: bool | None = Field(default=None, alias="streamUsage")
    cache_format: ModelCacheFormat | None = Field(default=None, alias="cacheFormat")
    require_signature: bool | None = Field(default=None, alias="requireSignature")
    supports_thinking_block_binding: bool | None = Field(
        default=None, alias="supportsThinkingBlockBinding"
    )
    supports_effort_updates: bool | None = Field(default=None, alias="supportsEffortUpdates")
    supports_system_updates: bool | None = Field(default=None, alias="supportsSystemUpdates")
    media_input: ModelMediaInput | None = Field(default=None, alias="mediaInput")


type ModelRealtimeAuth = Literal["ephemeral", "none", "direct"]


class ModelRealtime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    protocol: str
    transports: list[Literal["webrtc", "websocket"]] | None = None
    auth: ModelRealtimeAuth | None = None


class ConfigModelSettings(BaseModel):
    model_config = ConfigDict(extra="allow")

    compaction: ProviderCompaction | None = None
    cache: ProviderCache | None = None
    encoding: ProviderEncoding | None = None


type ToolFreeformFormat = Literal["text", "regex", "lark"]


class ConfigModelReasoningVariant1(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    supported: Literal[False] = False


class ConfigModelReasoningVariant2Budget(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    min: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)] | None = None
    max: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)] | None = None


class ConfigModelReasoningVariant2(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    supported: Literal[True] = True
    toggle: bool | None = None
    effort: list[str] | None = None
    budget: ConfigModelReasoningVariant2Budget | None = None


type ConfigModelReasoning = ConfigModelReasoningVariant1 | ConfigModelReasoningVariant2


class ConfigModelCapabilities(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    tools: bool | None = None
    freeform: list[ToolFreeformFormat] | None = None
    input: list[str] | None = None
    output: list[str] | None = None
    temperature: bool | None = None
    reasoning: ConfigModelReasoning | None = None


class ConfigModelVariantSettings(BaseModel):
    model_config = ConfigDict(extra="allow")

    compaction: ProviderCompaction | None = None
    encoding: ProviderEncoding | None = None


class ConfigModelEncodedVariantsItem(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: str
    settings: ConfigModelVariantSettings | None = None
    headers: dict[str, str] | None = None
    body: dict[str, Any] | None = None


class ConfigModelCostEncodedTier(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["context"] = "context"
    size: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)]


type MoneyUSDPerMillionTokens = float


class ConfigModelCostEncodedCache(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    read: MoneyUSDPerMillionTokens | None = None
    write: MoneyUSDPerMillionTokens | None = None


class ConfigModelCostEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    tier: ConfigModelCostEncodedTier | None = None
    input: MoneyUSDPerMillionTokens
    output: MoneyUSDPerMillionTokens
    cache: ConfigModelCostEncodedCache | None = None


class ConfigModelEncodedLimit(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    context: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)] | None = None
    input: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)] | None = None
    output: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)] | None = None


class ConfigModelEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    model_id: str | None = Field(default=None, alias="modelID")
    type: ModelType | None = None
    family: str | None = None
    name: str | None = None
    release_date: Annotated[str, Field(pattern="^\\d{4}-\\d{2}(-\\d{2})?$")] | None = Field(
        default=None, alias="releaseDate", description="Release date as YYYY-MM-DD or YYYY-MM"
    )
    compatibility: ModelCompatibility | None = None
    package: str | None = None
    realtime: ModelRealtime | None = None
    settings: ConfigModelSettings | None = None
    headers: dict[str, str] | None = None
    body: dict[str, Any] | None = None
    capabilities: ConfigModelCapabilities | None = None
    variants: list[ConfigModelEncodedVariantsItem] | None = None
    cost: ConfigModelCostEncoded | list[ConfigModelCostEncoded] | None = None
    disabled: bool | None = None
    limit: ConfigModelEncodedLimit | None = None


class ConfigProviderEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    canonical: ProviderID | None = None
    name: str | None = None
    env: list[str] | None = None
    package: str | None = None
    compatibility: ProviderCompatibility | None = None
    settings: ConfigProviderSettings | None = None
    headers: dict[str, str] | None = None
    body: dict[str, Any] | None = None
    identity: str | None = None
    discovery: ConfigProviderEncodedDiscovery | None = None
    models: dict[str, ConfigModelEncoded] | None = None


type ConfigIdentityToken = Literal["access", "id"]
"""Which token to send: "access" (default), the access token, or "id", the OpenID Connect ID token, for gateways that validate ID tokens."""


class ConfigIdentityOidcEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["oidc"] = "oidc"
    name: str = Field(
        description='Name of the sign-in, such as Acme SSO. Providers offer it as "Sign in with <name>" in /connect.',
    )
    issuer: str = Field(
        description="OpenID Connect issuer URL. Its endpoints are discovered from /.well-known/openid-configuration.",
    )
    client_id: str = Field(description="Client ID registered with the identity provider.")
    client_secret: str | None = None
    scope: str | None = None
    token: ConfigIdentityToken | None = None
    callback_port: Annotated[int, Field(ge=1, le=65535)] | None = None
    redirect_uri: str | None = None


class ConfigIdentityCommandEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["command"] = "command"
    name: str = Field(description="Name shown in messages, such as Acme SSO.")
    command: list[str] = Field(
        description='Program and arguments that print a token: either the bare token, or JSON with "token" and an optional "expires_at" (ISO 8601 or Unix seconds). Runs on the machine running the opencode server.',
    )


class ConfigInfoEncodedExperimentalVideoGenerateVariant2ModelVariant2(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    provider_id: Annotated[str, Field(pattern="^[^/#]+$")] = Field(alias="providerID")
    model: Annotated[str, Field(pattern="^[^#]+$")]
    variant: Annotated[str, Field(pattern="^[^#]+$")] | None = None


class ConfigInfoEncodedExperimentalVideoGenerateVariant2(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    model: (
        ConfigModelShort | ConfigInfoEncodedExperimentalVideoGenerateVariant2ModelVariant2 | None
    ) = None
    duration: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None


class ConfigInfoEncodedExperimentalImageGenerateVariant2ModelVariant2(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    provider_id: Annotated[str, Field(pattern="^[^/#]+$")] = Field(alias="providerID")
    model: Annotated[str, Field(pattern="^[^#]+$")]
    variant: Annotated[str, Field(pattern="^[^#]+$")] | None = None


class ConfigInfoEncodedExperimentalImageGenerateVariant2(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    model: (
        ConfigModelShort | ConfigInfoEncodedExperimentalImageGenerateVariant2ModelVariant2 | None
    ) = None


class ConfigInfoEncodedExperimentalPoliciesItem(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    action: Literal[
        "provider.use",
        "tool.use",
        "experimental.tool.auto",
        "experimental.permission.save",
        "experimental.server.pair",
        "integration.connect",
        "integration.use",
        "mcp.use",
        "skill.use",
        "plugin.use",
        "websearch.use",
    ]
    resource: str
    effect: Literal["allow", "deny"]


class ConfigInfoEncodedExperimental(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    portable_shell_scanner: bool | None = None
    codemode_vm: bool | None = None
    session_tools: bool | None = None
    all_flags: bool | None = None
    todo: bool | None = None
    media_blob: bool | None = None
    session_asset: bool | None = None
    artifacts: bool | None = None
    console_watches: bool | None = None
    model_promotions: bool | None = None
    model_speeds: bool | None = None
    full_codemode: bool | None = None
    codemode_wait: bool | None = None
    subagent_join: bool | None = None
    codemode_repl: bool | None = None
    codemode_shell_timeout: bool | None = None
    codemode_agents: bool | None = None
    machines: bool | None = None
    home_memory: bool | None = None
    project_overlay: bool | None = None
    opencode_api: bool | None = None
    idle_compaction: bool | None = None
    compaction_jobs: bool | None = None
    sqlite_fts: bool | None = None
    portkey: bool | None = None
    bifrost: bool | None = None
    identity_status: bool | None = None
    browser_stream_tunnel: bool | None = None
    rich_media: bool | None = None
    mcp_apps: bool | None = None
    no_project: bool | None = None
    sidebar_multi_select: bool | None = None
    env_secrets: bool | None = None
    video_generate: bool | ConfigInfoEncodedExperimentalVideoGenerateVariant2 | None = None
    part_rows: bool | None = None
    image_generate: bool | ConfigInfoEncodedExperimentalImageGenerateVariant2 | None = None
    subagent_depth: Annotated[int, Field(ge=0, le=9007199254740991)] | None = None
    location_idle_timeout: str | Literal[False] | None = None
    machine_relays: list[str] | Literal[False] | None = None
    policies: list[ConfigInfoEncodedExperimentalPoliciesItem] | None = None


class ConfigInfoEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    schema_: str | None = Field(default=None, alias="$schema")
    shell: str | None = None
    model: ConfigModelShort | ConfigInfoEncodedModelVariant2 | None = None
    default_agent: str | None = None
    update: Literal["disable", "notify", "auto"] | None = None
    share: Literal["manual", "auto", "disabled"] | None = None
    enterprise: ConfigInfoEncodedEnterprise | None = None
    username: str | None = None
    timezone: str | None = None
    automations: bool | None = None
    permissions: PermissionRuleset | None = None
    policies: list[ConfigInfoEncodedPoliciesItem] | None = None
    agents: dict[str, ConfigAgentEncoded] | None = None
    snapshots: bool | None = None
    watcher: ConfigInfoEncodedWatcher | None = None
    formatter: bool | dict[str, ConfigFormatterEntryEncoded] | None = None
    lsp: (
        bool | dict[str, ConfigInfoEncodedLspVariant2ValueVariant1 | ConfigLSPServerEncoded] | None
    ) = None
    media: ConfigInfoEncodedMedia | None = None
    tool_output: ConfigInfoEncodedToolOutput | None = None
    mcp: ConfigInfoEncodedMcp | None = None
    compaction: ConfigInfoEncodedCompaction | None = None
    skills: list[str] | None = None
    commands: dict[str, ConfigCommandEncoded] | None = None
    instructions: list[str] | None = None
    references: dict[str, str | ConfigReferenceGitEncoded | ConfigReferenceLocalEncoded] | None = (
        None
    )
    websearch: ConfigWebSearchInfoEncoded | Literal[False] | None = None
    plugins: list[str | ConfigPluginEntryEncoded] | None = None
    worktree: ConfigWorktree | None = None
    warming: bool | ConfigWarmingEncoded | None = None
    providers: dict[str, ConfigProviderEncoded] | None = None
    identities: (
        dict[
            str,
            Annotated[
                ConfigIdentityOidcEncoded | ConfigIdentityCommandEncoded,
                Field(discriminator="type"),
            ],
        ]
        | None
    ) = None
    experimental: ConfigInfoEncodedExperimental | None = None


class ConfigDocumentEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["document"] = "document"
    path: AbsolutePath | None = None
    info: ConfigInfoEncoded


type ConfigEntry = Annotated[
    ConfigDocumentEncoded | ConfigDirectoryEncoded, Field(discriminator="type")
]


class ConfigPatchAgentsValue(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    model: ConfigModelShort | None = None


class ConfigPatchExperimental(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    mcp_apps: bool | None = None
    env_secrets: bool | None = None


class ConfigPatch(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    shell: str | None = None
    agents: dict[str, ConfigPatchAgentsValue] | None = None
    experimental: ConfigPatchExperimental | None = None


class ConfigShellOption(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    path: str
    name: str
    acceptable: bool


class ConflictErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["ConflictError"] = Field(default="ConflictError", alias="_tag")
    message: str
    resource: str | None = None


type CredentialID = str


class ConnectionStatus(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["needs_auth"] = "needs_auth"
    message: str
    url: str | None = None


class ConnectionCredentialInfoExperimental(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    identity: str | None = None


class ConnectionCredentialInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["credential"] = "credential"
    id: CredentialID
    label: str
    method: Literal["key", "oauth", "external"]
    status: ConnectionStatus | None = None
    experimental: ConnectionCredentialInfoExperimental | None = None


class ConnectionEnvInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["env"] = "env"
    name: str
    status: ConnectionStatus | None = None


type ConnectionInfo = Annotated[
    ConnectionCredentialInfo | ConnectionEnvInfo, Field(discriminator="type")
]

type IntegrationID = str

type IntegrationMethodID = str


class CredentialOAuth(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    type: Literal["oauth"] = "oauth"
    method_id: IntegrationMethodID = Field(alias="methodID")
    refresh: str
    access: str
    expires: Annotated[int, Field(ge=0, le=9007199254740991)]
    metadata: dict[str, Any] | None = None


class CredentialKey(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["key"] = "key"
    key: str
    metadata: dict[str, Any] | None = None


class CredentialExternal(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    type: Literal["external"] = "external"
    method_id: IntegrationMethodID = Field(alias="methodID")
    metadata: dict[str, Any] | None = None


type CredentialValue = Annotated[
    CredentialOAuth | CredentialKey | CredentialExternal, Field(discriminator="type")
]


class CredentialCreateInput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: CredentialID | None = None
    integration_id: IntegrationID = Field(alias="integrationID")
    label: str | None = None
    value: CredentialValue
    activate: bool | None = None


class CredentialEntry(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: CredentialID
    integration_id: IntegrationID = Field(alias="integrationID")
    label: str
    active: bool
    value: CredentialValue


type EnvSecretID = Annotated[str, Field(pattern="^sec_")]

type EnvSecretName = Annotated[str, Field(min_length=1, max_length=128)]
"""POSIX-style uppercase environment variable name (e.g. ELEVENLABS_API_KEY)."""

type EnvSecretScope = Literal["global", "project"]


class EnvSecretSetInput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    name: EnvSecretName
    value: Annotated[str, Field(min_length=1, max_length=65536)]
    scope: EnvSecretScope
    project_id: ProjectID | None = Field(default=None, alias="projectID")


class EnvSecretSummary(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: EnvSecretID
    name: EnvSecretName
    scope: EnvSecretScope
    project_id: ProjectID | None = Field(default=None, alias="projectID")
    time_created: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(alias="timeCreated")
    time_updated: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(alias="timeUpdated")


type EventID = Annotated[str, Field(pattern="^evt_")]

type EventSeq = Annotated[int, Field(ge=0, le=9007199254740991)]

type EventVersionEncodedC3ea984aceae = Literal[2]

type EventVersionEncodedC77c5abcb68d = Literal[1]


class EventLogSynced(BaseModel):
    """Marker emitted once when a log read reaches its captured watermark. The reader holds every event committed at or below seq."""

    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    type: Literal["log.synced"] = "log.synced"
    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq | None = None


class FileDiffInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    file: str
    patch: str
    additions: Annotated[int, Field(ge=0, le=9007199254740991)]
    deletions: Annotated[int, Field(ge=0, le=9007199254740991)]
    status: Literal["added", "deleted", "modified"]
    more: Literal[True] | None = None


class FileNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["FileNotFoundError"] = Field(default="FileNotFoundError", alias="_tag")
    path: str
    message: str


type RelativePath = str


class FileSystemEntry(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    path: RelativePath
    type: Literal["file", "directory"]


class FileSystemWrite(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    path: AbsolutePath


class ForbiddenErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["ForbiddenError"] = Field(default="ForbiddenError", alias="_tag")
    message: str


type FormValue = str | float | Literal["Infinity", "-Infinity", "NaN"] | bool | list[str]

type FormAnswer = dict[str, FormValue]

type FormValue1 = str | float | Literal["NaN", "Infinity", "-Infinity"] | bool | list[str]

type FormAnswer1 = dict[str, FormValue1]


class FormWhen(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    key: str
    op: Literal["eq", "neq"]
    value: str | float | Literal["Infinity", "-Infinity", "NaN"] | bool


class FormBooleanField(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    key: str
    title: str | None = None
    description: str | None = None
    required: bool | None = None
    hidden: bool | None = None
    when: list[FormWhen] | None = None
    type: Literal["boolean"] = "boolean"
    default: bool | None = None


class FormWhen1(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    key: str
    op: Literal["eq", "neq"]
    value: str | float | Literal["NaN", "Infinity", "-Infinity"] | bool


class FormBooleanField1(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    key: str
    title: str | None = None
    description: str | None = None
    required: bool | None = None
    hidden: bool | None = None
    when: list[FormWhen1] | None = None
    type: Literal["boolean"] = "boolean"
    default: bool | None = None


type FormID = Annotated[str, Field(pattern="^frm_")]

type FormMetadata = dict[str, Any]


class FormOption(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    value: str
    label: str
    description: str | None = None


class FormStringField(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    key: str
    title: str | None = None
    description: str | None = None
    required: bool | None = None
    hidden: bool | None = None
    when: list[FormWhen] | None = None
    type: Literal["string"] = "string"
    format: Literal["email", "uri", "date", "date-time"] | None = None
    min_length: Annotated[int, Field(ge=0, le=9007199254740991)] | None = Field(
        default=None, alias="minLength"
    )
    max_length: Annotated[int, Field(ge=0, le=9007199254740991)] | None = Field(
        default=None, alias="maxLength"
    )
    pattern: str | None = None
    placeholder: str | None = None
    default: str | None = None
    options: list[FormOption] | None = None
    custom: bool | None = None


class FormNumberField(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    key: str
    title: str | None = None
    description: str | None = None
    required: bool | None = None
    hidden: bool | None = None
    when: list[FormWhen] | None = None
    type: Literal["number"] = "number"
    minimum: float | Literal["Infinity", "-Infinity", "NaN"] | None = None
    maximum: float | Literal["Infinity", "-Infinity", "NaN"] | None = None
    default: float | Literal["Infinity", "-Infinity", "NaN"] | None = None


class FormIntegerField(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    key: str
    title: str | None = None
    description: str | None = None
    required: bool | None = None
    hidden: bool | None = None
    when: list[FormWhen] | None = None
    type: Literal["integer"] = "integer"
    minimum: float | Literal["Infinity", "-Infinity", "NaN"] | None = None
    maximum: float | Literal["Infinity", "-Infinity", "NaN"] | None = None
    default: float | Literal["Infinity", "-Infinity", "NaN"] | None = None


class FormMultiselectField(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    key: str
    title: str | None = None
    description: str | None = None
    required: bool | None = None
    hidden: bool | None = None
    when: list[FormWhen] | None = None
    type: Literal["multiselect"] = "multiselect"
    options: list[FormOption]
    min_items: Annotated[int, Field(ge=0, le=9007199254740991)] | None = Field(
        default=None, alias="minItems"
    )
    max_items: Annotated[int, Field(ge=0, le=9007199254740991)] | None = Field(
        default=None, alias="maxItems"
    )
    custom: bool | None = None
    default: list[str] | None = None


class FormExternalField(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    key: str
    type: Literal["external"] = "external"
    url: str
    title: str | None = None
    description: str | None = None


type FormField = Annotated[
    FormStringField
    | FormNumberField
    | FormIntegerField
    | FormBooleanField
    | FormMultiselectField
    | FormExternalField,
    Field(discriminator="type"),
]

type FormFields = Annotated[list[FormField], Field(min_length=1)]


class FormCreatePayload(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: FormID | None = None
    title: str
    metadata: FormMetadata | None = None
    fields: FormFields


class FormStatePending(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["pending"] = "pending"


class FormStateAnswered(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["answered"] = "answered"
    answer: FormAnswer


class FormStateCancelled(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["cancelled"] = "cancelled"
    message: str | None = None


type FormState = Annotated[
    FormStatePending | FormStateAnswered | FormStateCancelled, Field(discriminator="status")
]


class FormDetail(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: FormID
    session_id: str = Field(alias="sessionID")
    title: str
    metadata: FormMetadata | None = None
    fields: FormFields
    state: FormState


class FormStringField1(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    key: str
    title: str | None = None
    description: str | None = None
    required: bool | None = None
    hidden: bool | None = None
    when: list[FormWhen1] | None = None
    type: Literal["string"] = "string"
    format: Literal["email", "uri", "date", "date-time"] | None = None
    min_length: Annotated[int, Field(ge=0, le=9007199254740991)] | None = Field(
        default=None, alias="minLength"
    )
    max_length: Annotated[int, Field(ge=0, le=9007199254740991)] | None = Field(
        default=None, alias="maxLength"
    )
    pattern: str | None = None
    placeholder: str | None = None
    default: str | None = None
    options: list[FormOption] | None = None
    custom: bool | None = None


class FormNumberField1(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    key: str
    title: str | None = None
    description: str | None = None
    required: bool | None = None
    hidden: bool | None = None
    when: list[FormWhen1] | None = None
    type: Literal["number"] = "number"
    minimum: float | Literal["NaN", "Infinity", "-Infinity"] | None = None
    maximum: float | Literal["NaN", "Infinity", "-Infinity"] | None = None
    default: float | Literal["NaN", "Infinity", "-Infinity"] | None = None


class FormIntegerField1(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    key: str
    title: str | None = None
    description: str | None = None
    required: bool | None = None
    hidden: bool | None = None
    when: list[FormWhen1] | None = None
    type: Literal["integer"] = "integer"
    minimum: float | Literal["NaN", "Infinity", "-Infinity"] | None = None
    maximum: float | Literal["NaN", "Infinity", "-Infinity"] | None = None
    default: float | Literal["NaN", "Infinity", "-Infinity"] | None = None


class FormMultiselectField1(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    key: str
    title: str | None = None
    description: str | None = None
    required: bool | None = None
    hidden: bool | None = None
    when: list[FormWhen1] | None = None
    type: Literal["multiselect"] = "multiselect"
    options: list[FormOption]
    min_items: Annotated[int, Field(ge=0, le=9007199254740991)] | None = Field(
        default=None, alias="minItems"
    )
    max_items: Annotated[int, Field(ge=0, le=9007199254740991)] | None = Field(
        default=None, alias="maxItems"
    )
    custom: bool | None = None
    default: list[str] | None = None


type FormField1 = Annotated[
    FormStringField1
    | FormNumberField1
    | FormIntegerField1
    | FormBooleanField1
    | FormMultiselectField1
    | FormExternalField,
    Field(discriminator="type"),
]

type FormFields1 = Annotated[list[FormField1], Field(min_length=1)]


class FormInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: FormID
    session_id: str = Field(alias="sessionID")
    title: str
    metadata: FormMetadata | None = None
    fields: FormFields


class FormInfo1(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: FormID
    session_id: str = Field(alias="sessionID")
    title: str
    metadata: FormMetadata | None = None
    fields: FormFields1


class FormReply(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    answer: FormAnswer


class FormAlreadySettledErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["FormAlreadySettledError"] = Field(default="FormAlreadySettledError", alias="_tag")
    id: str
    message: str


class FormInvalidAnswerErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["FormInvalidAnswerError"] = Field(default="FormInvalidAnswerError", alias="_tag")
    id: str
    message: str


class FormNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["FormNotFoundError"] = Field(default="FormNotFoundError", alias="_tag")
    id: str
    message: str


type GenerateChoiceValue = str | bool
"""Choice values are typed: true and "true" are different values"""


class GenerateChoiceAnswerProbabilitiesItem(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    value: GenerateChoiceValue
    probability: Annotated[float, Field(ge=0, le=1)]


class GenerateChoiceAnswer(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["choice"] = "choice"
    name: str
    choice: GenerateChoiceValue
    probabilities: list[GenerateChoiceAnswerProbabilitiesItem]
    confidence: Annotated[float, Field(ge=0, le=1)]


class GenerateChoiceQuestionChoicesItem(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    value: GenerateChoiceValue
    description: str | None = None


class GenerateChoiceQuestion(BaseModel):
    """Pick one value from a fixed set"""

    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["choice"] = "choice"
    name: str = Field(description="Unique within the request; echoed on the matching answer")
    instructions: str
    choices: Annotated[list[GenerateChoiceQuestionChoicesItem], Field(min_length=1)]


class GeneratePredicateAnswer(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["predicate"] = "predicate"
    name: str
    probability: Annotated[float, Field(ge=0, le=1)]


class GenerateScoreAnswerProbabilitiesItem(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    value: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)]
    label: str
    probability: Annotated[float, Field(ge=0, le=1)]


class GenerateScoreAnswer(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["score"] = "score"
    name: str
    score: float = Field(
        description="Probability-weighted level index, so it can fall between levels"
    )
    probabilities: list[GenerateScoreAnswerProbabilitiesItem]
    confidence: Annotated[float, Field(ge=0, le=1)]


class GenerateErrorAnswer(BaseModel):
    """This one question has no answer; the other answers still came back"""

    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["error"] = "error"
    name: str
    reason: str = Field(description="Why the question has no answer, for example refusal")
    message: str | None = None


type GenerateDecisionAnswer = Annotated[
    GeneratePredicateAnswer | GenerateChoiceAnswer | GenerateScoreAnswer | GenerateErrorAnswer,
    Field(discriminator="type"),
]

type PromptBase64 = Annotated[
    str, Field(pattern="^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$")
]


class GenerateDecisionFilePart(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["file"] = "file"
    data: PromptBase64
    mime: str
    name: str | None = None


class GenerateDecisionJsonPart(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["json"] = "json"
    value: Any


class GenerateDecisionTextPart(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["text"] = "text"
    text: str


type GenerateDecisionPart = Annotated[
    GenerateDecisionTextPart | GenerateDecisionJsonPart | GenerateDecisionFilePart,
    Field(discriminator="type"),
]


class GeneratePredicateQuestionCriteria(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    true: str | None = None
    false: str | None = None


class GeneratePredicateQuestion(BaseModel):
    """The probability that a statement is true"""

    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["predicate"] = "predicate"
    name: str = Field(description="Unique within the request; echoed on the matching answer")
    instructions: str
    criteria: GeneratePredicateQuestionCriteria | None = None


class GenerateScoreQuestionLevelsItem(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    label: str
    description: str | None = None


class GenerateScoreQuestion(BaseModel):
    """Place the input on ordered levels, lowest first"""

    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["score"] = "score"
    name: str = Field(description="Unique within the request; echoed on the matching answer")
    instructions: str
    levels: Annotated[list[GenerateScoreQuestionLevelsItem], Field(min_length=1)]


type GenerateDecisionQuestion = Annotated[
    GeneratePredicateQuestion | GenerateChoiceQuestion | GenerateScoreQuestion,
    Field(discriminator="type"),
]


class GenerateDecisionRequest(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    model: ModelRef
    input: list[GenerateDecisionPart] = Field(
        description="The evidence every question is asked about, in order"
    )
    questions: Annotated[list[GenerateDecisionQuestion], Field(min_length=1)] = Field(
        description="Question names must be unique; duplicates fail with InvalidRequestError"
    )


type MoneyUSD = float


class GenerateUsage(BaseModel):
    """Token counts, when the provider reports them"""

    model_config = ConfigDict(extra=CLOSED_EXTRA)

    input: float | None = None
    output: float | None = None


type GenerateNative = dict[str, Any]
"""Provider-specific data the shared fields do not cover"""


class GenerateDecisionResult(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    answers: list[GenerateDecisionAnswer] = Field(
        description="One answer per question, in question order"
    )
    cost: MoneyUSD | None = None
    tokens: GenerateUsage | None = None
    native: GenerateNative | None = None


class GenerateFile(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: PromptBase64
    mime: str
    name: str | None = None


type GenerateImageAspect = Annotated[
    str,
    Field(
        pattern="^[+-]?(?:\\d+(?:\\.\\d+)?|\\.\\d+)(?:[Ee][+-]?\\d+)?:[+-]?(?:\\d+(?:\\.\\d+)?|\\.\\d+)(?:[Ee][+-]?\\d+)?$",
    ),
]
"""Aspect ratio as width:height, for example 16:9"""


class GenerateImageFile(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: PromptBase64
    mime: str
    name: str | None = None


class GenerateImageOutput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["image"] = "image"
    data: PromptBase64
    mime: str
    name: str | None = None


type GenerateImageResolution = Literal["1K", "2K", "4K"] | str
"""Size tier such as 1K, 2K or 4K; 1K is about as many pixels as 1024x1024 at the requested aspect"""


class GenerateImageRequest(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    model: ModelRef
    prompt: str
    images: list[GenerateFile] | None = None
    n: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None
    aspect: GenerateImageAspect | None = None
    resolution: GenerateImageResolution | None = None


class GenerateImageResult(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    images: list[GenerateImageOutput]
    cost: MoneyUSD | None = None
    tokens: GenerateUsage | None = None
    native: GenerateNative | None = None
    warnings: list[str] | None = None


class GenerateSpeechRequest(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    model: ModelRef
    text: Annotated[str, Field(min_length=1)] = Field(
        description="Text to speak; expressive models read inline tags such as [laughs]"
    )
    voice: str | None = None
    format: str | None = None
    speed: Annotated[float, Field(gt=0)] | None = None
    language: str | None = None
    instructions: str | None = None


class GenerateTranscriptionRequest(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    model: ModelRef
    audio: GenerateFile
    language: str | None = None
    prompt: str | None = None
    timestamps: Literal["segment", "word"] | None = None


class GenerateTranscriptionTiming(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    text: str
    start_seconds: float = Field(alias="startSeconds")
    end_seconds: float = Field(alias="endSeconds")


class GenerateTranscriptionResult(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    text: str
    language: str | None = None
    duration: float | None = None
    segments: list[GenerateTranscriptionTiming] | None = None
    words: list[GenerateTranscriptionTiming] | None = None
    cost: MoneyUSD | None = None
    tokens: GenerateUsage | None = None
    native: GenerateNative | None = None


type GenerateVideoAspect = GenerateImageAspect | Literal["auto"]
"""Aspect ratio as width:height, or auto to follow the start image"""

type GenerateVideoID = Annotated[str, Field(pattern="^video_[0-9a-f]{12}[0-9A-Za-z]{14}$")]


class GenerateVideoCompleted(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: GenerateVideoID
    status: Literal["completed"] = "completed"
    blobs: list[BlobInfo] = Field(
        description="The finished videos, usually one. Read each with GET /api/experimental/blob/:blobID/content",
    )


type GenerateVideoErrorReason = Literal["failed", "cancelled", "expired", "unknown"]
"""failed: the provider failed the job. cancelled: the provider cancelled it. expired: the provider expired it. unknown: the provider gave no result in time"""


class GenerateVideoError(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: GenerateVideoID
    status: Literal["error"] = "error"
    error: str
    reason: GenerateVideoErrorReason


class GenerateVideoRunning(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: GenerateVideoID
    status: Literal["running"] = "running"


type GenerateVideoJob = Annotated[
    GenerateVideoRunning | GenerateVideoCompleted | GenerateVideoError,
    Field(discriminator="status"),
]

type GenerateVideoResolution = Literal["480p", "720p", "1080p", "4k"] | str


class GenerateVideoRequest(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    model: ModelRef
    prompt: str
    start: GenerateImageFile | None = None
    end: GenerateImageFile | None = None
    references: list[GenerateFile] | None = None
    duration: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None
    aspect: GenerateVideoAspect | None = None
    resolution: GenerateVideoResolution | None = None
    sound: bool | None = None


class GenerateDecisionsResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: GenerateDecisionResult


class GenerateImageResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: GenerateImageResult


class GenerateTextResponseData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    text: str


class GenerateTextResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: GenerateTextResponseData


class GenerateTranscriptionResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: GenerateTranscriptionResult


class GenerateVideoCreateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: GenerateVideoRunning


class GenerateVideoGetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: GenerateVideoJob


type InstructionHash = Annotated[str, Field(pattern="^[a-f0-9]{64}$")]

type InstructionKey = Annotated[
    str, Field(pattern="^[a-z0-9][a-z0-9._-]*\\/[a-z0-9][a-z0-9._/-]*$")
]

type InstructionEntryKey = Annotated[str, Field(pattern="^[a-z0-9][a-z0-9._-]*$")]
"""Instruction entry key (lowercase alphanumerics plus . _ -)"""


class InstructionEntryInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    key: InstructionEntryKey
    value: Any = Field(description="JSON value attached to the session's instructions")


class InstructionEntrySnapshotItem(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    key: InstructionEntryKey
    value: Any = Field(description="JSON value attached to the session's instructions")
    removed: bool


type InstructionEntrySnapshot = list[InstructionEntrySnapshotItem]


class InstructionEntryValueTooLargeErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["InstructionEntryValueTooLargeError"] = Field(
        default="InstructionEntryValueTooLargeError", alias="_tag"
    )
    actual_bytes: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)] = Field(
        alias="actualBytes"
    )
    max_bytes: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)] = Field(
        alias="maxBytes"
    )
    message: str


type IntegrationAttemptID = str


class IntegrationAttemptEncodedTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float | Literal["Infinity", "-Infinity", "NaN"]
    expires: float | Literal["Infinity", "-Infinity", "NaN"]


class IntegrationAttemptEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    attempt_id: IntegrationAttemptID = Field(alias="attemptID")
    url: str
    instructions: str
    mode: Literal["auto", "code"]
    paste: Literal[True] | None = None
    notice: str | None = None
    time: IntegrationAttemptEncodedTime


class IntegrationAttemptStatusPendingTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float | Literal["Infinity", "-Infinity", "NaN"]
    expires: float | Literal["Infinity", "-Infinity", "NaN"]


class IntegrationAttemptStatusPending(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["pending"] = "pending"
    time: IntegrationAttemptStatusPendingTime


class IntegrationAttemptStatusCompleteTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float | Literal["Infinity", "-Infinity", "NaN"]
    expires: float | Literal["Infinity", "-Infinity", "NaN"]


class IntegrationAttemptStatusComplete(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["complete"] = "complete"
    time: IntegrationAttemptStatusCompleteTime


class IntegrationAttemptStatusFailedTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float | Literal["Infinity", "-Infinity", "NaN"]
    expires: float | Literal["Infinity", "-Infinity", "NaN"]


class IntegrationAttemptStatusFailed(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["failed"] = "failed"
    message: str
    time: IntegrationAttemptStatusFailedTime


class IntegrationAttemptStatusExpiredTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float | Literal["Infinity", "-Infinity", "NaN"]
    expires: float | Literal["Infinity", "-Infinity", "NaN"]


class IntegrationAttemptStatusExpired(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["expired"] = "expired"
    time: IntegrationAttemptStatusExpiredTime


type IntegrationAttemptStatus = Annotated[
    IntegrationAttemptStatusPending
    | IntegrationAttemptStatusComplete
    | IntegrationAttemptStatusFailed
    | IntegrationAttemptStatusExpired,
    Field(discriminator="status"),
]


class IntegrationCommandAttemptTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float | Literal["Infinity", "-Infinity", "NaN"]
    expires: float | Literal["Infinity", "-Infinity", "NaN"]


class IntegrationCommandAttempt(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    attempt_id: IntegrationAttemptID = Field(alias="attemptID")
    time: IntegrationCommandAttemptTime


class IntegrationCommandAttemptStatusPendingTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float | Literal["Infinity", "-Infinity", "NaN"]
    expires: float | Literal["Infinity", "-Infinity", "NaN"]


class IntegrationCommandAttemptStatusPending(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["pending"] = "pending"
    message: str | None = None
    time: IntegrationCommandAttemptStatusPendingTime


class IntegrationCommandAttemptStatusCompleteTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float | Literal["Infinity", "-Infinity", "NaN"]
    expires: float | Literal["Infinity", "-Infinity", "NaN"]


class IntegrationCommandAttemptStatusComplete(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["complete"] = "complete"
    time: IntegrationCommandAttemptStatusCompleteTime


class IntegrationCommandAttemptStatusFailedTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float | Literal["Infinity", "-Infinity", "NaN"]
    expires: float | Literal["Infinity", "-Infinity", "NaN"]


class IntegrationCommandAttemptStatusFailed(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["failed"] = "failed"
    message: str
    time: IntegrationCommandAttemptStatusFailedTime


class IntegrationCommandAttemptStatusExpiredTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float | Literal["Infinity", "-Infinity", "NaN"]
    expires: float | Literal["Infinity", "-Infinity", "NaN"]


class IntegrationCommandAttemptStatusExpired(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["expired"] = "expired"
    time: IntegrationCommandAttemptStatusExpiredTime


type IntegrationCommandAttemptStatus = Annotated[
    IntegrationCommandAttemptStatusPending
    | IntegrationCommandAttemptStatusComplete
    | IntegrationCommandAttemptStatusFailed
    | IntegrationCommandAttemptStatusExpired,
    Field(discriminator="status"),
]


class IntegrationCommandMethod(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: IntegrationMethodID
    type: Literal["command"] = "command"
    label: str
    command: list[str]


class IntegrationEnvMethod(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["env"] = "env"
    names: list[str]


class IntegrationExternalMethod(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: IntegrationMethodID
    type: Literal["external"] = "external"
    label: str
    form: FormFields | None = None


class IntegrationOAuthMethod(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: IntegrationMethodID
    type: Literal["oauth"] = "oauth"
    label: str
    form: FormFields | None = None


class IntegrationKeyMethod(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["key"] = "key"
    label: str | None = None
    form: FormFields | None = None


type IntegrationMethod = Annotated[
    IntegrationOAuthMethod
    | IntegrationCommandMethod
    | IntegrationKeyMethod
    | IntegrationExternalMethod
    | IntegrationEnvMethod,
    Field(discriminator="type"),
]


class IntegrationInfoExperimental(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: ConnectionStatus | None = None


class IntegrationInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: IntegrationID
    name: str
    metadata: dict[str, Any] | None = None
    methods: list[IntegrationMethod]
    connections: list[ConnectionInfo]
    experimental: IntegrationInfoExperimental | None = None


class IntegrationAttemptNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["IntegrationAttemptNotFoundError"] = Field(
        default="IntegrationAttemptNotFoundError", alias="_tag"
    )
    integration_id: str = Field(alias="integrationID")
    attempt_id: str = Field(alias="attemptID")
    message: str


class IntegrationMethodNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["IntegrationMethodNotFoundError"] = Field(
        default="IntegrationMethodNotFoundError", alias="_tag"
    )
    integration_id: str = Field(alias="integrationID")
    method_id: str = Field(alias="methodID")
    message: str


class IntegrationNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["IntegrationNotFoundError"] = Field(
        default="IntegrationNotFoundError", alias="_tag"
    )
    integration_id: str = Field(alias="integrationID")
    message: str


class InvalidCursorErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["InvalidCursorError"] = Field(default="InvalidCursorError", alias="_tag")
    message: str


class InvalidRequestErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["InvalidRequestError"] = Field(default="InvalidRequestError", alias="_tag")
    message: str
    kind: str | None = None
    field: str | None = None


type JobStatus = Literal["running", "completed", "error", "cancelled"]


class JobTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    started: float = Field(description="Start time in milliseconds since the Unix epoch")
    completed: float | None = None


class JobProgress(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    progress: float | None = Field(
        default=None,
        description="Completed units of work (0..1 fraction when total is omitted, or progress/total when total is set)",
    )
    total: float | None = Field(
        default=None,
        description="Total units of work, matching MCP progress notifications when known",
    )
    message: str | None = Field(
        default=None, description="Human-readable status label for the current step"
    )
    phase: str | None = Field(
        default=None,
        description="Coarse phase identifier such as rendering, refining, or finalizing",
    )
    eta_seconds: float | None = Field(
        default=None, alias="etaSeconds", description="Estimated seconds remaining until completion"
    )
    previews: list[str] | None = Field(
        default=None, description="Preview URLs or URIs produced while the job is running"
    )


class JobCodeMode(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    kind: Literal["codemode"] = "codemode"
    id: str
    session_id: SessionID = Field(alias="sessionID")
    status: JobStatus
    title: str | None = None
    time: JobTime
    progress: JobProgress | None = None


class JobImage(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    kind: Literal["image"] = "image"
    id: str
    session_id: SessionID = Field(alias="sessionID")
    status: JobStatus
    title: str | None = None
    time: JobTime
    progress: JobProgress | None = None
    path: str
    model: str


class JobShell(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    kind: Literal["shell"] = "shell"
    id: str
    session_id: SessionID = Field(alias="sessionID")
    status: JobStatus
    title: str | None = None
    time: JobTime
    progress: JobProgress | None = None
    shell_id: str = Field(alias="shellID")
    command: str
    persistent: bool | None = None


class JobSubagent(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    kind: Literal["subagent"] = "subagent"
    id: str
    session_id: SessionID = Field(alias="sessionID")
    status: JobStatus
    title: str | None = None
    time: JobTime
    progress: JobProgress | None = None
    child_session_id: SessionID = Field(alias="childSessionID")
    agent: str
    description: str


class JobVideo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    kind: Literal["video"] = "video"
    id: str
    session_id: SessionID = Field(alias="sessionID")
    status: JobStatus
    title: str | None = None
    time: JobTime
    progress: JobProgress | None = None
    path: str


type JobInfo = Annotated[
    JobShell | JobSubagent | JobImage | JobVideo | JobCodeMode, Field(discriminator="kind")
]

type JobKind = Literal["shell", "subagent", "image", "video", "codemode"]


class LocationPublicInfoProject(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: ProjectID
    directory: AbsolutePath
    canonical: AbsolutePath


class LocationPublicInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    directory: AbsolutePath
    project: LocationPublicInfoProject


class LocationPublicRef(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    directory: AbsolutePath


type WorkspaceID = Annotated[str, Field(pattern="^wrk_[A-Za-z0-9_-]+$")]


class LocationRef(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    directory: AbsolutePath
    workspace_id: WorkspaceID | None = Field(default=None, alias="workspaceID")


class LocationNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["LocationNotFoundError"] = Field(default="LocationNotFoundError", alias="_tag")
    location: LocationPublicRef
    message: str


class MachineReach(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["url"] = "url"
    url: str


class MachineAddPayload(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    name: str
    reach: list[MachineReach]
    replace: bool | None = None


class MachineFileEntry(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    path: str = Field(
        description="The entry's machine path; Windows drive paths use forward slashes."
    )
    type: Literal["file", "directory"]


class MachineFileTicket(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    url: str = Field(
        description="The server-relative read URL, carrying the ticket when the server has a password.",
    )
    expires: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)] | None = Field(
        default=None, description="When the ticket expires, in milliseconds."
    )


class MachineStatusUnpaired(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["unpaired"] = "unpaired"


class MachineStatusOffline(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["offline"] = "offline"


class MachineTransportWebsocket(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["websocket"] = "websocket"


class MachineTransportIrohRoute(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    path: Literal["direct", "relayed"]
    rtt: float | Literal["Infinity", "-Infinity", "NaN"]


class MachineTransportIroh(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["iroh"] = "iroh"
    route: MachineTransportIrohRoute | None = None


type MachineTransport = Annotated[
    MachineTransportWebsocket | MachineTransportIroh, Field(discriminator="type")
]


class MachineStatusOnline(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["online"] = "online"
    os: str
    arch: str
    version: str | None = None
    connection: MachineTransport | None = None


class MachineRefusalProtocolMismatch(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["protocol-mismatch"] = "protocol-mismatch"
    worker: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)]
    server: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)]


class MachineRefusalProtocolError(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["protocol-error"] = "protocol-error"


type MachineRefusal = Annotated[
    MachineRefusalProtocolMismatch | MachineRefusalProtocolError, Field(discriminator="type")
]


class MachineStatusIncompatible(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["incompatible"] = "incompatible"
    reason: MachineRefusal


type MachineStatus = Annotated[
    MachineStatusUnpaired | MachineStatusOffline | MachineStatusOnline | MachineStatusIncompatible,
    Field(discriminator="type"),
]


class MachineInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: str
    status: MachineStatus


class MachineInviteReachItemIroh(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["iroh"] = "iroh"
    relays: list[str] | None = None


class MachineInvite(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    name: str
    join: str
    expires: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)]
    reach: list[Annotated[MachineReach | MachineInviteReachItemIroh, Field(discriminator="type")]]


type MachineUpdateMode = Literal["drain", "force"]


class MachineUpdatePayload(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    version: str | None = None
    mode: MachineUpdateMode | None = None


type MachineVersion = str

type MachineUpdateState = Literal["downloading", "draining", "restarting", "up-to-date"]


class MachineUpdateResult(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    machine: str
    version: MachineVersion
    state: MachineUpdateState
    running_processes: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)] | None = (
        Field(default=None, alias="runningProcesses")
    )
    active_forwards: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)] | None = (
        Field(default=None, alias="activeForwards")
    )


class MachineNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["MachineNotFoundError"] = Field(default="MachineNotFoundError", alias="_tag")
    machine: str
    message: str


class McpAppCallResult(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    is_error: bool = Field(alias="isError")
    content: list[dict[str, Any]]
    structured_content: Any = Field(default=None, alias="structuredContent")
    meta: dict[str, Any] | None = Field(default=None, alias="_meta")


class McpResource(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    server: str
    name: str
    uri: str
    description: str | None = None
    mime_type: str | None = Field(default=None, alias="mimeType")


class McpResourceTemplate(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    server: str
    name: str
    uri_template: str = Field(alias="uriTemplate")
    description: str | None = None
    mime_type: str | None = Field(default=None, alias="mimeType")


class McpResourceCatalog(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    resources: list[McpResource]
    templates: list[McpResourceTemplate]


class McpResourceContentPartText(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    type: Literal["text"] = "text"
    uri: str
    text: str
    mime_type: str | None = Field(default=None, alias="mimeType")
    meta: dict[str, Any] | None = Field(default=None, alias="_meta")


class McpResourceContentPartBlob(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    type: Literal["blob"] = "blob"
    uri: str
    blob: str
    mime_type: str | None = Field(default=None, alias="mimeType")
    meta: dict[str, Any] | None = Field(default=None, alias="_meta")


type McpResourceContentPart = Annotated[
    McpResourceContentPartText | McpResourceContentPartBlob, Field(discriminator="type")
]


class McpResourceContent(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    server: str
    uri: str
    contents: list[McpResourceContentPart]


class McpStatusConnected(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["connected"] = "connected"


class McpStatusPending(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["pending"] = "pending"


class McpStatusDisabled(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["disabled"] = "disabled"


class McpStatusFailed(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["failed"] = "failed"
    error: str


class McpStatusNeedsAuth(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["needs_auth"] = "needs_auth"
    error: str


class McpServer(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    name: str
    status: Annotated[
        McpStatusConnected
        | McpStatusPending
        | McpStatusDisabled
        | McpStatusFailed
        | McpStatusNeedsAuth,
        Field(discriminator="status"),
    ]
    title: str | None = None
    integration_id: IntegrationID | None = Field(default=None, alias="integrationID")


class McpServerNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["McpServerNotFoundError"] = Field(default="McpServerNotFoundError", alias="_tag")
    server: str
    message: str


type MediaHash = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]


class MessageNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["MessageNotFoundError"] = Field(default="MessageNotFoundError", alias="_tag")
    session_id: str = Field(alias="sessionID")
    message_id: str = Field(alias="messageID")
    message: str


class ModelCapabilities(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    tools: bool
    freeform: list[ToolFreeformFormat] | None = None
    input: list[str]
    output: list[str]
    temperature: bool | None = None


class ModelCostTier(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["context"] = "context"
    size: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)]


class ModelCostCache(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    read: MoneyUSDPerMillionTokens
    write: MoneyUSDPerMillionTokens


class ModelCost(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    tier: ModelCostTier | None = None
    input: MoneyUSDPerMillionTokens
    output: MoneyUSDPerMillionTokens
    cache: ModelCostCache


class ModelSettings(BaseModel):
    model_config = ConfigDict(extra="allow")

    compaction: ProviderCompaction | None = None
    cache: ProviderCache | None = None
    encoding: ProviderEncoding | None = None


class ModelVariantSettings(BaseModel):
    model_config = ConfigDict(extra="allow")

    compaction: ProviderCompaction | None = None
    encoding: ProviderEncoding | None = None


class ModelVariant(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: str
    settings: ModelVariantSettings | None = None
    headers: dict[str, str] | None = None
    body: dict[str, Any] | None = None


class ModelSpeed(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    base: str
    id: str
    faster: bool


class ModelPromotion(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    factor: float
    until: str


class ModelInfoExperimental(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    speed: ModelSpeed | None = None
    promotion: ModelPromotion | None = None
    default_variant: str | None = Field(default=None, alias="defaultVariant")


class ModelInfoTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    released: float


class ModelInfoLimit(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    context: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)]
    input: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)] | None = None
    output: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)]


class ModelInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: str
    model_id: str = Field(alias="modelID")
    provider_id: ProviderID = Field(alias="providerID")
    canonical: ProviderID | None = None
    type: ModelType | None = None
    family: str | None = None
    name: str
    compatibility: ModelCompatibility | None = None
    package: str | None = None
    realtime: ModelRealtime | None = None
    settings: ModelSettings | None = None
    headers: dict[str, str] | None = None
    body: dict[str, Any] | None = None
    capabilities: ModelCapabilities
    variants: list[ModelVariant]
    experimental: ModelInfoExperimental | None = None
    time: ModelInfoTime
    cost: list[ModelCost]
    status: Literal["alpha", "beta", "deprecated", "active"]
    enabled: bool
    limit: ModelInfoLimit


class ModelNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["ModelNotFoundError"] = Field(default="ModelNotFoundError", alias="_tag")
    provider_id: str = Field(alias="providerID")
    model_id: str = Field(alias="modelID")
    message: str


class PairingCode(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    code: str
    expires_in: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)]


class PairingSession(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    token: str


type PermissionID = Annotated[str, Field(pattern="^per")]

type PermissionReply = Literal["once", "always", "reject"]


class PermissionSource(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    type: Literal["tool"] = "tool"
    message_id: str = Field(alias="messageID")
    id: str


class PermissionRequest(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: PermissionID
    session_id: SessionID = Field(alias="sessionID")
    action: str
    resources: list[str]
    save: list[str] | None = None
    metadata: dict[str, Any] | None = None
    source: PermissionSource | None = None
    message: str | None = None


class PermissionNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["PermissionNotFoundError"] = Field(default="PermissionNotFoundError", alias="_tag")
    request_id: str = Field(alias="requestID")
    message: str


type PermissionSavedID = str


class PermissionSavedInfoTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float
    updated: float


class PermissionSavedInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: PermissionSavedID
    project_id: ProjectID = Field(alias="projectID")
    action: str
    resource: str
    time: PermissionSavedInfoTime


class PermissionSavedNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["PermissionSavedNotFoundError"] = Field(
        default="PermissionSavedNotFoundError", alias="_tag"
    )
    id: str
    message: str


class PersistentPtyCreateInputSize(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    cols: Annotated[int, Field(gt=0, le=9007199254740991)]
    rows: Annotated[int, Field(gt=0, le=9007199254740991)]


class PersistentPtyCreateInput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    command: str | None = None
    args: list[str]
    cwd: str | None = None
    title: str
    env: dict[str, str]
    size: PersistentPtyCreateInputSize | None = None


class PersistentPtyHandoff(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    directory: str
    instance_id: str = Field(alias="instanceID")
    ticket: str
    expires_at: float | Literal["Infinity", "-Infinity", "NaN"] = Field(alias="expiresAt")


type PtyID = Annotated[str, Field(pattern="^pty")]


class PersistentPtyInfoSize(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    cols: Annotated[int, Field(gt=0, le=9007199254740991)]
    rows: Annotated[int, Field(gt=0, le=9007199254740991)]


class PersistentPtyInfoOutput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    head: Annotated[int, Field(ge=0, le=9007199254740991)]
    tail: Annotated[int, Field(ge=0, le=9007199254740991)]


class PersistentPtyInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: PtyID
    title: str
    command: str
    args: list[str]
    cwd: str
    status: Literal["running", "exited"]
    pid: Annotated[int, Field(ge=0, le=9007199254740991)]
    exit_code: Annotated[int, Field(ge=0, le=9007199254740991)] | None = Field(
        default=None, alias="exitCode"
    )
    session_id: SessionID = Field(alias="sessionID")
    user_title: str | None = Field(alias="userTitle")
    foreground_process: str | None = Field(alias="foregroundProcess")
    size: PersistentPtyInfoSize
    output: PersistentPtyInfoOutput


class PersistentPtyReadResultScreenCursor(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    x: Annotated[int, Field(ge=0, le=9007199254740991)]
    y: Annotated[int, Field(ge=0, le=9007199254740991)]


class PersistentPtyReadResultScreen(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    text: str
    cols: Annotated[int, Field(gt=0, le=9007199254740991)]
    rows: Annotated[int, Field(gt=0, le=9007199254740991)]
    cursor: PersistentPtyReadResultScreenCursor


class PersistentPtyReadResult(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    pty_id: PtyID = Field(alias="ptyID")
    title: str
    cwd: str
    foreground_process: str | None = Field(alias="foregroundProcess")
    screen: PersistentPtyReadResultScreen


class PersistentPtySnapshotCursor(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    x: Annotated[int, Field(ge=0, le=9007199254740991)]
    y: Annotated[int, Field(ge=0, le=9007199254740991)]


class PersistentPtySnapshot(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    info: PersistentPtyInfo
    text: str
    checkpoint: Base64Bytes
    cursor: PersistentPtySnapshotCursor


class PersistentPtyUpdateInputSize(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    cols: Annotated[int, Field(gt=0, le=9007199254740991)]
    rows: Annotated[int, Field(gt=0, le=9007199254740991)]


class PersistentPtyUpdateInput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    attachment_id: str | None = Field(default=None, alias="attachmentID")
    size: PersistentPtyUpdateInputSize | None = None
    title: str | None = None


class PluginFeatures(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    server: Literal[True] | None = None
    tui: Literal[True] | None = None
    rpc: Literal[True] | None = None
    gui: Literal[True] | None = None


class PluginGuiBundle(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    directory: str
    manifest: str
    revision: str
    options: dict[str, Any]


type PluginID = str


class PluginSourceBuiltin(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["builtin"] = "builtin"


class PluginSourcePackage(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["package"] = "package"
    target: str
    version: str | None = None
    outdated: Literal[True] | None = None
    updating: Literal[True] | None = None


class PluginSourceLocal(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["local"] = "local"
    path: str


class PluginSourceSdk(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["sdk"] = "sdk"


type PluginSource = Annotated[
    PluginSourceBuiltin | PluginSourcePackage | PluginSourceLocal | PluginSourceSdk,
    Field(discriminator="type"),
]


class PluginStateActive(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["active"] = "active"


class PluginStateFailed(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["failed"] = "failed"
    error: str
    ref: str | None = None


type PluginState = Annotated[PluginStateActive | PluginStateFailed, Field(discriminator="status")]


class PluginInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: PluginID | None = None
    source: PluginSource
    features: PluginFeatures
    state: PluginState


class PluginNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["PluginNotFoundError"] = Field(default="PluginNotFoundError", alias="_tag")
    plugin_id: str = Field(alias="pluginID")
    message: str


type ProjectVcs = Annotated[str, Field(pattern="^[a-z][a-z0-9._-]*$")]


class ProjectIcon(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    url: str | None = None
    override: str | None = None
    color: str | None = None


class ProjectCommands(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    start: str | None = Field(
        default=None, description="Startup script to run when creating a new workspace (worktree)"
    )


class ProjectTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: Annotated[int, Field(ge=0, le=9007199254740991)]
    updated: Annotated[int, Field(ge=0, le=9007199254740991)]
    active: Annotated[int, Field(ge=0, le=9007199254740991)]
    archived: Annotated[int, Field(ge=0, le=9007199254740991)] | None = None


class Project(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: ProjectID
    canonical: AbsolutePath
    vcs: ProjectVcs | None = None
    name: str | None = None
    icon: ProjectIcon | None = None
    commands: ProjectCommands | None = None
    time: ProjectTime
    sandboxes: list[str]


class ProjectNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["ProjectNotFoundError"] = Field(default="ProjectNotFoundError", alias="_tag")
    project_id: str = Field(alias="projectID")
    message: str


class PromptMention(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    start: float
    end: float
    text: str


class PromptAgentAttachment(BaseModel):
    """An agent @-mentioned in the prompt, such as @explore, to suggest the model use it. Only the @name in text reaches the model; this records which agent it names and doesn't change the session's own agent."""

    model_config = ConfigDict(extra=CLOSED_EXTRA)

    name: str
    mention: PromptMention | None = None


class PromptFileSourceInline(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["inline"] = "inline"


class PromptFileSourceUri(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["uri"] = "uri"
    uri: str


type PromptFileSource = Annotated[
    PromptFileSourceInline | PromptFileSourceUri, Field(discriminator="type")
]


class PromptFileAttachment(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: PromptBase64
    mime: str
    source: PromptFileSource
    name: str | None = None
    description: str | None = None
    mention: PromptMention | None = None


type SkillID = str

type SkillName = str


class PromptSkillAttachment(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: SkillID
    name: SkillName
    text: str | None = None
    mention: PromptMention | None = None


class PromptInputFileAttachment(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    uri: str = Field(
        description="A file: URL on the server (a file, a directory, or ?start=N&end=M for lines of a text file), a data: URL, or a media: ref from a message. Up to 20 MB.",
    )
    source: PromptFileSource | None = None
    name: str | None = None
    description: str | None = None
    mention: PromptMention | None = None


class PromptInputSkillAttachment(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: SkillID
    mention: PromptMention | None = None


class ProviderInfoExperimental(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    identity: str | None = None


class ProviderInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: ProviderID
    canonical: ProviderID | None = None
    integration_id: IntegrationID | None = Field(default=None, alias="integrationID")
    name: str
    activation: Literal["auto", "enabled", "disabled"]
    package: str
    compatibility: ProviderCompatibility | None = None
    settings: ProviderSettings | None = None
    headers: dict[str, str] | None = None
    body: dict[str, Any] | None = None
    experimental: ProviderInfoExperimental | None = None


class ProviderNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["ProviderNotFoundError"] = Field(default="ProviderNotFoundError", alias="_tag")
    provider_id: str = Field(alias="providerID")
    message: str


class ProviderRequestErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["ProviderRequestError"] = Field(default="ProviderRequestError", alias="_tag")
    provider_id: str = Field(alias="providerID")
    reason: Literal[
        "authentication",
        "rate_limit",
        "content_filter",
        "invalid_request",
        "overloaded",
        "provider",
    ]
    message: str
    status: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)] | None = None
    retry_after_ms: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)] | None = Field(
        default=None, alias="retryAfterMs"
    )


class Pty(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: PtyID
    title: str
    command: str
    args: list[str]
    cwd: str
    status: Literal["running", "exited"]
    pid: Annotated[int, Field(ge=0, le=9007199254740991)]
    exit_code: Annotated[int, Field(ge=0, le=9007199254740991)] | None = Field(
        default=None, alias="exitCode"
    )


class PtyFeatureUnsupportedErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["PtyFeatureUnsupportedError"] = Field(
        default="PtyFeatureUnsupportedError", alias="_tag"
    )
    feature: str
    message: str


class PtyNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["PtyNotFoundError"] = Field(default="PtyNotFoundError", alias="_tag")
    pty_id: str = Field(alias="ptyID")
    message: str


class PtyTicketConnectToken(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    ticket: str
    expires_in: Annotated[int, Field(gt=0, le=9007199254740991)]


type PushLevel = Literal["all", "attention", "none"]


class PushBell(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    level: PushLevel
    until: Annotated[int, Field(ge=0, le=9007199254740991)] | None = Field(
        default=None, description="Milliseconds since the Unix epoch"
    )


type PushDeviceID = str
"""A lowercase canonical UUID chosen by the phone"""

type PushPlatform = Literal["android", "ios"]


class PushDeviceSettings(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    default: PushLevel


class PushDeviceTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(
        description="Milliseconds since the Unix epoch"
    )
    updated: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(
        description="Milliseconds since the Unix epoch"
    )


class PushDevice(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: PushDeviceID
    name: str
    platform: PushPlatform
    expires_at: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(
        alias="expiresAt", description="Milliseconds since the Unix epoch"
    )
    settings: PushDeviceSettings
    paused: bool
    sessions: dict[str, PushBell]
    time: PushDeviceTime


class PushDevicePatch(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    paused: bool | None = None
    settings: PushDeviceSettings | None = None


class PushSettings(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    paused: bool
    until: Annotated[int, Field(ge=0, le=9007199254740991)] | None = Field(
        default=None, description="Milliseconds since the Unix epoch"
    )


class PushInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    settings: PushSettings
    devices: list[PushDevice]
    sessions: dict[str, PushBell]


class PushRegister(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    callback_url: str = Field(alias="callbackURL")
    expires_at: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(
        alias="expiresAt", description="Milliseconds since the Unix epoch"
    )
    public_key: str = Field(alias="publicKey")
    platform: PushPlatform
    name: str
    settings: PushDeviceSettings | None = None


class PushRegistered(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    public_key: str = Field(alias="publicKey")


class PushDeviceNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["PushDeviceNotFoundError"] = Field(default="PushDeviceNotFoundError", alias="_tag")
    device_id: str = Field(alias="deviceID")
    message: str


class ReferenceGitSource(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["git"] = "git"
    repository: str
    branch: str | None = None


class ReferenceLocalSource(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["local"] = "local"
    path: AbsolutePath


type ReferenceSource = Annotated[
    ReferenceLocalSource | ReferenceGitSource, Field(discriminator="type")
]


class ReferenceInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    name: str
    path: AbsolutePath
    description: str | None = None
    hidden: bool | None = None
    source: ReferenceSource


class RpcInput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    input: Any = None


class RpcOutput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    output: Any = None


class RpcErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["RpcError"] = Field(default="RpcError", alias="_tag")
    type: str
    message: str
    data: Any = None


class RpcInternalErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["RpcInternalError"] = Field(default="RpcInternalError", alias="_tag")
    type: Literal["rpc.internal", "rpc.invalid_output"]
    message: str
    data: Any = None


class ServerInfoPaths(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    tmp: str


class ServerInfoCapabilities(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    persistent_pty: bool | None = Field(default=None, alias="persistentPty")


class ServerInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    version: str
    pid: Annotated[int, Field(ge=0, le=9007199254740991)]
    hostname: str | None = None
    urls: list[str]
    paths: ServerInfoPaths
    capabilities: ServerInfoCapabilities | None = None


class ServiceUnavailableErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["ServiceUnavailableError"] = Field(default="ServiceUnavailableError", alias="_tag")
    message: str
    service: str | None = None


class SessionCreatedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


type SessionMetadata = dict[str, Any]


class SessionCreatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    project_id: ProjectID = Field(alias="projectID")
    location: LocationRef
    subpath: RelativePath | None = None
    parent_id: SessionID | None = Field(default=None, alias="parentID")
    slug: str
    title: str | None = None
    agent: AgentID | None = None
    model: ModelRef | None = None
    metadata: SessionMetadata | None = None
    permissions: PermissionRuleset | None = None
    version: str


class SessionCreated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.created"] = "session.created"
    durable: SessionCreatedDurable
    location: LocationRef | None = None
    data: SessionCreatedData


class SessionAgentSelectedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionAgentSelectedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    agent: AgentID
    previous: AgentID | None = None


class SessionAgentSelected(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.agent.selected"] = "session.agent.selected"
    durable: SessionAgentSelectedDurable
    location: LocationRef | None = None
    data: SessionAgentSelectedData


class SessionModelSelectedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionModelSelectedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    model: ModelRef
    previous: ModelRef | None = None


class SessionModelSelected(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.model.selected"] = "session.model.selected"
    durable: SessionModelSelectedDurable
    location: LocationRef | None = None
    data: SessionModelSelectedData


class SessionMovedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionMovedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    location: LocationRef
    project_id: ProjectID = Field(alias="projectID")
    subpath: RelativePath | None = None


class SessionMoved(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.moved"] = "session.moved"
    durable: SessionMovedDurable
    location: LocationRef | None = None
    data: SessionMovedData


class SessionRenamedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionRenamedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    title: str


class SessionRenamed(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.renamed"] = "session.renamed"
    durable: SessionRenamedDurable
    location: LocationRef | None = None
    data: SessionRenamedData


class SessionMetadataUpdatedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionMetadataUpdatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    metadata: SessionMetadata


class SessionMetadataUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.metadata.updated"] = "session.metadata.updated"
    durable: SessionMetadataUpdatedDurable
    location: LocationRef | None = None
    data: SessionMetadataUpdatedData


class SessionPermissionsDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionPermissionsData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    permissions: PermissionRuleset


class SessionPermissions(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.permissions"] = "session.permissions"
    durable: SessionPermissionsDurable
    location: LocationRef | None = None
    data: SessionPermissionsData


class SessionViewedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionViewedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    idle: float


class SessionViewed(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.viewed"] = "session.viewed"
    durable: SessionViewedDurable
    location: LocationRef | None = None
    data: SessionViewedData


class SessionArchivedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionArchivedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")


class SessionArchived(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.archived"] = "session.archived"
    durable: SessionArchivedDurable
    location: LocationRef | None = None
    data: SessionArchivedData


class SessionUnarchivedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionUnarchivedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")


class SessionUnarchived(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.unarchived"] = "session.unarchived"
    durable: SessionUnarchivedDurable
    location: LocationRef | None = None
    data: SessionUnarchivedData


class SessionDeletedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC3ea984aceae = 2


class SessionDeletedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")


class SessionDeleted(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.deleted"] = "session.deleted"
    durable: SessionDeletedDurable
    location: LocationRef | None = None
    data: SessionDeletedData


class SessionForkedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC3ea984aceae = 2


type SessionMessageID = Annotated[str, Field(pattern="^msg_")]


class SessionForkBoundaryBefore(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    type: Literal["before"] = "before"
    message_id: SessionMessageID = Field(alias="messageID")


class SessionForkBoundaryThrough(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    type: Literal["through"] = "through"
    message_id: SessionMessageID = Field(alias="messageID")


type SessionForkBoundary = Annotated[
    SessionForkBoundaryBefore | SessionForkBoundaryThrough, Field(discriminator="type")
]


class SessionForkedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    parent_id: SessionID = Field(alias="parentID")
    boundary: SessionForkBoundary
    instructions: dict[str, Any] | None = None
    instruction_entries: InstructionEntrySnapshot | None = Field(
        default=None, alias="instructionEntries"
    )


class SessionForked(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.forked"] = "session.forked"
    durable: SessionForkedDurable
    location: LocationRef | None = None
    data: SessionForkedData


class SessionInboxDeliveredDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionInboxDeliveredData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    inbox_id: SessionMessageID = Field(alias="inboxID")


class SessionInboxDelivered(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.inbox.delivered"] = "session.inbox.delivered"
    durable: SessionInboxDeliveredDurable
    location: LocationRef | None = None
    data: SessionInboxDeliveredData


class SessionInboxEnqueuedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionInboxUserPayload(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    text: str
    files: list[PromptFileAttachment] | None = None
    agents: list[PromptAgentAttachment] | None = None
    skills: list[PromptSkillAttachment] | None = None
    metadata: dict[str, Any] | None = None


type SessionInboxDelivery = Literal["steer", "queue"]
"""steer delivers before the agent's next model call, even mid-work. queue waits until the agent finishes its current work, then delivers one queued item at a time. Sending defaults to steer."""


class SessionInboxItemUser(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["user"] = "user"
    payload: SessionInboxUserPayload
    delivery: SessionInboxDelivery


class SessionInboxSyntheticPayload(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    text: str
    description: str | None = None
    metadata: dict[str, Any] | None = None


class SessionInboxItemSynthetic(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["synthetic"] = "synthetic"
    payload: SessionInboxSyntheticPayload
    delivery: SessionInboxDelivery


type SessionInboxCompactionPayload = Any


class SessionInboxItemCompaction(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["compaction"] = "compaction"
    payload: SessionInboxCompactionPayload
    delivery: SessionInboxDelivery


class SessionInboxMovePayload1(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    location: LocationRef
    project_id: ProjectID = Field(alias="projectID")
    subpath: RelativePath | None = None


class SessionInboxItemMove(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["move"] = "move"
    payload: SessionInboxMovePayload1
    delivery: SessionInboxDelivery


type SessionInboxItem = Annotated[
    SessionInboxItemUser
    | SessionInboxItemSynthetic
    | SessionInboxItemCompaction
    | SessionInboxItemMove,
    Field(discriminator="type"),
]


class SessionInboxEnqueuedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    inbox_id: SessionMessageID = Field(alias="inboxID")
    item: SessionInboxItem


class SessionInboxEnqueued(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.inbox.enqueued"] = "session.inbox.enqueued"
    durable: SessionInboxEnqueuedDurable
    location: LocationRef | None = None
    data: SessionInboxEnqueuedData


class SessionInboxCancelledDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionInboxCancelledData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    inbox_id: SessionMessageID = Field(alias="inboxID")


class SessionInboxCancelled(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.inbox.cancelled"] = "session.inbox.cancelled"
    durable: SessionInboxCancelledDurable
    location: LocationRef | None = None
    data: SessionInboxCancelledData


class SessionInboxDeliveryChangedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionInboxDeliveryChangedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    inbox_id: SessionMessageID = Field(alias="inboxID")
    delivery: SessionInboxDelivery


class SessionInboxDeliveryChanged(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.inbox.delivery.changed"] = "session.inbox.delivery.changed"
    durable: SessionInboxDeliveryChangedDurable
    location: LocationRef | None = None
    data: SessionInboxDeliveryChangedData


class SessionExecutionStartedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionExecutionStartedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")


class SessionExecutionStarted(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.execution.started"] = "session.execution.started"
    durable: SessionExecutionStartedDurable
    location: LocationRef | None = None
    data: SessionExecutionStartedData


class SessionExecutionSucceededDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionExecutionSucceededData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")


class SessionExecutionSucceeded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.execution.succeeded"] = "session.execution.succeeded"
    durable: SessionExecutionSucceededDurable
    location: LocationRef | None = None
    data: SessionExecutionSucceededData


class SessionExecutionFailedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionStructuredErrorResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    body: str


class SessionStructuredError(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    type: str
    message: str
    status: Annotated[int, Field(ge=100, le=599)] | None = None
    response: SessionStructuredErrorResponse | None = None
    retry_after_ms: Annotated[int, Field(ge=0, le=9007199254740991)] | None = Field(
        default=None, alias="retryAfterMs"
    )


class SessionExecutionFailedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    error: SessionStructuredError


class SessionExecutionFailed(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.execution.failed"] = "session.execution.failed"
    durable: SessionExecutionFailedDurable
    location: LocationRef | None = None
    data: SessionExecutionFailedData


class SessionExecutionInterruptedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionExecutionInterruptedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    reason: Literal["user", "shutdown", "superseded", "inactivity"]


class SessionExecutionInterrupted(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.execution.interrupted"] = "session.execution.interrupted"
    durable: SessionExecutionInterruptedDurable
    location: LocationRef | None = None
    data: SessionExecutionInterruptedData


class SessionInstructionsUpdatedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC3ea984aceae = 2


class SessionInstructionsUpdatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    delta: dict[str, InstructionHash | Literal["removed"]]
    text: str | None = None


class SessionInstructionsUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.instructions.updated"] = "session.instructions.updated"
    durable: SessionInstructionsUpdatedDurable
    location: LocationRef | None = None
    data: SessionInstructionsUpdatedData


class SessionSyntheticDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionSyntheticData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    text: str
    description: str | None = None
    metadata: dict[str, Any] | None = None


class SessionSynthetic(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.synthetic"] = "session.synthetic"
    durable: SessionSyntheticDurable
    location: LocationRef | None = None
    data: SessionSyntheticData


class SessionSkillActivatedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionSkillActivatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    id: SkillID
    name: SkillName
    text: str


class SessionSkillActivated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.skill.activated"] = "session.skill.activated"
    durable: SessionSkillActivatedDurable
    location: LocationRef | None = None
    data: SessionSkillActivatedData


class SessionShellStartedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


type ShellID = Annotated[str, Field(pattern="^sh_")]


class ShellInfoTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    started: float = Field(description="Start time in milliseconds since the Unix epoch")
    completed: float | None = None


class ShellInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: ShellID
    status: Literal["running", "exited", "timeout", "killed"]
    command: str
    cwd: str
    shell: str
    file: str
    pid: Annotated[int, Field(ge=0, le=9007199254740991)] | None = None
    exit: float | None = None
    signal: str | None = None
    metadata: dict[str, Any]
    time: ShellInfoTime


class SessionShellStartedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    shell: ShellInfo


class SessionShellStarted(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.shell.started"] = "session.shell.started"
    durable: SessionShellStartedDurable
    location: LocationRef | None = None
    data: SessionShellStartedData


class SessionShellEndedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionShellEndedDataOutput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    output: str
    cursor: Annotated[int, Field(ge=0, le=9007199254740991)]
    size: Annotated[int, Field(ge=0, le=9007199254740991)]
    truncated: bool


class SessionShellEndedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    shell: ShellInfo
    output: SessionShellEndedDataOutput


class SessionShellEnded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.shell.ended"] = "session.shell.ended"
    durable: SessionShellEndedDurable
    location: LocationRef | None = None
    data: SessionShellEndedData


class SessionStepStartedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


type SnapshotID = str


class SessionStepStartedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")
    agent: AgentID
    model: ModelRef
    credential_id: CredentialID | None = Field(default=None, alias="credentialID")
    snapshot: SnapshotID | None = None
    started: Annotated[int, Field(ge=0, le=9007199254740991)]


class SessionStepStarted(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.step.started"] = "session.step.started"
    durable: SessionStepStartedDurable
    location: LocationRef | None = None
    data: SessionStepStartedData


class SessionStepFirstTokenDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionStepFirstTokenData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")


class SessionStepFirstToken(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.step.first-token"] = "session.step.first-token"
    durable: SessionStepFirstTokenDurable
    location: LocationRef | None = None
    data: SessionStepFirstTokenData


class SessionStepStreamedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionStepStreamedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")


class SessionStepStreamed(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.step.streamed"] = "session.step.streamed"
    durable: SessionStepStreamedDurable
    location: LocationRef | None = None
    data: SessionStepStreamedData


class SessionStepEndedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


type SessionMessageNative = dict[str, Any]


class TokenUsageInfoCache(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    read: float
    write: float


class TokenUsageInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    input: float
    output: float
    reasoning: float
    cache: TokenUsageInfoCache


class SessionStepEndedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")
    finish: Literal["stop", "length", "tool-calls", "content-filter", "error", "unknown"]
    raw_finish: str | None = Field(default=None, alias="rawFinish")
    native: SessionMessageNative | None = None
    cost: MoneyUSD
    tokens: TokenUsageInfo
    snapshot: SnapshotID | None = None
    files: list[RelativePath] | None = None


class SessionStepEnded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.step.ended"] = "session.step.ended"
    durable: SessionStepEndedDurable
    location: LocationRef | None = None
    data: SessionStepEndedData


class SessionStepFailedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionStepFailedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")
    error: SessionStructuredError
    finish: Literal["content-filter"] | None = None
    raw_finish: str | None = Field(default=None, alias="rawFinish")
    native: SessionMessageNative | None = None
    cost: MoneyUSD | None = None
    tokens: TokenUsageInfo | None = None
    snapshot: SnapshotID | None = None
    files: list[RelativePath] | None = None


class SessionStepFailed(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.step.failed"] = "session.step.failed"
    durable: SessionStepFailedDurable
    location: LocationRef | None = None
    data: SessionStepFailedData


class SessionTextStartedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionTextStartedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")
    ordinal: Annotated[int, Field(ge=0, le=9007199254740991)]


class SessionTextStarted(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.text.started"] = "session.text.started"
    durable: SessionTextStartedDurable
    location: LocationRef | None = None
    data: SessionTextStartedData


class SessionTextEndedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionTextEndedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")
    ordinal: Annotated[int, Field(ge=0, le=9007199254740991)]
    text: str
    native: SessionMessageNative | None = None


class SessionTextEnded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.text.ended"] = "session.text.ended"
    durable: SessionTextEndedDurable
    location: LocationRef | None = None
    data: SessionTextEndedData


class SessionReasoningStartedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionReasoningStartedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")
    ordinal: Annotated[int, Field(ge=0, le=9007199254740991)]
    native: SessionMessageNative | None = None


class SessionReasoningStarted(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.reasoning.started"] = "session.reasoning.started"
    durable: SessionReasoningStartedDurable
    location: LocationRef | None = None
    data: SessionReasoningStartedData


class SessionReasoningEndedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionReasoningEndedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")
    ordinal: Annotated[int, Field(ge=0, le=9007199254740991)]
    text: str
    native: SessionMessageNative | None = None


class SessionReasoningEnded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.reasoning.ended"] = "session.reasoning.ended"
    durable: SessionReasoningEndedDurable
    location: LocationRef | None = None
    data: SessionReasoningEndedData


class SessionToolInputStartedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionToolInputStartedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")
    id: str
    name: str


class SessionToolInputStarted(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.tool.input.started"] = "session.tool.input.started"
    durable: SessionToolInputStartedDurable
    location: LocationRef | None = None
    data: SessionToolInputStartedData


class SessionToolInputEndedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionToolInputEndedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")
    id: str
    text: str


class SessionToolInputEnded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.tool.input.ended"] = "session.tool.input.ended"
    durable: SessionToolInputEndedDurable
    location: LocationRef | None = None
    data: SessionToolInputEndedData


class SessionToolCalledDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionToolCalledData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")
    id: str
    input: dict[str, Any]
    executed: bool
    native: SessionMessageNative | None = None


class SessionToolCalled(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.tool.called"] = "session.tool.called"
    durable: SessionToolCalledDurable
    location: LocationRef | None = None
    data: SessionToolCalledData


class SessionToolDurableDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionToolDurableData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")
    id: str
    data: Any


class SessionToolDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.tool.durable"] = "session.tool.durable"
    durable: SessionToolDurableDurable
    location: LocationRef | None = None
    data: SessionToolDurableData


class SessionToolSuccessDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC3ea984aceae = 2


class ToolTextContent(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["text"] = "text"
    text: str


class ToolFileContent(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["file"] = "file"
    uri: str
    mime: str
    name: str | None = None


type ToolContent = Annotated[ToolTextContent | ToolFileContent, Field(discriminator="type")]


class SessionToolSuccessData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")
    id: str
    content: Annotated[list[ToolContent], Field(min_length=1)]
    metadata: dict[str, Any] | None = None
    executed: bool
    native: SessionMessageNative | None = None


class SessionToolSuccess(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.tool.success"] = "session.tool.success"
    durable: SessionToolSuccessDurable
    location: LocationRef | None = None
    data: SessionToolSuccessData


class SessionToolFailedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC3ea984aceae = 2


class SessionToolFailedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")
    id: str
    error: SessionStructuredError
    content: Annotated[list[ToolContent], Field(min_length=1)] | None = None
    metadata: dict[str, Any] | None = None
    executed: bool
    native: SessionMessageNative | None = None


class SessionToolFailed(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.tool.failed"] = "session.tool.failed"
    durable: SessionToolFailedDurable
    location: LocationRef | None = None
    data: SessionToolFailedData


class SessionRetryScheduledDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionRetryScheduledData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")
    attempt: Annotated[int, Field(gt=0, le=9007199254740991)]
    at: Annotated[int, Field(ge=0, le=9007199254740991)]
    error: SessionStructuredError


class SessionRetryScheduled(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.retry.scheduled"] = "session.retry.scheduled"
    durable: SessionRetryScheduledDurable
    location: LocationRef | None = None
    data: SessionRetryScheduledData


class SessionCompactionStartedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionCompactionStartedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    reason: Literal["auto", "manual"]
    input_id: SessionMessageID | None = Field(default=None, alias="inputID")


class SessionCompactionStarted(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.compaction.started"] = "session.compaction.started"
    durable: SessionCompactionStartedDurable
    location: LocationRef | None = None
    data: SessionCompactionStartedData


class SessionCompactionEndedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionCompactionEndedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    reason: Literal["auto", "manual"]
    model: ModelRef | None = None
    credential_id: CredentialID | None = Field(default=None, alias="credentialID")
    native: SessionMessageNative | None = None
    text: str
    cost: MoneyUSD | None = None
    tokens: TokenUsageInfo | None = None


class SessionCompactionEnded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.compaction.ended"] = "session.compaction.ended"
    durable: SessionCompactionEndedDurable
    location: LocationRef | None = None
    data: SessionCompactionEndedData


class SessionCompactionFailedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionCompactionFailedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    reason: Literal["auto", "manual"]
    error: SessionStructuredError
    input_id: SessionMessageID | None = Field(default=None, alias="inputID")
    cost: MoneyUSD | None = None
    tokens: TokenUsageInfo | None = None


class SessionCompactionFailed(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.compaction.failed"] = "session.compaction.failed"
    durable: SessionCompactionFailedDurable
    location: LocationRef | None = None
    data: SessionCompactionFailedData


class SessionRevertStagedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionRevert(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    message_id: SessionMessageID = Field(alias="messageID")
    part_id: str | None = Field(default=None, alias="partID")
    snapshot: SnapshotID | None = None
    files: list[FileDiffInfo] | None = None


class SessionRevertStagedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    revert: SessionRevert


class SessionRevertStaged(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.revert.staged"] = "session.revert.staged"
    durable: SessionRevertStagedDurable
    location: LocationRef | None = None
    data: SessionRevertStagedData


class SessionRevertClearedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionRevertClearedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")


class SessionRevertCleared(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.revert.cleared"] = "session.revert.cleared"
    durable: SessionRevertClearedDurable
    location: LocationRef | None = None
    data: SessionRevertClearedData


class SessionRevertCommittedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionRevertCommittedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    to: SessionMessageID


class SessionRevertCommitted(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.revert.committed"] = "session.revert.committed"
    durable: SessionRevertCommittedDurable
    location: LocationRef | None = None
    data: SessionRevertCommittedData


class SessionUsageRecordedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionUsageRecordedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    source: Literal["title", "compaction", "generate"]
    cost: MoneyUSD
    tokens: TokenUsageInfo


class SessionUsageRecorded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.usage.recorded"] = "session.usage.recorded"
    durable: SessionUsageRecordedDurable
    location: LocationRef | None = None
    data: SessionUsageRecordedData


class SessionMessageContentUpdatedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class SessionMessageAssistantText(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["text"] = "text"
    text: str
    native: SessionMessageNative | None = None


class SessionMessageAssistantReasoningTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float
    completed: float | None = None


class SessionMessageAssistantReasoning(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["reasoning"] = "reasoning"
    text: str
    native: SessionMessageNative | None = None
    time: SessionMessageAssistantReasoningTime | None = None


class SessionMessageToolStateStreaming(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["streaming"] = "streaming"
    input: str


class SessionMessageToolStateRunning(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["running"] = "running"
    input: dict[str, Any]
    metadata: dict[str, Any]
    data: Any = None


class SessionMessageToolStateCompleted(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["completed"] = "completed"
    input: dict[str, Any]
    content: Annotated[list[ToolContent], Field(min_length=1)]
    metadata: dict[str, Any] | None = None


class SessionMessageToolStateError(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["error"] = "error"
    input: dict[str, Any]
    error: SessionStructuredError
    content: Annotated[list[ToolContent], Field(min_length=1)] | None = None
    metadata: dict[str, Any] | None = None


class SessionMessageAssistantToolTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float
    ran: float | None = None
    completed: float | None = None


class SessionMessageAssistantTool(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["tool"] = "tool"
    id: str
    name: str
    executed: bool | None = None
    native: SessionMessageNative | None = None
    state: Annotated[
        SessionMessageToolStateStreaming
        | SessionMessageToolStateRunning
        | SessionMessageToolStateCompleted
        | SessionMessageToolStateError,
        Field(discriminator="status"),
    ]
    time: SessionMessageAssistantToolTime


type SessionMessageAssistantContentEncoded = Annotated[
    SessionMessageAssistantText | SessionMessageAssistantReasoning | SessionMessageAssistantTool,
    Field(discriminator="type"),
]


class SessionMessageContentUpdatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    message_id: SessionMessageID = Field(alias="messageID")
    content: list[SessionMessageAssistantContentEncoded]


class SessionMessageContentUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.message.content.updated"] = "session.message.content.updated"
    durable: SessionMessageContentUpdatedDurable
    location: LocationRef | None = None
    data: SessionMessageContentUpdatedData


type SessionEventDurable = Annotated[
    SessionCreated
    | SessionAgentSelected
    | SessionModelSelected
    | SessionMoved
    | SessionRenamed
    | SessionMetadataUpdated
    | SessionPermissions
    | SessionViewed
    | SessionArchived
    | SessionUnarchived
    | SessionDeleted
    | SessionForked
    | SessionInboxDelivered
    | SessionInboxEnqueued
    | SessionInboxCancelled
    | SessionInboxDeliveryChanged
    | SessionExecutionStarted
    | SessionExecutionSucceeded
    | SessionExecutionFailed
    | SessionExecutionInterrupted
    | SessionInstructionsUpdated
    | SessionSynthetic
    | SessionSkillActivated
    | SessionShellStarted
    | SessionShellEnded
    | SessionStepStarted
    | SessionStepFirstToken
    | SessionStepStreamed
    | SessionStepEnded
    | SessionStepFailed
    | SessionTextStarted
    | SessionTextEnded
    | SessionReasoningStarted
    | SessionReasoningEnded
    | SessionToolInputStarted
    | SessionToolInputEnded
    | SessionToolCalled
    | SessionToolDurable
    | SessionToolSuccess
    | SessionToolFailed
    | SessionRetryScheduled
    | SessionCompactionStarted
    | SessionCompactionEnded
    | SessionCompactionFailed
    | SessionRevertStaged
    | SessionRevertCleared
    | SessionRevertCommitted
    | SessionUsageRecorded
    | SessionMessageContentUpdated,
    Field(discriminator="type"),
]


class SessionInboxCompactionTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float


class SessionInboxCompaction(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: SessionMessageID
    session_id: SessionID = Field(alias="sessionID")
    time: SessionInboxCompactionTime
    type: Literal["compaction"] = "compaction"
    payload: SessionInboxCompactionPayload
    delivery: SessionInboxDelivery


class SessionInboxUserTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float


class SessionInboxUser(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: SessionMessageID
    session_id: SessionID = Field(alias="sessionID")
    time: SessionInboxUserTime
    type: Literal["user"] = "user"
    payload: SessionInboxUserPayload
    delivery: SessionInboxDelivery


class SessionInboxSyntheticTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float


class SessionInboxSynthetic(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: SessionMessageID
    session_id: SessionID = Field(alias="sessionID")
    time: SessionInboxSyntheticTime
    type: Literal["synthetic"] = "synthetic"
    payload: SessionInboxSyntheticPayload
    delivery: SessionInboxDelivery


class SessionInboxMoveTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float


class SessionInboxMovePayload(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    project_id: ProjectID = Field(alias="projectID")
    subpath: RelativePath | None = None
    location: LocationPublicRef


class SessionInboxMove(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: SessionMessageID
    session_id: SessionID = Field(alias="sessionID")
    time: SessionInboxMoveTime
    type: Literal["move"] = "move"
    delivery: SessionInboxDelivery
    payload: SessionInboxMovePayload


type SessionInboxInfo = Annotated[
    SessionInboxUser | SessionInboxSynthetic | SessionInboxCompaction | SessionInboxMove,
    Field(discriminator="type"),
]


class SessionInfoFork(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    boundary: SessionForkBoundary


class SessionInfoTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float
    updated: float
    busy: float | None = None
    idle: float | None = None
    viewed: float | None = None
    archived: float | None = None


class SessionInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: SessionID
    parent_id: SessionID | None = Field(default=None, alias="parentID")
    fork: SessionInfoFork | None = None
    project_id: ProjectID = Field(alias="projectID")
    agent: AgentID | None = None
    model: ModelRef | None = None
    cost: MoneyUSD
    tokens: TokenUsageInfo
    outcome: Literal["succeeded", "failed", "interrupted"] | None = None
    time: SessionInfoTime
    title: str | None = None
    subpath: RelativePath | None = None
    metadata: SessionMetadata | None = None
    permissions: PermissionRuleset | None = None
    revert: SessionRevert | None = None
    location: LocationPublicRef


class SessionMessageAgentSelectedTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float


class SessionMessageAgentSelected(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: SessionMessageID
    metadata: dict[str, Any] | None = None
    time: SessionMessageAgentSelectedTime
    type: Literal["agent-switched"] = "agent-switched"
    agent: AgentID
    previous: AgentID | None = None


class SessionMessageAssistantTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    created: float
    first_token: float | None = Field(default=None, alias="firstToken")
    streamed: float | None = None
    completed: float | None = None


class SessionMessageAssistantSnapshot(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    start: SnapshotID | None = None
    end: SnapshotID | None = None
    files: list[RelativePath] | None = None


class SessionMessageAssistantRetry(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    attempt: Annotated[int, Field(gt=0, le=9007199254740991)]
    at: float
    error: SessionStructuredError


class SessionMessageAssistant(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: SessionMessageID
    metadata: dict[str, Any] | None = None
    time: SessionMessageAssistantTime
    type: Literal["assistant"] = "assistant"
    agent: AgentID
    model: ModelRef
    credential_id: CredentialID | None = Field(default=None, alias="credentialID")
    content: list[
        Annotated[
            SessionMessageAssistantText
            | SessionMessageAssistantReasoning
            | SessionMessageAssistantTool,
            Field(discriminator="type"),
        ]
    ]
    snapshot: SessionMessageAssistantSnapshot | None = None
    finish: Literal["stop", "length", "tool-calls", "content-filter", "error", "unknown"] | None = (
        None
    )
    raw_finish: str | None = Field(default=None, alias="rawFinish")
    native: SessionMessageNative | None = None
    cost: MoneyUSD | None = None
    tokens: TokenUsageInfo | None = None
    error: SessionStructuredError | None = None
    retry: SessionMessageAssistantRetry | None = None


class SessionMessageCompactionRunningTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float


class SessionMessageCompactionRunning(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["compaction"] = "compaction"
    id: SessionMessageID
    metadata: dict[str, Any] | None = None
    time: SessionMessageCompactionRunningTime
    status: Literal["running"] = "running"
    reason: Literal["auto", "manual"]
    summary: str


class SessionMessageCompactionCompletedTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float


class SessionMessageCompactionCompleted(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    type: Literal["compaction"] = "compaction"
    id: SessionMessageID
    metadata: dict[str, Any] | None = None
    time: SessionMessageCompactionCompletedTime
    status: Literal["completed"] = "completed"
    reason: Literal["auto", "manual"]
    model: ModelRef | None = None
    credential_id: CredentialID | None = Field(default=None, alias="credentialID")
    native: SessionMessageNative | None = None
    summary: str
    cost: MoneyUSD | None = None
    tokens: TokenUsageInfo | None = None


class SessionMessageCompactionFailedTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float


class SessionMessageCompactionFailed(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["compaction"] = "compaction"
    id: SessionMessageID
    metadata: dict[str, Any] | None = None
    time: SessionMessageCompactionFailedTime
    status: Literal["failed"] = "failed"
    reason: Literal["auto", "manual"]
    error: SessionStructuredError
    cost: MoneyUSD | None = None
    tokens: TokenUsageInfo | None = None


type SessionMessageCompaction = Annotated[
    SessionMessageCompactionRunning
    | SessionMessageCompactionCompleted
    | SessionMessageCompactionFailed,
    Field(discriminator="status"),
]


class SessionMessageIdleTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float


class SessionMessageIdle(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: SessionMessageID
    metadata: dict[str, Any] | None = None
    time: SessionMessageIdleTime
    type: Literal["idle"] = "idle"
    outcome: Literal["succeeded", "failed", "interrupted"]
    error: SessionStructuredError | None = None


class SessionMessageModelSelectedTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float


class SessionMessageModelSelected(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: SessionMessageID
    metadata: dict[str, Any] | None = None
    time: SessionMessageModelSelectedTime
    type: Literal["model-switched"] = "model-switched"
    model: ModelRef
    previous: ModelRef | None = None


class SessionMessageLocationSwitchedTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float


class SessionMessageLocationSwitchedPrevious(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    location: LocationPublicRef
    project_id: ProjectID | None = Field(default=None, alias="projectID")
    subpath: RelativePath | None = None


class SessionMessageLocationSwitched(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: SessionMessageID
    metadata: dict[str, Any] | None = None
    time: SessionMessageLocationSwitchedTime
    type: Literal["location-switched"] = "location-switched"
    project_id: ProjectID | None = Field(default=None, alias="projectID")
    subpath: RelativePath | None = None
    location: LocationPublicRef
    previous: SessionMessageLocationSwitchedPrevious | None = None


class SessionMessageUserTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float


class SessionMessageUser(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: SessionMessageID
    metadata: dict[str, Any] | None = None
    time: SessionMessageUserTime
    text: str
    files: list[PromptFileAttachment] | None = None
    agents: list[PromptAgentAttachment] | None = None
    skills: list[PromptSkillAttachment] | None = None
    type: Literal["user"] = "user"


class SessionMessageSyntheticTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float


class SessionMessageSynthetic(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: SessionMessageID
    metadata: dict[str, Any] | None = None
    time: SessionMessageSyntheticTime
    text: str
    description: str | None = None
    type: Literal["synthetic"] = "synthetic"


class SessionMessageSystemTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float


class SessionMessageSystem(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: SessionMessageID
    metadata: dict[str, Any] | None = None
    time: SessionMessageSystemTime
    type: Literal["system"] = "system"
    text: str
    description: str | None = None


class SessionMessageSkillTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float


class SessionMessageSkill(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: SessionMessageID
    metadata: dict[str, Any] | None = None
    time: SessionMessageSkillTime
    type: Literal["skill"] = "skill"
    skill: SkillID
    name: SkillName
    text: str


class SessionMessageShellTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float
    completed: float | None = None


class SessionMessageShellOutput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    output: str
    cursor: Annotated[int, Field(ge=0, le=9007199254740991)]
    size: Annotated[int, Field(ge=0, le=9007199254740991)]
    truncated: bool


class SessionMessageShell(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: SessionMessageID
    metadata: dict[str, Any] | None = None
    time: SessionMessageShellTime
    type: Literal["shell"] = "shell"
    shell_id: ShellID = Field(alias="shellID")
    command: str
    status: Literal["running", "exited", "timeout", "killed"]
    exit: float | Literal["Infinity", "-Infinity", "NaN"] | None = None
    output: SessionMessageShellOutput | None = None


type SessionMessageInfo = (
    SessionMessageAgentSelected
    | SessionMessageModelSelected
    | SessionMessageLocationSwitched
    | SessionMessageUser
    | SessionMessageSynthetic
    | SessionMessageSystem
    | SessionMessageSkill
    | SessionMessageShell
    | SessionMessageAssistant
    | SessionMessageCompaction
    | SessionMessageIdle
)


class SessionActive(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["running"] = "running"


class SessionAssetCounts(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    image: float
    video: float
    audio: float
    document: float


type SessionAssetSource = Literal["user", "tool", "generated", "reply", "written"]
"""Where it came from: a user attachment (inline, or sent as a path), a tool's output (a file it returned, or a document the read tool read), an image or video generation, a file a finished reply names, or a file the write tool wrote."""

type SessionAssetType = Literal["image", "video", "audio", "document"]
"""document is a PDF, office, iWork, OpenDocument, EPUB, RTF or ZIP file. Text files, as Markdown, plain text and code, are not assets."""


class SessionAssetTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    created: float = Field(description="When the message that shows it was created.")
    updated: float = Field(description="When the index last changed this row.")


class SessionAssetInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: str = Field(
        description="Stable for the same message and slot: <messageID>:file:<index>, <messageID>:attachment:<index>, <messageID>:tool:<callID>:<index>, <messageID>:read:<callID>, <messageID>:generated:<index>, <messageID>:text:<part>:<index> (counted from 0 among the reply's text parts and the files each names) or <messageID>:written:<callID>. Nested read and written slots append :<index> for the call within execute.",
    )
    session_id: SessionID = Field(alias="sessionID")
    message_id: SessionMessageID = Field(alias="messageID")
    call_id: str | None = Field(
        default=None, alias="callID", description="The tool call that produced it."
    )
    source: SessionAssetSource
    type: SessionAssetType
    mime: str
    name: str | None = None
    key: str = Field(
        description="The same for every appearance of one file: file:<environmentID>:<path> for a file on disk, sha256:<hex> for bytes with no file behind them.",
    )
    blob_id: BlobID | None = Field(default=None, alias="blobID")
    path: str | None = Field(
        default=None,
        description="The file's absolute path in its environment. When both are set, the file is current and blobID holds the bytes as they were shown.",
    )
    environment_id: str | None = Field(
        default=None,
        alias="environmentID",
        description="Where path is: local for the server's own disk, or a workspace or paired machine ID.",
    )
    bytes: float | None = None
    size: BlobSize | None = None
    duration_ms: float | None = Field(default=None, alias="durationMs")
    text: str | None = Field(
        default=None,
        description="How a reply named the file, as written, so a client can place it under the text that names it.",
    )
    time: SessionAssetTime


type SessionAssetListCursor = str
"""Opaque pagination cursor returned as cursor.next in the previous response."""


class SessionAssetListResponseCursor(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    next: SessionAssetListCursor | None = None


class SessionAssetListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: list[SessionAssetInfo]
    cursor: SessionAssetListResponseCursor
    counts: SessionAssetCounts | None = None


type SessionAssetOrder = Literal["asc", "desc"]


class SessionBusyErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["SessionBusyError"] = Field(default="SessionBusyError", alias="_tag")
    session_id: str = Field(alias="sessionID")
    message: str


type SessionContextUsageBucketID = Literal[
    "codemode",
    "files",
    "shell",
    "agents",
    "media",
    "compaction",
    "notices",
    "skills",
    "agents_global",
    "agents_local",
    "mcp",
    "cm_catalog",
    "baseline",
    "reasoning",
    "chat",
]

type SessionContextUsageItemRefKind = Literal[
    "system", "tools", "instruction", "message", "part", "compaction"
]


class SessionContextUsageItemRef(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    kind: SessionContextUsageItemRefKind
    source: str | None = None
    message_id: SessionMessageID | None = Field(default=None, alias="messageID")
    part_id: str | None = Field(default=None, alias="partID")
    index: Annotated[int, Field(ge=0, le=9007199254740991)] | None = None
    name: str | None = None
    tool_name: str | None = Field(default=None, alias="toolName")


class SessionContextUsageBucketItem(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: str
    label: str
    tokens: Annotated[int, Field(ge=0, le=9007199254740991)]
    chars: Annotated[int, Field(ge=0, le=9007199254740991)]
    ref: SessionContextUsageItemRef | None = None
    in_tok: Annotated[int, Field(ge=0, le=9007199254740991)] | None = Field(
        default=None, alias="inTok"
    )
    out_tok: Annotated[int, Field(ge=0, le=9007199254740991)] | None = Field(
        default=None, alias="outTok"
    )


class SessionContextUsageBucket(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: SessionContextUsageBucketID
    tokens: Annotated[int, Field(ge=0, le=9007199254740991)]
    count: Annotated[int, Field(ge=0, le=9007199254740991)]
    items: list[SessionContextUsageBucketItem]
    in_tok: Annotated[int, Field(ge=0, le=9007199254740991)] | None = Field(
        default=None, alias="inTok"
    )
    out_tok: Annotated[int, Field(ge=0, le=9007199254740991)] | None = Field(
        default=None, alias="outTok"
    )


class SessionContextUsageCacheTokens(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    input: Annotated[int, Field(ge=0, le=9007199254740991)]
    cache_read: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(alias="cacheRead")
    cache_write: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(alias="cacheWrite")


class SessionContextUsageCache(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    last: SessionContextUsageCacheTokens
    session: SessionContextUsageCacheTokens
    misses: Annotated[int, Field(ge=0, le=9007199254740991)]


class SessionContextUsageWindow(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    measured: Annotated[int, Field(ge=0, le=9007199254740991)]
    limit: Annotated[int, Field(ge=0, le=9007199254740991)]
    compaction_trigger: Annotated[int, Field(ge=0, le=9007199254740991)] | None = Field(
        default=None, alias="compactionTrigger"
    )
    reserve: Annotated[int, Field(ge=0, le=9007199254740991)] | None = None
    last_output: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(alias="lastOutput")
    last_reasoning: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(alias="lastReasoning")
    model: ModelRef | None = None


class SessionContextUsageMediaDim(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    width: Annotated[int, Field(ge=0, le=9007199254740991)]
    height: Annotated[int, Field(ge=0, le=9007199254740991)]
    mime: str


class SessionContextUsageMedia(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    count: Annotated[int, Field(ge=0, le=9007199254740991)]
    bytes: Annotated[int, Field(ge=0, le=9007199254740991)]
    dims: list[SessionContextUsageMediaDim] | None = None


type SessionContextUsagePromptSource = Literal["live", "estimated"]


class SessionContextUsagePromptPart(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    label: str
    source: str
    chars: Annotated[int, Field(ge=0, le=9007199254740991)]
    tokens: Annotated[int, Field(ge=0, le=9007199254740991)]
    text: str | None = None


class SessionContextUsagePrompt(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    source: SessionContextUsagePromptSource
    system: list[SessionContextUsagePromptPart]
    tools: list[SessionContextUsagePromptPart]


class SessionContextUsageStep(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    seq: Annotated[int, Field(ge=0, le=9007199254740991)]
    message_id: SessionMessageID = Field(alias="messageID")
    prompt: Annotated[int, Field(ge=0, le=9007199254740991)]
    input: Annotated[int, Field(ge=0, le=9007199254740991)]
    output: Annotated[int, Field(ge=0, le=9007199254740991)]
    reasoning: Annotated[int, Field(ge=0, le=9007199254740991)]
    cache_read: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(alias="cacheRead")
    cache_write: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(alias="cacheWrite")
    delta: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)]
    primary: SessionContextUsageBucketID | None = None
    label: str


class SessionContextUsageInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    through_seq: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(alias="throughSeq")
    compacted: bool
    compaction_count: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(
        alias="compactionCount"
    )
    estimated_total: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(
        alias="estimatedTotal"
    )
    window: SessionContextUsageWindow
    cache: SessionContextUsageCache
    media: SessionContextUsageMedia
    prompt: SessionContextUsagePrompt
    buckets: list[SessionContextUsageBucket]
    steps: list[SessionContextUsageStep]


type SessionContextUsageRawSlot = Literal["system", "tools", "messages"]

type SessionContextUsageRawRole = Literal["system", "tools", "user", "assistant", "tool"]


class SessionContextUsageRawPart(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    index: Annotated[int, Field(ge=0, le=9007199254740991)]
    slot: SessionContextUsageRawSlot
    wire: str
    role: SessionContextUsageRawRole
    category: SessionContextUsageBucketID
    title: str
    chars: Annotated[int, Field(ge=0, le=9007199254740991)]
    tokens: Annotated[int, Field(ge=0, le=9007199254740991)]
    offset_tokens: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(alias="offsetTokens")
    meta: str | None = None
    ref: SessionContextUsageItemRef | None = None
    text: str | None = None


class SessionContextUsageRawInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    through_seq: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(alias="throughSeq")
    source: SessionContextUsagePromptSource
    model: ModelRef | None = None
    measured_prompt: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(
        alias="measuredPrompt"
    )
    parts: list[SessionContextUsageRawPart]


class SessionGenerateResponseData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    text: str
    tokens: TokenUsageInfo
    cost: MoneyUSD


class SessionGenerateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: SessionGenerateResponseData


class SessionInterruptResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    interrupted: bool = Field(
        description="Whether an active execution owned by this OpenCode process was interrupted."
    )


type SessionLogItem = SessionEventDurable | EventLogSynced

type SessionLogItemEncoded = str


class SessionMessagesResponseCursor(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    previous: str | None = None
    next: str | None = None


class SessionMessagesResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: list[SessionMessageInfo]
    cursor: SessionMessagesResponseCursor


class SessionNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["SessionNotFoundError"] = Field(default="SessionNotFoundError", alias="_tag")
    session_id: str = Field(alias="sessionID")
    message: str


class SessionStatsActivity(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    date: str
    steps: Annotated[int, Field(ge=0, le=9007199254740991)]


class SessionStatsInfoRange(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    from_: float = Field(alias="from")
    to: float


class SessionStatsToolsNone(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    mode: Literal["none"] = "none"


class SessionStatsToolTotals(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    calls: Annotated[int, Field(ge=0, le=9007199254740991)]
    succeeded: Annotated[int, Field(ge=0, le=9007199254740991)]
    failed: Annotated[int, Field(ge=0, le=9007199254740991)]
    unfinished: Annotated[int, Field(ge=0, le=9007199254740991)]


class SessionStatsToolsSummary(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    mode: Literal["summary"] = "summary"
    totals: SessionStatsToolTotals


class SessionStatsToolUsage(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    name: str
    calls: Annotated[int, Field(ge=0, le=9007199254740991)]
    succeeded: Annotated[int, Field(ge=0, le=9007199254740991)]
    failed: Annotated[int, Field(ge=0, le=9007199254740991)]
    unfinished: Annotated[int, Field(ge=0, le=9007199254740991)]
    duration_p50: float | None = Field(default=None, alias="durationP50")


class SessionStatsToolsDetail(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    mode: Literal["detail"] = "detail"
    totals: SessionStatsToolTotals
    usage: list[SessionStatsToolUsage]


type SessionStatsTools = Annotated[
    SessionStatsToolsNone | SessionStatsToolsSummary | SessionStatsToolsDetail,
    Field(discriminator="mode"),
]


class SessionStatsModelUsage(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    model: ModelRef
    steps: Annotated[int, Field(ge=0, le=9007199254740991)]
    tokens: TokenUsageInfo
    cost: MoneyUSD


class SessionStatsInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    range: SessionStatsInfoRange
    sessions: Annotated[int, Field(ge=0, le=9007199254740991)]
    subagents: Annotated[int, Field(ge=0, le=9007199254740991)]
    prompts: Annotated[int, Field(ge=0, le=9007199254740991)]
    steps: Annotated[int, Field(ge=0, le=9007199254740991)]
    tokens: TokenUsageInfo
    cost: MoneyUSD
    tools: SessionStatsTools
    active_days: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(alias="activeDays")
    streak: Annotated[int, Field(ge=0, le=9007199254740991)]
    activity: list[SessionStatsActivity]
    models: list[SessionStatsModelUsage]


class SessionStatusIdle(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["idle"] = "idle"


class SessionStatusRetryAction(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    reason: str
    provider: str
    title: str
    message: str
    label: str
    link: str | None = None


class SessionStatusRetry(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["retry"] = "retry"
    attempt: Annotated[int, Field(ge=0, le=9007199254740991)]
    message: str
    action: SessionStatusRetryAction | None = None
    next: Annotated[int, Field(ge=0, le=9007199254740991)]


class SessionStatusBusy(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["busy"] = "busy"


type SessionStatus = Annotated[
    SessionStatusIdle | SessionStatusRetry | SessionStatusBusy, Field(discriminator="type")
]


class SessionStatusUpdatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    status: SessionStatus


class SessionStatusUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.status"] = "session.status"
    location: LocationRef | None = None
    data: SessionStatusUpdatedData


class SessionTransferData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    info: SessionInfo
    messages: list[SessionMessageInfo]


type SessionsCursor = str
"""Opaque pagination cursor returned as cursor.previous or cursor.next in the previous response."""


class SessionsResponseCursor(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    previous: SessionsCursor | None = None
    next: SessionsCursor | None = None


class SessionsResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: list[SessionInfo]
    cursor: SessionsResponseCursor


class ShellNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["ShellNotFoundError"] = Field(default="ShellNotFoundError", alias="_tag")
    id: str
    message: str


class SkillInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: SkillID
    name: SkillName
    description: str | None = None
    autoinvoke: bool | None = None
    path: AbsolutePath
    content: str = Field(
        description="The SKILL.md body. Empty for a skill whose body loads on demand, such as an MCP skill.",
    )


class SkillLoadErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["SkillLoadError"] = Field(default="SkillLoadError", alias="_tag")
    skill: SkillID
    message: str


class SkillNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["SkillNotFoundError"] = Field(default="SkillNotFoundError", alias="_tag")
    skill: SkillID
    message: str


type SpaceName = Annotated[str, Field(pattern="^[A-Za-z0-9._-]{1,128}$")]
"""Client-chosen namespace: 1-128 letters, digits, '.', '_' or '-'."""

type SpaceKey = Annotated[str, Field(min_length=1, max_length=1024)]

type SpaceValue = str


class SpaceChange(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    space: SpaceName
    key: SpaceKey
    value: SpaceValue | None


type SpaceCursor = str
"""Covers this write and every change of the space before it."""

type SpaceCursor1 = str

type SpaceCursor2 = str
"""Covers every change up to this page; save it to subscribe or sync from."""

type SpaceEpoch = str

type SpaceRevision = Annotated[int, Field(ge=0, le=9007199254740991)]


class SpaceEntry(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    key: SpaceKey
    value: SpaceValue


class SpaceDelta(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["delta"] = "delta"
    space: SpaceName
    epoch: SpaceEpoch
    revision: SpaceRevision
    entries: list[SpaceEntry]
    cursor: SpaceCursor2
    next: SpaceCursor1 | None = None
    deleted: list[SpaceKey]


class SpaceSnapshot(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["snapshot"] = "snapshot"
    space: SpaceName
    epoch: SpaceEpoch
    revision: SpaceRevision
    entries: list[SpaceEntry]
    cursor: SpaceCursor2
    next: SpaceCursor1 | None = None


type SpacePage = Annotated[SpaceSnapshot | SpaceDelta, Field(discriminator="type")]


class UnauthorizedErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["UnauthorizedError"] = Field(default="UnauthorizedError", alias="_tag")
    message: str


class UnknownErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["UnknownError"] = Field(default="UnknownError", alias="_tag")
    message: str
    ref: str | None = None


class UnsupportedModelErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["UnsupportedModelError"] = Field(default="UnsupportedModelError", alias="_tag")
    provider_id: str = Field(alias="providerID")
    model_id: str = Field(alias="modelID")
    capability: str
    message: str


class UsageLimitsBudgetModel(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    provider_id: ProviderID = Field(alias="providerID")
    model_id: str = Field(alias="modelID")
    name: str
    spent: MoneyUSD | None = None


class UsageLimitsBudget(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: str
    limit: MoneyUSD
    spent: MoneyUSD
    scope: Literal["each", "combined"]
    per: Literal["set", "model"]
    coverage: Literal["all", "models"]
    models: list[UsageLimitsBudgetModel]
    vendors: list[str]
    input_price_at_least: MoneyUSDPerMillionTokens | None = Field(
        default=None, alias="inputPriceAtLeast"
    )
    picked: bool
    shared: bool
    resets_at: float = Field(alias="resetsAt", description="Milliseconds since the Unix epoch")


class UsageLimitsMeter(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    percent: Annotated[float, Field(ge=0, le=100)]
    limited: bool
    resets_at: float = Field(alias="resetsAt", description="Milliseconds since the Unix epoch")


class UsageLimitsGo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    rolling: UsageLimitsMeter
    weekly: UsageLimitsMeter
    monthly: UsageLimitsMeter


class UsageLimitsInfoWorkspace(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: str
    name: str | None = None
    usage_url: str = Field(alias="usageURL")


class UsageLimitsInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    workspace: UsageLimitsInfoWorkspace
    go: UsageLimitsGo | None = None
    budgets: list[UsageLimitsBudget]


class LocationShutdown(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["location.shutdown"] = "location.shutdown"
    location: LocationRef | None = None
    data: Any


class ModelsDevRefreshed(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["models-dev.refreshed"] = "models-dev.refreshed"
    location: LocationRef | None = None
    data: Any


class CredentialUpdatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    integration_id: IntegrationID = Field(alias="integrationID")
    credential_id: CredentialID = Field(alias="credentialID")


class CredentialUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["credential.updated"] = "credential.updated"
    location: LocationRef | None = None
    data: CredentialUpdatedData


class CredentialSwitchedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    integration_id: IntegrationID = Field(alias="integrationID")
    credential_id: CredentialID | None = Field(alias="credentialID")


class CredentialSwitched(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["credential.switched"] = "credential.switched"
    location: LocationRef | None = None
    data: CredentialSwitchedData


class IntegrationUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["integration.updated"] = "integration.updated"
    location: LocationRef | None = None
    data: Any


class ProviderUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["provider.updated"] = "provider.updated"
    location: LocationRef | None = None
    data: Any


class ModelUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["model.updated"] = "model.updated"
    location: LocationRef | None = None
    data: Any


class AgentUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["agent.updated"] = "agent.updated"
    location: LocationRef | None = None
    data: Any


class SessionUsageUpdatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    cost: MoneyUSD
    tokens: TokenUsageInfo


class SessionUsageUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.usage.updated"] = "session.usage.updated"
    location: LocationRef | None = None
    data: SessionUsageUpdatedData


class SessionTextDeltaData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")
    ordinal: Annotated[int, Field(ge=0, le=9007199254740991)]
    delta: str


class SessionTextDelta(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.text.delta"] = "session.text.delta"
    location: LocationRef | None = None
    data: SessionTextDeltaData


class SessionReasoningDeltaData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")
    ordinal: Annotated[int, Field(ge=0, le=9007199254740991)]
    delta: str


class SessionReasoningDelta(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.reasoning.delta"] = "session.reasoning.delta"
    location: LocationRef | None = None
    data: SessionReasoningDeltaData


class SessionToolInputDeltaData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")
    id: str
    delta: str


class SessionToolInputDelta(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.tool.input.delta"] = "session.tool.input.delta"
    location: LocationRef | None = None
    data: SessionToolInputDeltaData


class SessionToolProgressData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    assistant_message_id: SessionMessageID = Field(alias="assistantMessageID")
    id: str
    metadata: dict[str, Any]


class SessionToolProgress(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.tool.progress"] = "session.tool.progress"
    location: LocationRef | None = None
    data: SessionToolProgressData


class SessionCompactionDeltaData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    text: str


class SessionCompactionDelta(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.compaction.delta"] = "session.compaction.delta"
    location: LocationRef | None = None
    data: SessionCompactionDeltaData


class FilesystemChangedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    file: str
    event: Literal["add", "change", "unlink"]


class FilesystemChanged(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["filesystem.changed"] = "filesystem.changed"
    location: LocationRef | None = None
    data: FilesystemChangedData


class ReferenceUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["reference.updated"] = "reference.updated"
    location: LocationRef | None = None
    data: Any


class PermissionAskedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: PermissionID
    session_id: SessionID = Field(alias="sessionID")
    action: str
    resources: list[str]
    save: list[str] | None = None
    metadata: dict[str, Any] | None = None
    source: PermissionSource | None = None
    message: str | None = None


class PermissionAsked(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["permission.asked"] = "permission.asked"
    location: LocationRef | None = None
    data: PermissionAskedData


class PermissionRepliedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    request_id: PermissionID = Field(alias="requestID")
    reply: PermissionReply


class PermissionReplied(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["permission.replied"] = "permission.replied"
    location: LocationRef | None = None
    data: PermissionRepliedData


class PluginUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["plugin.updated"] = "plugin.updated"
    location: LocationRef | None = None
    data: Any


class ProjectUpdatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: ProjectID
    canonical: AbsolutePath
    vcs: ProjectVcs | None = None
    name: str | None = None
    icon: ProjectIcon | None = None
    commands: ProjectCommands | None = None
    time: ProjectTime
    sandboxes: list[str]


class ProjectUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["project.updated"] = "project.updated"
    location: LocationRef | None = None
    data: ProjectUpdatedData


class WorktreeUpdatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    project_id: ProjectID = Field(alias="projectID")


class WorktreeUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["worktree.updated"] = "worktree.updated"
    location: LocationRef | None = None
    data: WorktreeUpdatedData


class WorktreeResolvedDurable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    aggregate_id: str = Field(alias="aggregateID")
    seq: EventSeq
    version: EventVersionEncodedC77c5abcb68d = 1


class WorktreeResolvedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    project_id: ProjectID = Field(alias="projectID")
    directory: AbsolutePath
    previous: ProjectID
    adopted: list[ProjectID] | None = None


class WorktreeResolved(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["worktree.resolved"] = "worktree.resolved"
    durable: WorktreeResolvedDurable
    location: LocationRef | None = None
    data: WorktreeResolvedData


class CommandUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["command.updated"] = "command.updated"
    location: LocationRef | None = None
    data: Any


class ConfigUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["config.updated"] = "config.updated"
    location: LocationRef | None = None
    data: Any


class SkillUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["skill.updated"] = "skill.updated"
    location: LocationRef | None = None
    data: Any


class PtyCreatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    info: Pty


class PtyCreated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["pty.created"] = "pty.created"
    location: LocationRef | None = None
    data: PtyCreatedData


class PtyUpdatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    info: Pty


class PtyUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["pty.updated"] = "pty.updated"
    location: LocationRef | None = None
    data: PtyUpdatedData


class PtyExitedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: PtyID
    exit_code: Annotated[int, Field(ge=0, le=9007199254740991)] = Field(alias="exitCode")


class PtyExited(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["pty.exited"] = "pty.exited"
    location: LocationRef | None = None
    data: PtyExitedData


class PtyDeletedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: PtyID


class PtyDeleted(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["pty.deleted"] = "pty.deleted"
    location: LocationRef | None = None
    data: PtyDeletedData


class PersistentPtyAddedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    terminal: PersistentPtyInfo


class PersistentPtyAdded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["persistent-pty.added"] = "persistent-pty.added"
    location: LocationRef | None = None
    data: PersistentPtyAddedData


class PersistentPtyRemovedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    pty_id: PtyID = Field(alias="ptyID")


class PersistentPtyRemoved(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["persistent-pty.removed"] = "persistent-pty.removed"
    location: LocationRef | None = None
    data: PersistentPtyRemovedData


class PersistentPtyUpdatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    terminal: PersistentPtyInfo


class PersistentPtyUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["persistent-pty.updated"] = "persistent-pty.updated"
    location: LocationRef | None = None
    data: PersistentPtyUpdatedData


class ShellCreatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    info: ShellInfo


class ShellCreated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["shell.created"] = "shell.created"
    location: LocationRef | None = None
    data: ShellCreatedData


class ShellExitedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: ShellID
    exit: float | None = None
    status: Literal["running", "exited", "timeout", "killed"]


class ShellExited(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["shell.exited"] = "shell.exited"
    location: LocationRef | None = None
    data: ShellExitedData


class ShellDeletedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: ShellID


class ShellDeleted(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["shell.deleted"] = "shell.deleted"
    location: LocationRef | None = None
    data: ShellDeletedData


class ExperimentalJobUpdatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    info: JobInfo


class ExperimentalJobUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["experimental.job.updated"] = "experimental.job.updated"
    location: LocationRef | None = None
    data: ExperimentalJobUpdatedData


class FormCreatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    form: FormInfo1


class FormCreated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["form.created"] = "form.created"
    location: LocationRef | None = None
    data: FormCreatedData


class FormRepliedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: FormID
    session_id: str = Field(alias="sessionID")
    answer: FormAnswer1


class FormReplied(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["form.replied"] = "form.replied"
    location: LocationRef | None = None
    data: FormRepliedData


class FormCancelledData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: FormID
    session_id: str = Field(alias="sessionID")


class FormCancelled(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["form.cancelled"] = "form.cancelled"
    location: LocationRef | None = None
    data: FormCancelledData


class WebsearchUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["websearch.updated"] = "websearch.updated"
    location: LocationRef | None = None
    data: Any


class ExperimentalPushUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["experimental.push.updated"] = "experimental.push.updated"
    location: LocationRef | None = None
    data: Any


class ArtifactUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["artifact.updated"] = "artifact.updated"
    location: LocationRef | None = None
    data: Any


class SessionAssetAddedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    asset: SessionAssetInfo


class SessionAssetAdded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.asset.added"] = "session.asset.added"
    location: LocationRef | None = None
    data: SessionAssetAddedData


class SessionAssetUpdatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    asset: SessionAssetInfo


class SessionAssetUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.asset.updated"] = "session.asset.updated"
    location: LocationRef | None = None
    data: SessionAssetUpdatedData


class SessionAssetRemovedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    asset_id: str = Field(alias="assetID")


class SessionAssetRemoved(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.asset.removed"] = "session.asset.removed"
    location: LocationRef | None = None
    data: SessionAssetRemovedData


class EnvSecretUpdatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    name: EnvSecretName
    scope: EnvSecretScope
    project_id: ProjectID | None = Field(default=None, alias="projectID")


class EnvSecretUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["env_secret.updated"] = "env_secret.updated"
    location: LocationRef | None = None
    data: EnvSecretUpdatedData


class SessionIdleData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")


class SessionIdle(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["session.idle"] = "session.idle"
    location: LocationRef | None = None
    data: SessionIdleData


class TuiPromptAppendData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    text: str


class TuiPromptAppend(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["tui.prompt.append"] = "tui.prompt.append"
    location: LocationRef | None = None
    data: TuiPromptAppendData


class TuiCommandExecuteData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    command: (
        Literal[
            "session.list",
            "session.new",
            "session.interrupt",
            "session.background",
            "session.compact",
            "session.page.up",
            "session.page.down",
            "session.line.up",
            "session.line.down",
            "session.half.page.up",
            "session.half.page.down",
            "session.first",
            "session.last",
            "prompt.clear",
            "prompt.submit",
            "agent.cycle",
        ]
        | str
    )


class TuiCommandExecute(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["tui.command.execute"] = "tui.command.execute"
    location: LocationRef | None = None
    data: TuiCommandExecuteData


class TuiToastShowData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    title: str | None = None
    message: str
    variant: Literal["info", "success", "warning", "error"]
    duration: Annotated[int, Field(gt=0, le=9007199254740991)] | None = None


class TuiToastShow(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["tui.toast.show"] = "tui.toast.show"
    location: LocationRef | None = None
    data: TuiToastShowData


class TuiSessionSelectData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")


class TuiSessionSelect(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["tui.session.select"] = "tui.session.select"
    location: LocationRef | None = None
    data: TuiSessionSelectData


class InstallationUpdatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    version: str


class InstallationUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["installation.updated"] = "installation.updated"
    location: LocationRef | None = None
    data: InstallationUpdatedData


class InstallationUpdateAvailableData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    version: str


class InstallationUpdateAvailable(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["installation.update-available"] = "installation.update-available"
    location: LocationRef | None = None
    data: InstallationUpdateAvailableData


class VcsBranchUpdatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    branch: str | None = None


class VcsBranchUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["vcs.branch.updated"] = "vcs.branch.updated"
    location: LocationRef | None = None
    data: VcsBranchUpdatedData


class McpStatusChangedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    server: str


class McpStatusChanged(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["mcp.status.changed"] = "mcp.status.changed"
    location: LocationRef | None = None
    data: McpStatusChangedData


class McpResourcesChangedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    server: str


class McpResourcesChanged(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["mcp.resources.changed"] = "mcp.resources.changed"
    location: LocationRef | None = None
    data: McpResourcesChangedData


class ExperimentalMcpEventData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: str
    server: str
    name: str
    event_id: str = Field(alias="eventId")
    timestamp: str
    data: Any
    cursor: str | None
    truncated: bool | None = None


class ExperimentalMcpEvent(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["experimental.mcp.event"] = "experimental.mcp.event"
    location: LocationRef | None = None
    data: ExperimentalMcpEventData


class ExperimentalSpaceResyncData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    space: SpaceName


class ExperimentalSpaceResync(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["experimental.space.resync"] = "experimental.space.resync"
    location: LocationRef | None = None
    data: ExperimentalSpaceResyncData


class ExperimentalSpaceUpdatedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    space: SpaceName
    key: SpaceKey
    value: SpaceValue
    revision: SpaceRevision


class ExperimentalSpaceUpdated(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["experimental.space.updated"] = "experimental.space.updated"
    location: LocationRef | None = None
    data: ExperimentalSpaceUpdatedData


class ExperimentalSpaceDeletedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    space: SpaceName
    key: SpaceKey
    revision: SpaceRevision


class ExperimentalSpaceDeleted(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Literal["experimental.space.deleted"] = "experimental.space.deleted"
    location: LocationRef | None = None
    data: ExperimentalSpaceDeletedData


class V2EventRpc(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    created: float
    metadata: dict[str, Any] | None = None
    type: Annotated[str, Field(pattern="^rpc\\.[\\s\\S]*?$")]
    location: LocationPublicRef
    data: dict[str, Any]


class V2EventServerConnectedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    stream: str | None = Field(
        default=None,
        description="This stream's random ID, which addresses it, e.g. in experimental.space.subscribe.",
    )


class V2EventServerConnected(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: EventID
    metadata: dict[str, Any] | None = None
    location: LocationPublicRef | None = None
    type: Literal["server.connected"] = "server.connected"
    data: V2EventServerConnectedData


type V2Event = (
    LocationShutdown
    | ModelsDevRefreshed
    | CredentialUpdated
    | CredentialSwitched
    | IntegrationUpdated
    | ProviderUpdated
    | ModelUpdated
    | AgentUpdated
    | SessionCreated
    | SessionAgentSelected
    | SessionModelSelected
    | SessionMoved
    | SessionRenamed
    | SessionMetadataUpdated
    | SessionPermissions
    | SessionViewed
    | SessionArchived
    | SessionUnarchived
    | SessionUsageUpdated
    | SessionDeleted
    | SessionForked
    | SessionInboxDelivered
    | SessionInboxEnqueued
    | SessionInboxCancelled
    | SessionInboxDeliveryChanged
    | SessionExecutionStarted
    | SessionExecutionSucceeded
    | SessionExecutionFailed
    | SessionExecutionInterrupted
    | SessionInstructionsUpdated
    | SessionSynthetic
    | SessionSkillActivated
    | SessionShellStarted
    | SessionShellEnded
    | SessionStepStarted
    | SessionStepFirstToken
    | SessionStepStreamed
    | SessionStepEnded
    | SessionStepFailed
    | SessionTextStarted
    | SessionTextDelta
    | SessionTextEnded
    | SessionReasoningStarted
    | SessionReasoningDelta
    | SessionReasoningEnded
    | SessionToolInputStarted
    | SessionToolInputDelta
    | SessionToolInputEnded
    | SessionToolCalled
    | SessionToolDurable
    | SessionToolProgress
    | SessionToolSuccess
    | SessionToolFailed
    | SessionRetryScheduled
    | SessionCompactionStarted
    | SessionCompactionDelta
    | SessionCompactionEnded
    | SessionCompactionFailed
    | SessionRevertStaged
    | SessionRevertCleared
    | SessionRevertCommitted
    | FilesystemChanged
    | ReferenceUpdated
    | PermissionAsked
    | PermissionReplied
    | PluginUpdated
    | ProjectUpdated
    | WorktreeUpdated
    | WorktreeResolved
    | CommandUpdated
    | ConfigUpdated
    | SkillUpdated
    | PtyCreated
    | PtyUpdated
    | PtyExited
    | PtyDeleted
    | PersistentPtyAdded
    | PersistentPtyRemoved
    | PersistentPtyUpdated
    | ShellCreated
    | ShellExited
    | ShellDeleted
    | ExperimentalJobUpdated
    | FormCreated
    | FormReplied
    | FormCancelled
    | WebsearchUpdated
    | ExperimentalPushUpdated
    | ArtifactUpdated
    | SessionAssetAdded
    | SessionAssetUpdated
    | SessionAssetRemoved
    | EnvSecretUpdated
    | SessionStatusUpdated
    | SessionIdle
    | TuiPromptAppend
    | TuiCommandExecute
    | TuiToastShow
    | TuiSessionSelect
    | InstallationUpdated
    | InstallationUpdateAvailable
    | VcsBranchUpdated
    | McpStatusChanged
    | McpResourcesChanged
    | ExperimentalMcpEvent
    | ExperimentalSpaceResync
    | ExperimentalSpaceUpdated
    | ExperimentalSpaceDeleted
    | V2EventRpc
    | V2EventServerConnected
)

type V2EventEncoded = str


class VcsBase(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    name: str
    ref: str
    source: Literal["reflog", "default"]


class VcsBranch(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    current: str | None = None
    default: str | None = None


type VcsBranchList = list[str]


class VcsFileStatus(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    file: str
    additions: Annotated[int, Field(ge=0, le=9007199254740991)]
    deletions: Annotated[int, Field(ge=0, le=9007199254740991)]
    status: Literal["added", "deleted", "modified"]


class VcsInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    provider: str | None = None
    branch: VcsBranch


type VcsMode = Literal["working", "branch", "committed"]

type VcsUntracked = Literal["files", "folders"]


class VcsInitNotSupportedErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["VcsInitNotSupportedError"] = Field(
        default="VcsInitNotSupportedError", alias="_tag"
    )
    provider_id: str = Field(alias="providerID")
    message: str


class VideoNotFoundErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["VideoNotFoundError"] = Field(default="VideoNotFoundError", alias="_tag")
    video_id: str = Field(alias="videoID")
    message: str


type VoiceTransportType = Literal["webrtc", "websocket"]


class VoiceModel(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    model: str
    name: str
    engine: str
    provider: str
    transports: list[VoiceTransportType]
    available: bool


class VoiceModelsResponseData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    models: list[VoiceModel]
    default: str | None = None


class VoiceModelsResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: VoiceModelsResponseData


class VoiceWebRTCTransport(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["webrtc"] = "webrtc"
    sdp: str


class VoiceWebSocketTransport(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    type: Literal["websocket"] = "websocket"
    url: str
    token: str
    expires_at: float | Literal["Infinity", "-Infinity", "NaN"] = Field(alias="expiresAt")


type VoiceTransport = Annotated[
    VoiceWebRTCTransport | VoiceWebSocketTransport, Field(discriminator="type")
]


class VoiceSessionResponseData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    transport: VoiceTransport


class VoiceSessionResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: VoiceSessionResponseData


class VoiceWebRTCTransportInput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["webrtc"] = "webrtc"
    sdp: str
    dcid: float | Literal["Infinity", "-Infinity", "NaN"] | None = None


class VoiceWebSocketTransportInput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    type: Literal["websocket"] = "websocket"


type VoiceTransportInput = Annotated[
    VoiceWebRTCTransportInput | VoiceWebSocketTransportInput, Field(discriminator="type")
]


class WebSearchProvider(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: WebSearchID
    name: str


class WebSearchResultTime(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    published: float | None = None


class WebSearchResult(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    url: str
    title: str | None = None
    content: str | None = None
    time: WebSearchResultTime


class WebSearchResponseEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    provider_id: WebSearchID = Field(alias="providerID")
    results: list[WebSearchResult]


class WorktreeCreateInput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    project_id: ProjectID = Field(alias="projectID")
    from_: AbsolutePath | None = Field(default=None, alias="from")
    branch: str | None = None
    directory: AbsolutePath | None = None
    name: str | None = None


class WorktreeDirectory(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    directory: AbsolutePath
    strategy: str | None = None


class WorktreeInfo(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    directory: AbsolutePath


type WorktreeList = list[WorktreeDirectory]


class WorktreeRemoveInput(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    project_id: ProjectID = Field(alias="projectID")
    directory: AbsolutePath
    force: bool


class WorktreeErrorEncodedData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    message: str
    force_required: bool | None = Field(default=None, alias="forceRequired")


class WorktreeErrorEncoded(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    tag: Literal["WorktreeError"] = Field(default="WorktreeError", alias="_tag")
    name: Literal["WorktreeError"] = "WorktreeError"
    data: WorktreeErrorEncodedData


class AgentListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[AgentInfo]


class AgentGetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: AgentInfo


type AgentGetResponse404 = Annotated[
    AgentNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class PluginListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[PluginInfo]


class PluginGuiResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: PluginGuiBundle


type PluginGuiResponse404 = Annotated[
    PluginNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class PluginCheckBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    target: str | None = None


class PluginCheckResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[PluginInfo]


class PluginUpdateBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    targets: list[str]


type SessionListResponse400 = Annotated[
    InvalidCursorErrorEncoded | InvalidRequestErrorEncoded, Field(discriminator="tag")
]


class SessionCreateBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    id: SessionID | None = Field(
        default=None,
        description="If a session with this ID already exists, it is returned unchanged, so retries are safe.",
    )
    parent_id: SessionID | None = Field(
        default=None,
        alias="parentID",
        description='Creates a child session at the parent\'s location. Each time the child finishes running, it sends its last reply to the parent as a `<background-result kind="subagent">` message and wakes the parent, unless the parent has a staged revert.',
    )
    title: str | None = None
    agent: AgentID | None = None
    model: ModelRef | None = None
    location: LocationPublicRef | None = Field(
        default=None,
        description="Defaults to the server's working directory. Ignored when parentID is set.",
    )
    metadata: SessionMetadata | None = Field(
        default=None,
        description="Opaque to OpenCode. Child sessions inherit the parent's metadata unless you pass your own.",
    )
    permissions: PermissionRuleset | None = Field(
        default=None,
        description="Applied on top of the agent's rules. Child sessions inherit the parent's rules unless you pass your own.",
    )


class SessionCreateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: SessionInfo


class ExperimentalSessionStatsResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: SessionStatsInfo


class ExperimentalSessionImportBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    info: SessionInfo
    messages: list[Any]
    location: LocationPublicRef | None = None


class ExperimentalSessionImportResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: SessionInfo


class ExperimentalSessionExportResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: SessionTransferData


class SessionActiveResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: dict[str, Any]


class SessionGetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: SessionInfo


class SessionUpdateBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    title: str | None = None
    metadata: SessionMetadata | None = None
    permissions: PermissionRuleset | None = None
    archived: bool | None = Field(
        default=None,
        description="Archive the session with true or restore it with false. Repeating the current state is a no-op.",
    )


type SessionUpdateResponse404 = Annotated[
    SessionNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class SessionForkBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    before: SessionMessageID | None = None


class SessionForkResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: SessionInfo


type SessionForkResponse404 = Annotated[
    SessionNotFoundErrorEncoded | MessageNotFoundErrorEncoded, Field(discriminator="tag")
]


class SessionSwitchAgentBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    agent: AgentID


class SessionSwitchModelBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    model: ModelRef


class SessionMoveBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    directory: AbsolutePath
    delivery: SessionInboxDelivery | None = None


class SessionPromptBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: SessionMessageID | None = Field(
        default=None,
        description="Sending the same ID again returns the original item instead of adding a second one, so retries are safe. Reusing it in another session or for another kind of item fails with 409.",
    )
    text: str
    files: list[PromptInputFileAttachment] | None = None
    agents: list[PromptAgentAttachment] | None = None
    skills: list[PromptInputSkillAttachment] | None = None
    metadata: dict[str, Any] | None = Field(
        default=None, description="Stored on the message. The model doesn't see it."
    )
    delivery: SessionInboxDelivery | None = None
    resume: bool | None = Field(
        default=None,
        description="false adds the message to the inbox without starting the agent; it is delivered the next time the session runs.",
    )


class SessionPromptResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: SessionInboxUser


type SessionPromptResponse404 = Annotated[
    SessionNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class SessionCommandBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    name: str
    text: str = Field(description="The command's arguments.")
    files: list[PromptInputFileAttachment] | None = None
    agents: list[PromptAgentAttachment] | None = None
    skills: list[PromptInputSkillAttachment] | None = None
    delivery: SessionInboxDelivery | None = None


type SessionCommandResponse404 = Annotated[
    SessionNotFoundErrorEncoded | CommandNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]


class ExperimentalSessionSkillBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: SkillID
    resume: bool | None = None


type ExperimentalSessionSkillResponse404 = Annotated[
    SessionNotFoundErrorEncoded | SkillNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]


class SessionSyntheticBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: SessionMessageID | None = Field(
        default=None,
        description="Sending the same ID again returns the original item instead of adding a second one, so retries are safe. Reusing it in another session or for another kind of item fails with 409.",
    )
    text: str
    description: str | None = Field(
        default=None, description="Short label shown in the transcript instead of the full text."
    )
    metadata: dict[str, Any] | None = Field(
        default=None, description="Stored on the message. The model doesn't see it."
    )
    delivery: SessionInboxDelivery | None = None
    resume: bool | None = Field(
        default=None,
        description="false adds the message to the inbox without starting the agent; it is delivered the next time the session runs.",
    )


class SessionSyntheticResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: SessionInboxSynthetic


class SessionShellBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: SessionMessageID | None = None
    command: str


type SessionShellResponse404 = Annotated[
    SessionNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class SessionCompactBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: SessionMessageID | None = None
    delivery: SessionInboxDelivery | None = None


class SessionCompactResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: SessionInboxCompaction


class SessionRevertStageBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    message_id: SessionMessageID = Field(alias="messageID")
    files: bool | None = None


class SessionRevertStageResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: SessionRevert


type SessionRevertStageResponse404 = Annotated[
    MessageNotFoundErrorEncoded | SessionNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]

type SessionRevertClearResponse404 = Annotated[
    SessionNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class ExperimentalSessionContextUsageResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: SessionContextUsageInfo


class ExperimentalSessionContextRawResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: SessionContextUsageRawInfo


class SessionContextResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: list[SessionMessageInfo]


class SessionDiffResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: list[FileDiffInfo]


type SessionDiffResponse404 = Annotated[
    MessageNotFoundErrorEncoded | SessionNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]


class SessionInboxListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: list[SessionInboxInfo]


class SessionInboxUpdateBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    delivery: SessionInboxDelivery


class ExperimentalSessionInstructionsEntryListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: list[InstructionEntryInfo]


class ExperimentalSessionInstructionsEntryPutBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    value: Any


class SessionGenerateBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    prompt: str
    files: list[PromptInputFileAttachment] | None = None
    skills: list[PromptInputSkillAttachment] | None = None


type SessionGenerateResponse404 = Annotated[
    SessionNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class SessionMessageGetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: SessionMessageInfo


type SessionMessageGetResponse404 = Annotated[
    SessionNotFoundErrorEncoded | MessageNotFoundErrorEncoded, Field(discriminator="tag")
]


class SessionFormListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: list[FormInfo]


type SessionFormListResponse404 = Annotated[
    SessionNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class SessionFormCreateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: FormInfo


type SessionFormCreateResponse404 = Annotated[
    SessionNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class SessionFormGetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: FormDetail


type SessionFormGetResponse404 = Annotated[
    SessionNotFoundErrorEncoded | FormNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]

type SessionFormCancelResponse404 = Annotated[
    SessionNotFoundErrorEncoded | FormNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]

type SessionFormReplyResponse400 = Annotated[
    FormInvalidAnswerErrorEncoded | InvalidRequestErrorEncoded, Field(discriminator="tag")
]

type SessionFormReplyResponse404 = Annotated[
    SessionNotFoundErrorEncoded | FormNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]


class SessionEnvironmentBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    variables: dict[str, str]


class SessionViewBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    idle: float


type SessionMessageListResponse400 = Annotated[
    InvalidCursorErrorEncoded | InvalidRequestErrorEncoded, Field(discriminator="tag")
]


class ModelListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[ModelInfo]


class ModelDefaultResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: ModelInfo | None


class ExperimentalGenerateTextBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    prompt: str
    model: ModelRef | None = None


type ExperimentalGenerateTextResponse404 = Annotated[
    ProviderNotFoundErrorEncoded | ModelNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]


class ExperimentalGenerateTextLegacyBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    prompt: str
    model: ModelRef | None = None


type ExperimentalGenerateTextLegacyResponse404 = Annotated[
    ProviderNotFoundErrorEncoded | ModelNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]

type ExperimentalGenerateImageResponse404 = Annotated[
    ProviderNotFoundErrorEncoded | ModelNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]

type ExperimentalGenerateSpeechResponse404 = Annotated[
    ProviderNotFoundErrorEncoded | ModelNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]

type ExperimentalGenerateTranscriptionResponse404 = Annotated[
    ProviderNotFoundErrorEncoded | ModelNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]

type ExperimentalGenerateVideoCreateResponse404 = Annotated[
    ProviderNotFoundErrorEncoded | ModelNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]

type ExperimentalGenerateVideoGetResponse404 = Annotated[
    VideoNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]

type ExperimentalGenerateDecisionsResponse404 = Annotated[
    ProviderNotFoundErrorEncoded | ModelNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]


class ExperimentalVoiceSessionBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    model: str
    session: dict[str, Any] | None = None
    transport: VoiceTransportInput


class ProviderListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[ProviderInfo]


class ProviderGetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: ProviderInfo


type ProviderGetResponse404 = Annotated[
    ProviderNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class IntegrationListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[IntegrationInfo]


class IntegrationGetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: IntegrationInfo


type IntegrationGetResponse404 = Annotated[
    IntegrationNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class ExperimentalIntegrationWellknownAddBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    url: str


class IntegrationConnectKeyBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    key: str
    answer: FormAnswer | None = None
    label: str | None = None


type IntegrationConnectKeyResponse404 = Annotated[
    IntegrationNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class IntegrationConnectExternalBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    method_id: IntegrationMethodID = Field(alias="methodID")
    answer: FormAnswer | None = None
    label: str | None = None


type IntegrationConnectExternalResponse404 = Annotated[
    IntegrationNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class IntegrationOauthConnectBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    method_id: IntegrationMethodID = Field(alias="methodID")
    answer: FormAnswer | None = None
    label: str | None = None


class IntegrationOauthConnectResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: IntegrationAttemptEncoded


class IntegrationOauthStatusResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: IntegrationAttemptStatus


type IntegrationOauthStatusResponse404 = Annotated[
    IntegrationNotFoundErrorEncoded
    | IntegrationAttemptNotFoundErrorEncoded
    | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]


class IntegrationOauthCompleteBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    code: str | None = None


type IntegrationOauthCompleteResponse404 = Annotated[
    IntegrationNotFoundErrorEncoded
    | IntegrationAttemptNotFoundErrorEncoded
    | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]


class IntegrationCommandConnectBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    method_id: IntegrationMethodID = Field(alias="methodID")
    label: str | None = None


class IntegrationCommandConnectResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: IntegrationCommandAttempt


type IntegrationCommandConnectResponse404 = Annotated[
    IntegrationNotFoundErrorEncoded
    | IntegrationMethodNotFoundErrorEncoded
    | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]


class IntegrationCommandStatusResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: IntegrationCommandAttemptStatus


type IntegrationCommandStatusResponse404 = Annotated[
    IntegrationNotFoundErrorEncoded
    | IntegrationAttemptNotFoundErrorEncoded
    | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]


class McpListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[McpServer]


class ExperimentalMcpAddBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    config: Annotated[McpLocalConfigEncoded | McpRemoteConfigEncoded, Field(discriminator="type")]


type ExperimentalMcpRemoveResponse404 = Annotated[
    McpServerNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]

type ExperimentalMcpConnectResponse404 = Annotated[
    McpServerNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]

type ExperimentalMcpDisconnectResponse404 = Annotated[
    McpServerNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class McpResourceCatalogResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: McpResourceCatalog


class ExperimentalMcpAppResourceBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    uri: str


class ExperimentalMcpAppResourceResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: McpResourceContent


type ExperimentalMcpAppResourceResponse404 = Annotated[
    McpServerNotFoundErrorEncoded | SessionNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]


class ExperimentalMcpAppCallBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    session_id: SessionID = Field(alias="sessionID")
    name: str
    arguments: dict[str, Any] | None = None


class ExperimentalMcpAppCallResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: McpAppCallResult


type ExperimentalMcpAppCallResponse404 = Annotated[
    SessionNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class ExperimentalMcpClientTokenResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: PtyTicketConnectToken


type ExperimentalMcpClientResponse = bool


class CredentialListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: list[CredentialEntry]


class CredentialCreateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: CredentialEntry


class CredentialUpdateBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    label: str


type ProjectListResponse = list[Project]


class ProjectUpdateBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    canonical: AbsolutePath | None = None
    name: str | None = None
    icon: ProjectIcon | None = None
    commands: ProjectCommands | None = None


class FormListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[FormInfo]


class PermissionRequestListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[PermissionRequest]


class PermissionSavedListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: list[PermissionSavedInfo]


class PermissionSavedUpdateBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    action: str | None = None
    resource: str | None = None


class PermissionSavedUpdateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: PermissionSavedInfo


class SessionPermissionListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: list[PermissionRequest]


type SessionPermissionListResponse404 = Annotated[
    SessionNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class SessionPermissionCreateBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: PermissionID | None = None
    action: str
    resources: list[str]
    save: list[str] | None = None
    metadata: dict[str, Any] | None = None
    source: PermissionSource | None = None
    agent: AgentID | None = None


class SessionPermissionCreateResponseData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    id: PermissionID
    effect: PermissionEffect


class SessionPermissionCreateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: SessionPermissionCreateResponseData


type SessionPermissionCreateResponse404 = Annotated[
    SessionNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class SessionPermissionGetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: PermissionRequest


type SessionPermissionGetResponse404 = Annotated[
    SessionNotFoundErrorEncoded | PermissionNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]


class SessionPermissionReplyBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    decision: PermissionReply
    message: str | None = None


type SessionPermissionReplyResponse404 = Annotated[
    SessionNotFoundErrorEncoded | PermissionNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]

type FsReadResponse404 = Annotated[
    FileNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class FsListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[FileSystemEntry]


type FsListResponse404 = Annotated[
    FileNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class FsFindResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[FileSystemEntry]


class ExperimentalFsWriteResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: FileSystemWrite


class ExperimentalFsWatchBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    path: str = Field(description="A file path relative to the requested location.")


type ExperimentalFsWatchResponse404 = Annotated[
    FileNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class ExperimentalFsUnwatchBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    path: str = Field(description="A file path relative to the requested location.")


class CommandListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[CommandInfo]


class SkillListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[SkillInfo]


type ExperimentalSkillFileResponse404 = Annotated[
    SkillNotFoundErrorEncoded | FileNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]

type RpcCallResponse400 = Annotated[
    RpcErrorEncoded | InvalidRequestErrorEncoded, Field(discriminator="tag")
]


class PtyListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[Pty]


class PtyCreateBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    command: str | None = None
    args: list[str] | None = None
    cwd: str | None = None
    title: str | None = None
    env: dict[str, str] | None = None


class PtyCreateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: Pty


class PtyGetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: Pty


type PtyGetResponse404 = Annotated[
    PtyNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class PtyUpdateBodySize(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    rows: Annotated[int, Field(gt=0, le=9007199254740991)]
    cols: Annotated[int, Field(gt=0, le=9007199254740991)]


class PtyUpdateBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    title: str | None = None
    size: PtyUpdateBodySize | None = None


class PtyUpdateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: Pty


type PtyUpdateResponse404 = Annotated[
    PtyNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]

type PtyRemoveResponse404 = Annotated[
    PtyNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class PtyConnectTokenResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: PtyTicketConnectToken


type PtyConnectTokenResponse404 = Annotated[
    PtyNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]

type PtyConnectResponse = bool

type PtyConnectResponse404 = Annotated[
    PtyNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class ExperimentalPersistentPtyReadResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: PersistentPtyReadResult | None


class ExperimentalPersistentPtyListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: list[PersistentPtyInfo]


class ExperimentalPersistentPtyCreateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: PersistentPtyInfo


class ExperimentalPersistentPtyHandoffResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    handoff: PersistentPtyHandoff | None


class ExperimentalPersistentPtyGetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: PersistentPtyInfo


class ExperimentalPersistentPtyUpdateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: PersistentPtyInfo


class ExperimentalPersistentPtySnapshotResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: PersistentPtySnapshot


class ExperimentalPersistentPtyConnectTokenResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: PtyTicketConnectToken


type ExperimentalPersistentPtyConnectResponse = bool

type ExperimentalBlobListResponse400 = Annotated[
    InvalidCursorErrorEncoded | InvalidRequestErrorEncoded, Field(discriminator="tag")
]


class ExperimentalBlobCreateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: BlobInfo


class ExperimentalBlobGetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: BlobInfo


class ExperimentalBlobUpdateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: BlobInfo


type ExperimentalBrowserTunnelResponse = bool


class ExperimentalAutomationListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: list[AutomationInfo]


class ExperimentalAutomationCreateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: AutomationInfo


class ExperimentalAutomationGetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: AutomationInfo


class ExperimentalAutomationUpdateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: AutomationInfo


type ExperimentalAutomationUpdateResponse404 = Annotated[
    AutomationNotFoundErrorEncoded | SessionNotFoundErrorEncoded, Field(discriminator="tag")
]


class ExperimentalAutomationPauseResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: AutomationInfo


class ExperimentalAutomationResumeResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: AutomationInfo


class ExperimentalAutomationRunResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: AutomationInfo


class ExperimentalArtifactsProvidersResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[ArtifactProvider]


class ExperimentalArtifactsListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[ArtifactInfo]


type ExperimentalArtifactsListResponse404 = Annotated[
    SessionNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class ExperimentalArtifactsCreateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: ArtifactInfo


type ExperimentalArtifactsCreateResponse404 = Annotated[
    ProviderNotFoundErrorEncoded | SessionNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]


class ExperimentalArtifactsGetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: ArtifactContent


type ExperimentalArtifactsGetResponse404 = Annotated[
    ProviderNotFoundErrorEncoded | ArtifactNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]

type ExperimentalArtifactsDeleteResponse404 = Annotated[
    ProviderNotFoundErrorEncoded | ArtifactNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]


class ExperimentalArtifactsUpdateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: ArtifactInfo


type ExperimentalArtifactsUpdateResponse404 = Annotated[
    ProviderNotFoundErrorEncoded
    | SessionNotFoundErrorEncoded
    | ArtifactNotFoundErrorEncoded
    | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]

type ExperimentalArtifactsViewResponse404 = Annotated[
    FileNotFoundErrorEncoded | ArtifactNotFoundErrorEncoded | LocationNotFoundErrorEncoded,
    Field(discriminator="tag"),
]


class ExperimentalSecretListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: list[EnvSecretSummary]


class ExperimentalSecretSetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: EnvSecretSummary


class ExperimentalJobListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: list[JobInfo]


type ExperimentalMachineLinkResponse = bool


class ExperimentalMachineListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: list[MachineInfo]


class ExperimentalMachineAddResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: MachineInvite


class ExperimentalMachineUpdateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: MachineUpdateResult


class ExperimentalMachineFileTicketResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: MachineFileTicket


type ExperimentalMachineFileReadResponse404 = Annotated[
    MachineNotFoundErrorEncoded | FileNotFoundErrorEncoded, Field(discriminator="tag")
]


class ExperimentalMachineFileListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: list[MachineFileEntry]


type ExperimentalMachineFileListResponse404 = Annotated[
    MachineNotFoundErrorEncoded | FileNotFoundErrorEncoded, Field(discriminator="tag")
]


class ExperimentalPushGetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: PushInfo


class ExperimentalPushDeviceRegisterResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: PushRegistered


class ExperimentalPushDeviceUpdateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: PushDevice


class ExperimentalPushDeviceSessionSetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: PushBell


class ExperimentalPushSessionSetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: PushBell


class ExperimentalPushSettingsSetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    data: PushSettings


class ExperimentalSpaceWriteBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    changes: Annotated[list[SpaceChange], Field(min_length=1, max_length=1024)]


class ExperimentalSpaceWriteResponseSpacesItem(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    space: SpaceName
    revision: SpaceRevision
    cursor: SpaceCursor


class ExperimentalSpaceWriteResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    spaces: list[ExperimentalSpaceWriteResponseSpacesItem]


class ExperimentalSpaceSyncBodySpacesItem(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    space: SpaceName
    cursor: SpaceCursor1 | None = None


class ExperimentalSpaceSyncBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    spaces: Annotated[
        list[ExperimentalSpaceSyncBodySpacesItem], Field(min_length=1, max_length=100)
    ]


class ExperimentalSpaceSyncResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    pages: list[SpacePage]


class ExperimentalSpaceSubscribeBodySpacesItem(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    space: SpaceName
    cursor: SpaceCursor1


class ExperimentalSpaceSubscribeBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    stream: str = Field(description="The stream ID from the stream's server.connected event.")
    spaces: Annotated[
        list[ExperimentalSpaceSubscribeBodySpacesItem], Field(min_length=1, max_length=100)
    ]


class ExperimentalSpaceUnsubscribeBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    stream: str = Field(description="The stream ID from the stream's server.connected event.")
    spaces: Annotated[list[SpaceName], Field(min_length=1, max_length=100)]


class ShellListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[ShellInfo]


class ShellCreateBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    command: str
    cwd: str | None = None
    timeout: Annotated[int, Field(ge=0, le=9007199254740991)] | None = None
    metadata: dict[str, Any] | None = None


class ShellCreateResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: ShellInfo


class ShellGetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: ShellInfo


type ShellGetResponse404 = Annotated[
    ShellNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class ShellOutputResponseData(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    output: str
    cursor: Annotated[int, Field(ge=0, le=9007199254740991)]
    size: Annotated[int, Field(ge=0, le=9007199254740991)]
    truncated: bool


class ShellOutputResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: ShellOutputResponseData


type ShellOutputResponse404 = Annotated[
    ShellNotFoundErrorEncoded | LocationNotFoundErrorEncoded, Field(discriminator="tag")
]


class ReferenceListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[ReferenceInfo]


type WorktreeCreateResponse400 = Annotated[
    WorktreeErrorEncoded | InvalidRequestErrorEncoded, Field(discriminator="tag")
]

type WorktreeRemoveResponse400 = Annotated[
    WorktreeErrorEncoded | InvalidRequestErrorEncoded, Field(discriminator="tag")
]


class WorktreeRefreshBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    project_id: ProjectID = Field(alias="projectID")


type WorktreeRefreshResponse400 = Annotated[
    WorktreeErrorEncoded | InvalidRequestErrorEncoded, Field(discriminator="tag")
]


class VcsGetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: VcsInfo


class VcsBaseResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: VcsBase | None


class VcsStatusResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[VcsFileStatus]


class VcsBranchListResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: VcsBranchList


class VcsDiffResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[FileDiffInfo]


class DebugHeapDumpResponseMemory(BaseModel):
    """The server process's memory in bytes, read just before the snapshot (Node's process.memoryUsage()). rss covers native memory the snapshot cannot show."""

    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    rss: float | Literal["Infinity", "-Infinity", "NaN"]
    heap_total: float | Literal["Infinity", "-Infinity", "NaN"] = Field(alias="heapTotal")
    heap_used: float | Literal["Infinity", "-Infinity", "NaN"] = Field(alias="heapUsed")
    external: float | Literal["Infinity", "-Infinity", "NaN"]
    array_buffers: float | Literal["Infinity", "-Infinity", "NaN"] = Field(alias="arrayBuffers")


class DebugHeapDumpResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    path: str
    pid: Annotated[int, Field(ge=-9007199254740991, le=9007199254740991)]
    memory: DebugHeapDumpResponseMemory = Field(
        description="The server process's memory in bytes, read just before the snapshot (Node's process.memoryUsage()). rss covers native memory the snapshot cannot show.",
    )


type DebugLocationListResponse = list[LocationPublicRef]


class ExperimentalMigrationV1StatusResponseVariant1(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["required", "completed"]


class ExperimentalMigrationV1StatusResponseRunningProgress(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    label: str
    numerator: Annotated[int, Field(ge=0, le=9007199254740991)] | None = None
    denominator: Annotated[int, Field(ge=0, le=9007199254740991)] | None = None


class ExperimentalMigrationV1StatusResponseRunning(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["running"] = "running"
    progress: ExperimentalMigrationV1StatusResponseRunningProgress


class ExperimentalMigrationV1StatusResponseError(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    status: Literal["error"] = "error"
    error: str


type ExperimentalMigrationV1StatusResponse = Annotated[
    ExperimentalMigrationV1StatusResponseVariant1
    | ExperimentalMigrationV1StatusResponseRunning
    | ExperimentalMigrationV1StatusResponseError,
    Field(discriminator="status"),
]


class WebsearchProvidersResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: list[WebSearchProvider]


class WebsearchQueryBody(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA, validate_by_name=True, serialize_by_alias=True)

    query: str
    provider_id: WebSearchID | None = Field(default=None, alias="providerID")


class WebsearchQueryResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: WebSearchResponseEncoded


class ExperimentalUsageLimitsResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: UsageLimitsInfo | None


class ExperimentalFlagGetResponse(BaseModel):
    model_config = ConfigDict(extra=CLOSED_EXTRA)

    location: LocationPublicRef
    data: dict[str, bool]


type ConfigGetResponse = list[ConfigEntry]

type ConfigShellsResponse = list[ConfigShellOption]
