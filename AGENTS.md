## Project Overview

AgentPool is a unified agent orchestration framework that enables YAML-based configuration of heterogeneous AI agents. It bridges multiple protocols (ACP v1/v2, AG-UI, OpenCode V2, MCP, OpenAI API) and supports native PydanticAI agents, Claude Code, Codex, OpenCode V2, Google Antigravity, T3 Code threads, Goose and other ACP agents.

**Core Philosophy**: Define once in YAML, expose through multiple protocols, enable seamless inter-agent collaboration.

## Development Commands

### Installation & Setup
```bash
# Install with uv (recommended)
uv sync --all-extras

# Install specific extras
uv sync --extra coding --extra server
```

### Testing
The full suite runs in the pre-push hook (`prek install` once per clone sets up
pre-commit, commit-msg and pre-push), not on commit: while working, run the tests that
cover the change; don't run the whole suite again right before pushing.

```bash
# Run all tests (excludes slow, acp_snapshot and integration by default)
uv run pytest

# Integration tests: need external services (model APIs, Claude/Codex logins, npx/uvx)
uv run pytest -m integration

# Tests calling a paid model API (OPENAI_API_KEY; also integration)
uv run pytest -m live_model

# What CI runs (everything but slow and acp_snapshot); the live_model tests
# run in one job only (ubuntu, Python 3.14), the other jobs add "and not live_model"
uv run pytest -m "not slow and not acp_snapshot"

# Run with coverage
uv run pytest --cov-report=xml --cov=src/agentpool/ --cov-report=term-missing

# Run specific test markers
uv run pytest -m unit          # Unit tests only
uv run pytest -m slow          # Include slow tests
uv run pytest -m acp_snapshot  # ACP snapshot tests

# Run single test file
uv run pytest tests/test_specific.py

# Run with verbose output
uv run pytest -vv

# Run tests in parallel
uv run pytest -n auto
```

### Code Quality
```bash

# Main command: runs all

duty lint

# Lint with ruff
uv run ruff check src/

# Format check
uv run ruff format --check

# Format code
uv run ruff format src/

# Type checking with ty
uv run ty check
```

### Running AgentPool
```bash
# Run agent directly
agentpool run <agent_name> "prompt text"

# Start ACP server (for IDEs like Zed)
agentpool serve-acp config.yml

# Start OpenCode V2 server (clients: opencode --server http://HOST:PORT)
agentpool serve-opencode config.yml

# Start Agent Host Protocol server (several clients on the same sessions)
agentpool serve-ahp config.yml

# Start MCP server
agentpool serve-mcp config.yml

# Start AG-UI server
agentpool serve-agui config.yml

# Start A2A server
agentpool serve-a2a config.yml

# Start OpenAI-compatible API server
agentpool serve-api config.yml

# Agents on chat platforms (manifest section chat_server)
agentpool serve-chat config.yml

# Watch for triggers
agentpool watch --config agents.yml

# View analytics
agentpool history stats --group-by model
```

## Code Architecture

### Module Structure

The codebase is organized into focused packages under `src/`:

- **`agentpool/`** - Core agent framework
  - `agents/` - Agent implementations (native, ACP, AG-UI, Claude Code)
  - `delegation/` - AgentPool orchestration, Team coordination, message routing
  - `messaging/` - Message processing, MessageNode abstraction, compaction
  - `tools/` - Tool framework and implementations
  - `tool_impls/` - Concrete tool implementations (bash, read, grep, etc.)
  - `models/` - Pydantic data models and configuration schemas
  - `llm/` - pydantic-ai model helpers: `infer_model` (string ids), `function_to_model`,
    `FixedArgsTestModel` (formerly the llmling-models package); which models there are:
    `discovery.py` (models.dev, Ollama), `model_catalog.py` (cached, formerly tokonomics)
  - `prompts/` - Prompt management and templating
  - `storage/` - Interaction tracking and analytics
  - `mcp_server/` - MCP server integration
  - `running/` - Agent execution runtime
  - `sessions/` - `Session` (owns history and overrides), `SessionRegistry` (`pool.sessions`), `SessionData`
  - `hooks/` - Event hooks system
  - `observability/` - Logging and telemetry (Logfire)

- **`agentpool_config/`** - Configuration models (separated for clean imports)
  - YAML schema definitions for agents, teams, tools, MCP servers
  - `model_configs.py` - model configs (`AnyModelConfig`: string, fallback, openai,
    openai-compatible, anthropic, gemini, openrouter, test, ...)

- **`agentpool_server/`** - Protocol servers
  - `acp_server/` - Agent Client Protocol server
  - `chat_server/` - Chat platforms (Telegram, Slack, Discord, email) for `serve-chat`: a standing session per chat, approvals asked in the chat
  - `opencode_v2_server/` - OpenCode V2 HTTP/SSE server (`serve-opencode`)
  - `ahp_server/` - Agent Host Protocol server (`serve-ahp`); design: its `README.md`
  - `a2a_server/` - A2A protocol server
  - `agui_server/` - AG-UI protocol server
  - `openai_api_server/` - OpenAI-compatible API server
  - `mcp_server/` - Model Context Protocol server
  - `served_turns/` - sessions, waiting turns and client tools of servers whose clients continue
    a conversation with a new request (OpenAI API, AG-UI)

- **`agentpool_toolsets/`** - Reusable toolset implementations
  - `builtin/` - Built-in toolsets (code, debug, subagent, file_edit, workers)
  - `mcp_discovery/` - MCP server discovery with semantic search
  - Specialized toolsets (search, notifications, OpenAPI, etc.)

- **`agentpool_storage/`** - Storage providers
  - `sql_provider/` - SQLAlchemy-based storage
  - `zed_provider/` - Zed IDE storage integration
  - `claude_provider/` - Claude storage integration
  - `codex_provider/` - Codex storage integration
  - `antigravity_provider/` - Antigravity's conversations on disk (index + JSONL transcripts), read-only
  - `acp_provider/`, `file_provider/`, `memory_provider/`

- **`agentpool_cli/`** - Command-line interface

- **`agentpool_commands/`** - Command implementations

- **`agentpool_prompts/`** - Prompt templates

- **`opencode_v2_sdk/`** - OpenCode V2 models and client (used by the OpenCode V2 server and agent)

ACP itself comes from the external `aclientp` package (client, agent, schema, v1 and v2).

### Key Architectural Patterns

#### MessageNode Abstraction
All processing units (Agents, Teams) inherit from `MessageNode[TInputType, TOutput]`. This provides:
- Unified interface for message processing via `process()`
- Connection management (forwarding outputs between nodes)
- Hook system for intercepting messages
- Type-safe input/output handling

```python
# Both agents and teams are MessageNodes
agent: MessageNode[ChatMessage, ChatMessage]
team: MessageNode[ChatMessage, TeamRun]

# Nodes can be connected
agent.add_connection(other_agent)  # Forward messages to other_agent
```

#### AgentPool as Registry
`AgentPool` is a `BaseRegistry[NodeName, MessageNode]` that:
- Manages lifecycle of all agents and teams
- Provides dependency injection (shared_deps)
- Handles connection setup from YAML config
- Coordinates resource cleanup

#### Team Patterns
Teams combine multiple agents:
- **Sequential (chain)**: `TeamRun([agent1, agent2])` - Output flows through pipeline
- **Parallel**: `Team([agent1, agent2])` - All process same input concurrently
- **YAML configuration**: Define teams in manifest with mode and members

#### Tool System
Tools follow PydanticAI's tool pattern with AgentPool extensions:
- Tools are typed functions with Pydantic schemas
- Can access `AgentContext` for agent-specific state
- Support `subagent` tool for delegation
- Built-in toolsets provide common functionality (code editing, bash, grep)

#### Protocol Bridging
AgentPool acts as a protocol adapter:
1. Agent defined once in YAML (`type: native/acp/agui/claude_code/codex/opencode_v2/antigravity/t3`)
2. Pool loads and manages agent lifecycle
3. Server exposes agent through chosen protocol (ACP/AG-UI/OpenCode/OpenAI API)
4. Client interacts via standardized protocol

### Agent Types

**Native Agents** (`type: native`)
- PydanticAI-based agents with full framework features
- Direct model integration (OpenAI, Anthropic, Google, Mistral, etc.)
- Tool support, structured output, streaming
- Most flexible and feature-rich

**ACP Agents** (`type: acp`)
- External agents implementing Agent Client Protocol
- Examples: Goose, Codex, custom ACP servers
- Communicate via stdio or websocket

**Claude Code Agents** (`type: claude_code`)
- Direct integration with Claude Code CLI
- Specialized for code-related tasks
- Access to Claude Code's tool ecosystem

**AG-UI Agents** (`type: agui`)
- Remote agents implementing AG-UI protocol; interrupts go to the input provider, answers keep
  their turn's AG-UI messages and state in their metadata (`history.py`)
- HTTP-based communication
- Useful for distributed agent architectures

**Codex Agents** (`type: codex`)
- Codex app-server over JSON-RPC (codexed); native steer, compaction and thread fork

**OpenCode V2 Agents** (`type: opencode_v2`)
- An OpenCode V2 server (spawned or remote) over HTTP/SSE

**Antigravity Agents** (`type: antigravity`, extra `antigravity`)
- Google Antigravity SDK harness with its own tools and policies

**T3 Code Agents** (`type: t3`)
- Turns run as threads in a T3 Code environment (pyt3client); live updates and approvals
  with a native sign-in (`docs/configuration/node-types/t3-agents.md`)

**File Agents** (`type: file`)
- Agent behavior defined by file content/prompts
- Lightweight for simple use cases

### Storage and Observability

**Storage Providers**: Track all agent interactions
- SQL-based with SQLModel/SQLAlchemy
- Per-agent or shared database
- Analytics via CLI: `agentpool history stats`
- Providers that read another tool's history (Claude Code, Codex, Zed, T3, Antigravity, ACP) set
  `owns_data = False`: `StorageManager.reset` skips them, and the Claude provider's `reset`
  never deletes Claude Code transcripts. Session ids that become file names are validated.

**Observability**: Logfire integration
- Structured logging with context
- Trace agent execution
- Performance monitoring
- Disabled in tests via env vars

### Configuration System

**YAML-First Design**:
- `AgentsManifest` is the root config model
- Supports inheritance via `INHERIT` field
- Inline schema definitions with Schemez
- Environment variable substitution
- Jinja2 templating in prompts

**Key Config Sections**:
- `agents`: Agent definitions
- `teams`: Multi-agent teams
- `responses`: Structured output schemas
- `mcp_servers`: MCP server configurations
- `storage`: Interaction tracking config
- `observability`: Logging/telemetry config
- `workers`: Background worker definitions
- `jobs`: Scheduled tasks

## Development Guidelines

### Code Style
- Python 3.13+ required (use modern syntax: match/case, walrus operator)
- Follow PEP 8 via Ruff
- Google-style docstrings (no types in Args section)
- Type hints required (type-checked with ty; complete annotations enforced by ruff's ANN rules)
- No `from __future__ import annotations` (Python 3.14+, PEP 649 lazy annotations; banned via ruff TID251)

### Testing
- Tests use pytest (not in classes)
- Fixtures in `tests/conftest.py`
- TestModel from pydantic-ai for agent testing
- Disable observability in tests (see conftest.py)
- Markers: `@pytest.mark.unit`, `@pytest.mark.integration`, `@pytest.mark.slow`
- `live_model`: a test that calls a paid model API. Tests requesting the `default_model` or
  `vision_model` fixture get it (and `integration`) automatically (`pytest_collection_modifyitems`
  in `tests/conftest.py`); mark one using a real model id directly with
  `@pytest.mark.integration` and `@pytest.mark.live_model`. In live tests models default to the
  least reasoning (`thinking="minimal"`, fixture `live_model_settings`). CI runs them once
  per pipeline: only that job gets the model API keys.

### Import Patterns
```python
# Avoid circular imports - use TYPE_CHECKING
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agentpool.delegation import AgentPool

# Config models are in agentpool_config to avoid circular deps
from agentpool_config.teams import TeamConfig
```

### Tool Implementation
When adding new tools:
1. Create implementation in `agentpool/tool_impls/<tool_name>/`
2. Define config model in `agentpool_config/` if complex
3. Register in appropriate toolset (`agentpool_toolsets/`)
4. Add tests in `tests/tool_impls/`

### Adding Agent Types
New agent types require:
1. Config model in `agentpool/models/` (inherit from base, set `type` discriminator)
2. Implementation in `agentpool/agents/`
3. Add to `AnyAgentConfig` union in `manifest.py`
4. Update manifest loading in `pool.py`

### Server Implementation
New protocol servers:
1. Inherit from `BaseServer` in `agentpool_server/base.py`
2. Implement protocol-specific handlers
3. Use `AggregatingServer` if wrapping multiple agents
4. Add CLI command in `agentpool_cli/`

## Common Patterns

### Creating an AgentPool
```python
async with AgentPool("config.yml") as pool:
    agent = pool.get_agent("agent_name")
    result = await agent.run("prompt")
```

### Running Tests on Modified Code
```bash
# Find relevant tests
pytest tests/path/to/test_file.py -k "test_pattern"

# Quick sanity check (unit tests only)
pytest -m unit --no-cov

# Full validation
pytest && ty check && ruff check src/
```

### Debugging Agent Issues
1. Enable verbose logging (set `OBSERVABILITY_ENABLED=true`)
2. Check storage database for interaction history
3. Use `TestModel` for isolated testing
4. Add `--log-cli-level=DEBUG` to pytest

### Working with YAML Configs
- Examples in `site/examples/*/config.yml`
- Schema reference auto-generated from Pydantic models
- Validate with: `python -m agentpool_config.manifest config.yml`

## Special Considerations

### Async Context Managers
AgentPool and Agents use async context managers - always use `async with`:
```python
async with AgentPool(manifest) as pool:
    async with pool.get_agent("name") as agent:
        result = await agent.run("prompt")
```

### MCP Server Lifecycle
MCP servers are spawned as subprocesses - pool cleanup handles termination.
Use `ProcessManager` from `anyenv` for external process management.

### UPath for File Operations
Use `UPath` (universal_pathlib) not `Path` - supports remote filesystems (s3://, gs://, etc.)

### Model Configuration
Prefer string shorthand in YAML: `model: "openai:gpt-4o"`
Fallback models: `type: fallback, models: [primary, backup]`
Model names editors complete (`agentpool_config/model_names.py`) are generated:
`uv run python scripts/generate_model_names.py`. Any other name works too.

### Entry Points
The project uses entry points for extensibility:
- `agentpool_toolsets` - Register custom toolsets
- `fsspec.specs` - Filesystem implementations (ACP)
- `universal_pathlib.implementations` - Path implementations

## Specs

`.repodeck.toml` has the upstreams with their pins (`[[watch]]`) and the recurring jobs with their steps
(`[[tasks]]`, e.g. `sync-opencode`): look there before a sync.

| Spec | URL | Targets | Code | Update check |
|---|---|---|---|---|
| Agent Client Protocol (ACP) v1 + v2 | https://agentclientprotocol.com/protocol/overview | via aclientp (`uv.lock`), which pins the schemas (token usage since `schema-v1.39.0` / `beta.8`) (upstream #3129: `token_usage` per model call, `cumulativeUsage`; the idle `usage` is still sent for older clients) (aclientp `schema/v1/VERSION`, `schema/v2/VERSION`); both server (`AgentPoolACPAgent`) and client (`ACPAgent`) speak v2 natively, with v1 clients served via `aclientp.v1_adapter` (`RoutedAgentConnection`) and v1 agents driven via `aclientp.v1_compat.wrap_v1_compat`; MCP-over-ACP RFD (`"type": "acp"` MCP servers from the client, aclientp `mcp_over_acp`, MCP 2026-07-28); quota RFD (unstable: `quota/status`, `quota/status_update`, `-32003`, pool `url`; `agents/quota.py`); session rewind (`session/rewind`, v2 only since `schema-v1.39.0`) not implemented | `src/agentpool_server/acp_server/` (MCP-over-ACP: `mcp_over_acp.py`), `src/agentpool/agents/acp_agent/`; design: `src/agentpool_server/acp_server/README.md`, `src/agentpool_server/acp_server/DETACHED_SESSIONS.md`, `src/agentpool_server/acp_server/MULTI_CLIENT.md`, `src/agentpool/agents/acp_agent/META_REFERENCE.md`, `docs/mcp_architecture.md` (session-level MCP) | `python -m aclientp.schema_reference latest` (in aclientp), https://github.com/agentclientprotocol/agent-client-protocol/releases |
| Model Context Protocol (MCP) | https://modelcontextprotocol.io/specification/2026-07-28 | follows the SDK: `mcp` / `fastmcp` in `uv.lock` (`mcp.types.LATEST_PROTOCOL_VERSION`); spec release reviewed: `.repodeck.toml` | `src/agentpool_server/mcp_server/`, `src/agentpool/mcp_server/`; design: `docs/mcp_architecture.md` | https://modelcontextprotocol.io/specification/latest, `uv lock --upgrade-package fastmcp` |
| MCP Events extension (SEP-3415, `io.modelcontextprotocol/events`) | https://modelcontextprotocol.io/extensions/events/overview | fastmcp-events in `uv.lock` (`fastmcp[events]`, module `fastmcp_events`); spec commit reviewed: `.repodeck.toml` | `src/agentpool/talk/mcp_events.py`, `serve_events` in `src/agentpool_server/mcp_server/` (`activity_events.py`) | https://github.com/modelcontextprotocol/ext-events, fastmcp releases |
| MCP Tasks extension (SEP-2663, `io.modelcontextprotocol/tasks`) | https://modelcontextprotocol.io/extensions/tasks/overview | fastmcp-tasks in `uv.lock` (`mcp-tasks` extra) | `src/agentpool_server/mcp_server/`, `src/agentpool/mcp_server/client.py` | https://gofastmcp.com/docs/servers/tasks |
| Agent2Agent (A2A) | https://a2a-protocol.org/v1.0.1/specification/ | A2A 1.0 (spec release: `.repodeck.toml`) via fasta2a (`uv.lock`; agent card `protocolVersion: "1.0"`) | `src/agentpool_server/a2a_server/` | https://github.com/a2aproject/A2A/releases, https://pypi.org/project/fasta2a/ |
| AG-UI | https://docs.ag-ui.com/spec/1.0 | 1.0 via ag-ui-protocol (`uv.lock`; types only, there is no Python client upstream); conformance streams of spec 1.0 in `tests/fixtures/ag_ui/streams-1.0/`, reference client `@ag-ui/client` (`CLIENT_VERSION` in `scripts/agui_compliance.py`, run in CI and by `duty agui-compliance`) | `src/agentpool_server/agui_server/`, `src/agentpool/agents/agui_agent/` (consumer pipeline: `protocol.py`) | https://docs.ag-ui.com/spec/draft/changelog, https://github.com/ag-ui-protocol/ag-ui/releases |
| OpenCode V2 HTTP API | https://opencode.ai/docs/server/ | `OPENCODE_VERSION` in `src/opencode_v2_sdk/_version.py` | `src/opencode_v2_sdk/`, `src/agentpool_server/opencode_v2_server/`, `src/agentpool/agents/opencode_v2_agent/`; design: `src/agentpool_server/opencode_v2_server/README.md`, `src/agentpool_server/opencode_v2_server/TOOL_DISPLAY.md` | https://github.com/anomalyco/opencode/releases; bump: `duty bump-opencode <version>` (see below) |
| Agent Host Protocol (AHP) | https://microsoft.github.io/agent-host-protocol/ | `AHP_SPEC` in `src/agentpool_server/ahp_server/_spec.py` (models, action tables and reducer fixtures generated by `scripts/generate_ahp_models.py`) | `src/agentpool_server/ahp_server/`; design: `src/agentpool_server/ahp_server/README.md` | https://github.com/microsoft/agent-host-protocol/releases (tags `spec/v*`); bump: `duty bump-ahp <version>` |
| Open Responses | https://www.openresponses.org/specification | spec release (`OPEN_RESPONSES_SPEC` in `src/agentpool_server/openai_api_server/open_responses/_version.py`; models generated by `scripts/generate_open_responses_models.py`) | `src/agentpool_server/openai_api_server/`; design: `docs/proposals/open-responses-server.md` | https://www.openresponses.org/changelog; bump: `duty bump-open-responses <YYYY-MM-DD>`, and `SUITE_COMMIT` in `scripts/open_responses_compliance.py` (compliance suite, run in CI and by `duty open-responses-compliance`) |
| OpenAI Chat Completions / Responses API | https://platform.openai.com/docs/api-reference/responses | unpinned (tracks latest; `openai` SDK types) | `src/agentpool_server/openai_api_server/` | https://platform.openai.com/docs/changelog |
| Claude Code CLI | https://github.com/anthropics/claude-code/blob/main/CHANGELOG.md | via clawd-code-sdk (`uv.lock`; CLI version in its `__cli_version__`) | `src/agentpool/agents/claude_code_agent/`; open work: `BACKLOG.md` | clawd-code-sdk AGENTS.md (Specs) |
| Codex app-server | https://github.com/openai/codex/blob/main/codex-rs/app-server/README.md | via codexed (`uv.lock`) | `src/agentpool/agents/codex_agent/` | codexed AGENTS.md (Specs) |
| T3 Code | https://github.com/pingdotgg/t3code | via pyt3client (`uv.lock`) | `src/agentpool/agents/t3_agent/`; docs: `docs/configuration/node-types/t3-agents.md` | pyt3client AGENTS.md (Specs) |

### Updating the OpenCode version

The OpenCode V2 API is pinned to one OpenCode tag (`OPENCODE_VERSION` in
`src/opencode_v2_sdk/_version.py`, the only place the version is set). Bump on purpose, one tag at
a time, and only to a `v2.x.y` tag (`releases/latest` can be the V1 line).

1. Review upstream (`~/dev/oss/opencode` is a read-only clone: `git fetch --tags`, no checkout
   needed): release notes (`gh release view vX.Y.Z -R anomalyco/opencode`) and
   `git diff vOLD..vNEW -- packages/protocol/` (`openapi.json` plus `src/groups/*.ts`, which carry
   the endpoint descriptions). List new/removed operations, new/removed schemas, changed fields and
   new events (members of `V2Event`).
2. `duty bump-opencode X.Y.Z` (runs `scripts/generate_opencode_v2_models.py --version X.Y.Z`:
   downloads `packages/protocol/openapi.json` to `schema/opencode-v2/`, regenerates
   `src/opencode_v2_sdk/models.py`, writes `_version.py`; then runs the OpenCode V2 tests).
   Regenerating twice must give the same output. Models the spec declares closed get
   `extra=CLOSED_EXTRA` (`src/opencode_v2_sdk/_strict.py`): `"forbid"` with
   `OPENCODE_V2_SDK_STRICT_MODELS=1` (set in `tests/conftest.py`, so tests catch drift from the
   pinned spec), `"ignore"` for users, so a newer server's extra fields don't break sessions.
   SSE events failing validation are logged and yielded as `InvalidV2Event`; an unreadable
   `session.execution.*` end fails the turn.
3. Adapt:
   - **Server** (`src/agentpool_server/opencode_v2_server/`): every spec operation needs a route
     (`test_every_spec_operation_has_a_route` lists missing ones). Implement what AgentPool has a
     counterpart for; otherwise answer like OpenCode with the feature off (empty list, typed 503
     in `routes/misc.py`, or the error the spec names, e.g. `ForbiddenError`). New durable event
     or message types: `projector.py`, `run_converter.py`, `events.py`. New live events: publish
     them where the state changes. Read the reference handler
     (`packages/server/src/handlers/`, `packages/core/src/`) and how clients use it
     (`packages/client/src/solid/data.ts`, `packages/tui/src/`, `packages/cli/src/`).
   - **Agent** (`src/agentpool/agents/opencode_v2_agent/`) and **client** (`src/opencode_v2_sdk/client.py`):
     renamed/removed fields and events they consume.
   - Tool rendering (`tool_display.py`, `src/agentpool_server/opencode_v2_server/TOOL_DISPLAY.md`): tool renames in the
     release notes and diffs of the TUI's tool renderers.
4. Update the version in: the Specs row above, the server README, `docs/servers/opencode-server.md`,
   `docs/configuration/node-types/opencode-v2-agents.md`, `test_pinned_version_matches_spec` and
   the fake server's `/api/info` in `tests/agents/opencode_v2_agent/`
   (`command grep -rn OLD_VERSION --exclude-dir=.venv .`).
5. Smoke test with the real client of that tag (`gh release download vX.Y.Z -R anomalyco/opencode
   -p opencode-linux-x64.tar.gz`) against `agentpool serve-opencode` with a `model: test` agent
   (server README, "Testing against a real client").

## Key Files to Understand

- `src/agentpool/delegation/pool.py` - AgentPool orchestration
- `src/agentpool/agents/agent.py` - Native agent implementation
- `src/agentpool/messaging/messagenode.py` - Base abstraction
- `src/agentpool/models/manifest.py` - Configuration schema
- `src/agentpool/tools/tool.py` - Tool framework
- `src/agentpool_server/acp_server/acp_agent.py` - ACP server agent wrapper
- `src/agentpool/sessions/session.py` - `Session`, `SessionRegistry`
- `BACKLOG.md` - open work, follow-ups, and pointers to `docs/proposals/`

## Documentation

- Main docs: [phil65.github.io/agentpool](https://phil65.github.io/agentpool/)
- Built with MkNodes (see `mkdocs.yml`)
- Auto-generated from docstrings and examples. Utilities in agentpool/docs/

## Complete Usage Examples

### Direct Agent Instantiation

**Native Agent**
```python
from agentpool.agents import Agent


def greet(name: str) -> str:
    """Greet someone."""
    return f"Hello, {name}!"


async with Agent(
    name="my_agent",
    model="openai:gpt-4o-mini",  # Required: model string or Model instance
    system_prompt="You are a helpful assistant",
    tools=[greet],  # Callables or import paths like "mymodule:my_tool"
) as agent:
    async for event in agent.run_stream("Greet Alice"):
        ...
```

**ACP Agent**
```python
from agentpool.agents.acp_agent import ACPAgent

async with ACPAgent(
    command="goose",  # Required: executable name
    args=["acp"],  # Required: command arguments
    name="goose_agent",
    cwd="/path/to/project",
) as agent:
    async for event in agent.run_stream("Write code"):
        ...
```

**Claude Code Agent**
```python
from agentpool.agents.claude_code_agent import ClaudeCodeAgent

async with ClaudeCodeAgent(
    name="claude_coder",
    model="claude-sonnet-4-20250514",  # Optional: defaults to latest
    cwd="/path/to/project",  # Optional: defaults to current directory
) as agent:
    async for event in agent.run_stream("Refactor this code"):
        ...
```

### Agent from Config with Streaming

**Config (config.yml)**
```yaml
agents:
  coder:
    type: native
    model: "openai:gpt-4o-mini"
    system_prompt: "You are an expert Python developer"
    tools:
      - name: bash
        enabled: true
      - name: read
        enabled: true
```

**Python Code**
```python
from agentpool.delegation import AgentPool
from agentpool.agents.events import (
    PartDeltaEvent,
    ToolCallStartEvent,
    ToolCallCompleteEvent,
    StreamCompleteEvent,
)

async with AgentPool("config.yml") as pool:
    agent = pool.get_agent("coder")
    
    # Stream events (run_stream returns AsyncIterator, not a context manager)
    async for event in agent.run_stream("Read setup.py and list dependencies"):
        match event:
            case PartDeltaEvent(delta=text):
                # Stream text chunks as they arrive
                print(text, end="", flush=True)
            
            case ToolCallStartEvent(tool_name=name):
                print(f"\n[Tool starting: {name}]")
            
            case ToolCallCompleteEvent(tool_name=name, tool_result=result):
                print(f"\n[Tool {name} completed: {result}]")
            
            case StreamCompleteEvent(message=msg):
                # Final complete message with full content
                print(f"\n\nComplete response: {msg.content}")
```

Rules:
- ALWAYS use uv for all python related tasks.
- DO NOT USE getattr and hasattr in very rare exceptions. Always provide full type safety.
- Maximum type safety.
- never resort to shortcuts, never leave out stuff with TODOs unless explicitely asked.
