# Proposal: `agentpool-slim` with a batteries-included `agentpool`

Status: draft (2026-12-03)

## Goal

Split the distribution the way pydantic-ai does (`pydantic-ai-slim` + `pydantic-ai`):

- **`agentpool-slim`**: all of agentpool's code, with a small core dependency set. Everything
  else (agent types, servers, storage backends, toolsets) behind extras.
- **`agentpool`**: no code of its own. Depends on `agentpool-slim[<sane defaults>]=={version}`
  (exact pin), and re-exports every extra one to one, so `agentpool[x]` keeps working.

`pip install agentpool` stays the "just works" install; embedders, servers and CI images that
need one agent type and one protocol install `agentpool-slim[...]`.

## How pydantic-ai does it

- Root `pyproject.toml` is the `pydantic-ai` meta package. Its only dependency is
  `pydantic-ai-slim[openai,anthropic,google,cli,mcp,evals,web,logfire]=={{ version }}`, and
  each of its extras is `x = ["pydantic-ai-slim[x]=={{ version }}"]`.
- The code lives in `pydantic_ai_slim/`, a uv workspace member with its own `pyproject.toml`;
  the import package is still `pydantic_ai`.
- One version for both, from the git tag (`uv-dynamic-versioning` hatch hook); both are
  published from one release workflow.

## Where agentpool is today

- 46 core dependencies. `import agentpool` takes about 4 s and loads 5,555 modules from 106
  distributions, including the Anthropic and Google GenAI SDKs, OpenTelemetry, uvicorn and
  starlette.
- The main cause is eager imports of agent types and protocols, not the dependency list
  itself (measured with `python -X importtime -c "import agentpool"`):

  | Dependency | Import time | First imported by |
  |---|---|---|
  | `clawd_code_sdk` (+ `anthropic`) | ~1.1 s | `agentpool.agents.claude_code_agent.converters` |
  | `codexed` | ~0.56 s | `agentpool.agents.codex_agent.codex_agent` |
  | `pydantic_ai` | ~0.34 s | `agentpool_config.builtin_tools` |
  | `mcp`, uvicorn, starlette | ~0.2 s | `agentpool.agents.antigravity_agent.converters` |
  | `aclientp` | ~0.14 s | `agentpool.acp_utils` |
  | `fastmcp_events` | ~0.07 s | `agentpool.talk.mcp_events` |

- Of the 46 core dependencies, several are only imported lazily already (`pyt3client`,
  `uvicorn`, `jinjarope`, `keyring`, `pillow`, `promptantic`, `ripgrep-rs`, `watchfiles`,
  `python-dotenv`, `docstring-parser`), and `pydantic-monty` and `pydocket` aren't imported
  under their module names at all: candidates for extras, or for removal.

## Plan

### Phase 1: import hygiene (precondition, useful on its own)

A slim package is only real if `import agentpool` works without the optional dependencies.

- [ ] `agentpool/__init__.py` and the agent registry stop importing agent implementations;
      agent types are resolved by `type` when a config is loaded or an agent is created.
- [ ] Converters, MCP and protocol helpers (`acp_utils`, `talk.mcp_events`) are imported
      where they are used.
- [ ] Config models stay importable without the agent SDKs (they mostly are: keep SDK types
      out of `agentpool_config`, as the model configs already do).
- [ ] A test runs `import agentpool` in a subprocess and asserts that `anthropic`,
      `clawd_code_sdk`, `codexed`, `aclientp`, `fastapi`, `uvicorn`, `sqlalchemy` and the
      OpenTelemetry SDK are not in `sys.modules`; a second one bounds the import time.
- [ ] One helper for missing optional dependencies: using `type: claude_code` without its
      extra fails with "install `agentpool-slim[claude-code]` (or `agentpool`)", not an
      `ImportError` from deep inside.

### Phase 2: decide the core and the extras

Proposed core (needed to load a manifest and run a native agent): `pydantic`,
`pydantic-ai-slim` (no provider extras), `schemez`, `anyenv`, `upathtools`, `fsspec`,
`platformdirs`, `structlog`, `yamling`, `jinja2`, `httpx2`, `psygnal`, `evented`, `slashed`,
`tokonomics`, `toprompt`, `exxec`, `mcp` (MCP client for tools).

Proposed extras (names to settle):

| Extra | Dependencies | Enables |
|---|---|---|
| `openai`, `anthropic`, `google`, `mistral`, ... | `pydantic-ai-slim[...]` | model providers |
| `claude-code` | `clawd-code-sdk` | `type: claude_code` |
| `codex` | `codexed` | `type: codex` |
| `acp` | `aclientp` | `type: acp` agents, `serve-acp` |
| `t3` | `pyt3client` | `type: t3` |
| `antigravity` | `google-antigravity` | `type: antigravity` (exists) |
| `server` | `fastapi`, `uvicorn`, `starlette`, `sse-starlette` | `serve-opencode`, `serve-api`, `serve-agui` |
| `mcp-server` | `fastmcp[events]` | `serve-mcp`, MCP events |
| `sql` | `sqlalchemy`, `sqlmodel`, `alembic` | SQL storage, `agentpool history` |
| `cli` | `typer`, `rich`, `promptantic`, `keyring`, `python-dotenv` | the `agentpool` CLI |
| `conversion` | `docler-rs` | document conversion in `read` |
| `coding` | `ripgrep-rs`, `sublime-search`, `bashkit` (+ existing `coding` extra) | code tools |
| `search` | `searchly` | search toolsets |
| `logfire` | `logfire` | observability |

`agentpool` (meta) defaults, to decide: probably `openai,anthropic,google,cli,acp,server,
mcp-server,sql,conversion,coding,claude-code,codex,logfire`, i.e. what a fresh
`pip install agentpool` can do today minus the rarely used extras.

### Phase 3: packaging mechanics

- [ ] uv workspace: move the code and its `pyproject.toml` into `agentpool_slim/` (import
      packages unchanged: `agentpool`, `agentpool_config`, ..., all in the slim wheel); the
      root `pyproject.toml` becomes the meta package.
- [ ] Build backend for the code-less meta package (uv_build needs a module; hatchling or
      flit allow an empty wheel; check what uv_build supports by then).
- [ ] One version: `duty version` bumps both and the exact pin; one tag.
- [ ] Release workflow builds and publishes both wheels; register `agentpool-slim` on PyPI
      with trusted publishing first.
- [ ] Entry points (`agentpool`, `agentpool-db`, `acp-bridge`) live in the slim package and
      fail with the missing-extra message when `cli` isn't installed.
- [ ] Copier template: decide whether the template learns workspaces or agentpool leaves
      template sync for its `pyproject.toml`.

### Phase 4: CI, docs, migration

- [ ] CI job installing `agentpool-slim` with no extras: import test, manifest validation and
      the native-agent unit tests; the existing jobs install everything.
- [ ] Docs: installation page (which extra enables what), and the missing-extra messages
      link to it.
- [ ] Migration notes: `pip install agentpool` and `agentpool[x]` keep working; only
      `agentpool-slim` users choose extras.

## Open decisions

1. Name: `agentpool-slim` (matches pydantic-ai) or `agentpool-lite`.
2. Which extras the `agentpool` meta package installs by default.
3. Whether the CLI is core in the slim package (simplest) or an extra (lighter for embedders).
4. Whether `mcp` (MCP client) and `exxec` (execution environments) are core.
5. Whether `pydantic-monty` and `pydocket` are still needed at all.
