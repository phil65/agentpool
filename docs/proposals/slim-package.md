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

The package `__init__`s already declare `__lazy_modules__` (PEP 810). Python 3.15 honors it,
3.14 ignores it, so the numbers depend on the version (measured 2026-12-03, all extras):

| | Python 3.14 | Python 3.15 |
|---|---|---|
| `import agentpool` | 5.3 s, 5,553 modules | 0.17 s, 289 modules, no SDKs |
| `from agentpool import AgentsManifest` | 4.6 s | 2.15 s, 1,787 modules |

On 3.15, loading the manifest is the remaining cost. Most of it is inherent (pydantic-ai about
0.38 s, building the config models about 0.6 s). About 0.4 s is avoidable, and it's also what a
slim package without the extras would trip over:

| Import | Cost | Pulled in by |
|---|---|---|
| `aclientp` | ~0.18 s | `agentpool.agents.native_agent.helpers` → `agentpool.acp_utils` |
| `codexed` | small, but needs the extra | `models/codex_agents.py` uses its types in config fields |
| `logfire` / OpenTelemetry | ~0.1 s | `models/manifest.py` at module level |
| `bashlex`, `mcp_types` | ~0.15 s | `agentpool.prompts.prompts`, `agentpool.talk.mcp_events` |

Lazy imports can't help with field types: pydantic resolves annotations when it builds a model,
which loads a lazily imported module (verified on 3.15.2). Config models must therefore keep SDK
types out of their fields (literals plus a sync test, as `agentpool_config.model_configs` does).

Considered and rejected: pydantic's `defer_build`. It only moves the about 0.5 s of model
building to the first validation, which almost every agentpool path does anyway, and it turns
annotation errors from import-time into first-use failures.

Of the 46 core dependencies, several are only imported lazily already (`pyt3client`,
`uvicorn`, `jinjarope`, `keyring`, `pillow`, `promptantic`, `ripgrep-rs`, `watchfiles`,
`python-dotenv`, `docstring-parser`), and `pydantic-monty` and `pydocket` aren't imported
under their module names at all: candidates for extras, or for removal.

## Python versions

agentpool supports the current and the previous Python release (today 3.14 and 3.15) and
raises the minimum when a new one ships. A slim package without extras only works where
`__lazy_modules__` is honored, so `agentpool-slim` would require 3.15 and could use the `lazy`
keyword directly (ruff and ty support it). No dependency blocks 3.15 anymore: the last one,
onnxruntime (via fastembed in `mcp-discovery`), is gone with the switch to model2vec.

## Plan

### Phase 1: the avoidable manifest imports (useful on its own)

- [ ] `acp_utils` stops being imported by the native agent's helpers at module level.
- [ ] `codex_agents.py` uses local literals instead of `codexed` types, with a sync test.
- [ ] `models/manifest.py` imports `logfire` / OpenTelemetry where observability is set up.
- [ ] `bashlex` and `mcp_types` are imported where they are used.
- [ ] A test runs `from agentpool import AgentsManifest` in a 3.15 subprocess and asserts that
      no agent SDK, server framework or storage backend is in `sys.modules`.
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
   The slim package requires Python 3.15 either way (see above).
4. Whether `mcp` (MCP client) and `exxec` (execution environments) are core.
5. Whether `pydantic-monty` and `pydocket` are still needed at all.
