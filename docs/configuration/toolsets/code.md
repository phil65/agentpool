---
title: Code Toolset
description: Code analysis and manipulation
icon: material/code-braces
---

# Code Toolset

Tools for code analysis and manipulation.

## Basic Usage

```yaml
agents:
  coder:
    model: openai:gpt-5-mini
    tools:
      - type: code
```

## Available Tools

```python exec="true"
from agentpool_toolsets.builtin.code import CodeTools
from agentpool.docs.utils import generate_tool_docs

toolset = CodeTools()
print(generate_tool_docs(toolset))
```

## Formatting

`format_code` runs the formatter and linter of the file's language on the file itself, in the
agent's execution environment and with the settings of the project. The tool has to be installed
there:

| Files | Tool |
|-------|------|
| Python | `uv` with `ruff` |
| JavaScript, TypeScript, JSON | `biome` |
| HTML, CSS, Markdown, YAML, GraphQL | `prettier` |
| TOML | `uv` with `tombi` |
| C, C++ | `clang-format` |
| Go | `gofmt` and `go` |
| Rust | `rustfmt` (also formats the modules the file declares) |

Safe fixes of the linter are saved too (e.g. removed unused imports), the issues it can't fix are
part of the answer. If a tool fails, the file stays as it was.

## Diagnostics

`run_diagnostics` runs the checkers that are installed in the agent's execution environment:

| Files | Tool |
|-------|------|
| Python | `ty`, `pyrefly` |
| JavaScript, TypeScript | `oxlint`, `biome` |
| JSON | `biome` |
| Rust | `cargo check`, for the whole crate or workspace the files are in |

`cargo check` compiles the dependencies the first time and gets up to 5 minutes, the others 30
seconds. It never runs by itself after an edit (`enable_diagnostics` of the file tools), since it
also runs the project's build scripts.

## Security notes

- `format_code` and `run_diagnostics` run external programs (ruff, biome, prettier, ty,
  oxlint, cargo, ...) in the agent's execution environment. These programs read project configuration
  and may load plugins, so both are `execute` tools that require confirmation when the agent uses
  `requires_tool_confirmation: per_tool` (the default). Use `requires_tool_confirmation: never`
  only for trusted workspaces.
- File names are passed to the programs as separately quoted arguments, so names containing
  spaces or shell metacharacters (`;`, `$(...)`, backticks) are never interpreted by a shell.

## Configuration Reference

/// mknodes
{{ "agentpool_config.toolsets.CodeToolsetConfig" | schema_to_markdown(display_mode="yaml", header_style="pymdownx", wrapped_in="tools", header_level=3) }}
///
