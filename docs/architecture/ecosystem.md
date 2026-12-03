---
title: Ecosystem
description: The phil65 packages agentpool is built from, generated from uv.lock
---

# Ecosystem

AgentPool is built from a set of smaller packages maintained alongside it
([github.com/phil65](https://github.com/phil65)). This page shows how they depend on each other.
Generated from `uv.lock` by `scripts/gen_ecosystem.py`; regenerate it after dependency changes.

## Runtime (incl. extras)

`agentpool` uses packages of every group (see "Used by" in the table, incl. the extras they come
with); the arrows between packages show how they depend on each other.

```mermaid
graph LR
  agentpool[agentpool]
  subgraph Protocols["Protocols & agent backends"]
    aclientp[aclientp]
    clawd_code_sdk[clawd-code-sdk]
    codexed[codexed]
    pyt3client[pyt3client]
    tokonomics[tokonomics]
  end
  subgraph Tools["Tools & execution"]
    exxec[exxec]
    docler[docler]
    searchly[searchly]
    sublime_search[sublime-search]
    ripgrep_rs[ripgrep-rs]
    evented[evented]
    anyvoice[anyvoice]
  end
  subgraph Prompting["Prompting & UI"]
    promptantic[promptantic]
    slashed[slashed]
    toprompt[toprompt]
    jinjarope[jinjarope]
    clinspector[clinspector]
  end
  subgraph Foundation["Foundation"]
    anyenv[anyenv]
    upathtools[upathtools]
    schemez[schemez]
    epregistry[epregistry]
    yamling[yamling]
  end
  agentpool --> Foundation
  agentpool --> Prompting
  agentpool --> Protocols
  agentpool --> Tools
  aclientp --> anyenv
  aclientp --> upathtools
  clawd_code_sdk --> anyenv
  codexed --> anyenv
  docler --> anyenv
  docler --> schemez
  docler --> upathtools
  evented --> anyenv
  evented --> jinjarope
  evented --> schemez
  exxec --> anyenv
  exxec --> schemez
  exxec --> upathtools
  jinjarope --> anyenv
  jinjarope --> epregistry
  jinjarope --> upathtools
  promptantic --> schemez
  searchly --> anyenv
  searchly --> schemez
  tokonomics --> anyenv
  tokonomics --> schemez
  toprompt --> clinspector
  toprompt --> schemez
  upathtools --> ripgrep_rs
  yamling --> anyenv
  yamling --> upathtools
```

| Package | Role | Description | Used by |
|---|---|---|---|
| [aclientp](https://github.com/phil65/aclientp) | Protocols & agent backends | Agent Client Protocol (ACP) for Python: typed v1 and draft v2, checked against the upstream schema | agentpool |
| [clawd-code-sdk](https://github.com/phil65/claude-agent-sdk-python) | Protocols & agent backends | Python SDK for Claude Code | agentpool |
| [codexed](https://github.com/phil65/codexed) | Protocols & agent backends | Async, typed Python client for the OpenAI Codex app-server JSON-RPC protocol | agentpool |
| [pyt3client](https://github.com/phil65/pyt3client) | Protocols & agent backends | Thin, typed Python client for T3 Code environments (via their MCP endpoint) | agentpool |
| [tokonomics](https://github.com/phil65/tokonomics) | Protocols & agent backends | Calculate LLM usage costs from token counts and discover models and pricing across providers | agentpool |
| [exxec](https://github.com/phil65/exxec) | Tools & execution | Unified async API to run code and commands locally, in Docker, over SSH, or in cloud sandboxes | agentpool |
| [docler](https://github.com/phil65/docler) | Tools & execution | Unified async interface to OCR and document-AI services for converting documents to markdown | agentpool |
| [searchly](https://github.com/phil65/searchly) | Tools & execution | Unified async clients for web and news search APIs, built for AI agents | agentpool |
| [sublime-search](https://github.com/phil65/sublime-search) | Tools & execution | Fast Rust-powered fuzzy matching, fuzzy search-and-replace and locationless diff application for Python | agentpool |
| [ripgrep-rs](https://github.com/phil65/python-ripgrep) | Tools & execution | Fast regex search and .gitignore-aware file listing for Python, built on ripgrep's Rust crates | agentpool, upathtools |
| [evented](https://github.com/phil65/evented) | Tools & execution | Async event sources (file watching, webhooks, email, cron) with typed pydantic events and an event manager. | agentpool |
| [anyvoice](https://github.com/phil65/anyvoice) | Tools & execution | Common async interface for streaming text-to-speech providers (OpenAI, Edge TTS) with pluggable audio sinks | agentpool (`tts` extra) |
| [promptantic](https://github.com/phil65/promptantic) | Prompting & UI | Terminal forms for JSON Schemas and Python types (Textual or prompt-toolkit) | agentpool |
| [slashed](https://github.com/phil65/slashed) | Prompting & UI | Async slash commands with typed arguments and autocompletion for Textual and prompt_toolkit | agentpool |
| [toprompt](https://github.com/phil65/toprompt) | Prompting & UI | Convert python objects to LLM-friendly descriptions | agentpool |
| [jinjarope](https://github.com/phil65/jinjarope) | Prompting & UI | Jinja2 toolkit: enhanced Environment, extra filters / tests, fsspec-based loaders and TOML JinjaFiles. | agentpool, evented |
| [clinspector](https://github.com/phil65/clinspector) | Prompting & UI | Introspect Python CLI apps (Typer, Click, Cleo, Cappa, Cyclopts, argparse) into structured data. | toprompt |
| [anyenv](https://github.com/phil65/anyenv) | Foundation | Compatibility layer for some basic operations to allow painless operation in PyOdide and Python pre-releases | aclientp, agentpool, clawd-code-sdk, codexed, docler, evented, exxec, jinjarope, searchly, tokonomics, yamling |
| [upathtools](https://github.com/phil65/upathtools) | Foundation | Async helpers, typed base classes and many filesystem implementations for fsspec and universal-pathlib | aclientp, agentpool, docler, exxec, jinjarope, yamling |
| [schemez](https://github.com/phil65/schemez) | Foundation | Pydantic toolkit for function schemas, JSON Schema to model conversion, tool code generation and config models | agentpool, docler, evented, exxec, promptantic, searchly, tokonomics, toprompt |
| [epregistry](https://github.com/phil65/epregistry) | Foundation | Cached, generically typed registries for Python entry points, plus package/distribution name mapping | jinjarope |
| [yamling](https://github.com/phil65/yamling) | Foundation | Enhanced YAML loading and dumping. | agentpool |

## Docs toolchain

The documentation (`docs` dependency group) is built with [Zensical](https://zensical.org);
[mknodes](https://github.com/phil65/mknodes) provides the `/// mknodes` blocks and generated pages.

```mermaid
graph LR
  agentpool[agentpool]
  subgraph Tools["Tools & execution"]
    ripgrep_rs[ripgrep-rs]
    githarbor[githarbor]
  end
  subgraph Prompting["Prompting & UI"]
    jinjarope[jinjarope]
    clinspector[clinspector]
  end
  subgraph Foundation["Foundation"]
    anyenv[anyenv]
    upathtools[upathtools]
    schemez[schemez]
    epregistry[epregistry]
    yamling[yamling]
  end
  subgraph Docs["Docs toolchain"]
    mknodes[mknodes]
  end
  agentpool --> Docs
  agentpool --> Foundation
  githarbor --> upathtools
  jinjarope --> anyenv
  jinjarope --> epregistry
  jinjarope --> upathtools
  mknodes --> anyenv
  mknodes --> clinspector
  mknodes --> epregistry
  mknodes --> githarbor
  mknodes --> jinjarope
  mknodes --> upathtools
  mknodes --> yamling
  upathtools --> ripgrep_rs
  yamling --> anyenv
  yamling --> upathtools
```

| Package | Role | Description | Used by |
|---|---|---|---|
| [ripgrep-rs](https://github.com/phil65/python-ripgrep) | Tools & execution | Fast regex search and .gitignore-aware file listing for Python, built on ripgrep's Rust crates | upathtools |
| [githarbor](https://github.com/phil65/githarbor) | Tools & execution | Unified Python client for GitHub, GitLab, Gitea, Azure DevOps and local Git repositories | mknodes |
| [jinjarope](https://github.com/phil65/jinjarope) | Prompting & UI | Jinja2 toolkit: enhanced Environment, extra filters / tests, fsspec-based loaders and TOML JinjaFiles. | mknodes |
| [clinspector](https://github.com/phil65/clinspector) | Prompting & UI | Introspect Python CLI apps (Typer, Click, Cleo, Cappa, Cyclopts, argparse) into structured data. | mknodes |
| [anyenv](https://github.com/phil65/anyenv) | Foundation | Compatibility layer for some basic operations to allow painless operation in PyOdide and Python pre-releases | jinjarope, mknodes, yamling |
| [upathtools](https://github.com/phil65/upathtools) | Foundation | Async helpers, typed base classes and many filesystem implementations for fsspec and universal-pathlib | githarbor, jinjarope, mknodes, yamling |
| [schemez](https://github.com/phil65/schemez) | Foundation | Pydantic toolkit for function schemas, JSON Schema to model conversion, tool code generation and config models | agentpool |
| [epregistry](https://github.com/phil65/epregistry) | Foundation | Cached, generically typed registries for Python entry points, plus package/distribution name mapping | jinjarope, mknodes |
| [yamling](https://github.com/phil65/yamling) | Foundation | Enhanced YAML loading and dumping. | mknodes |
| [mknodes](https://github.com/phil65/mknodes) | Docs toolchain | Build Markdown documentation in Python from composable, project-aware nodes. | agentpool |
