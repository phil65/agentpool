---
title: Models & Providers
description: Advanced model and provider features
icon: material/cpu-64-bit
---

# Provider models

Besides plain model ids (`model: "openai:gpt-5"`), a model can be configured in detail through
YAML. Each model config is identified by its `type` field: provider configs with all of their
settings (`openai`, `anthropic`, `gemini`, `openrouter`, `openai-compatible`), `fallback`
chains, and `string`, `import`, `function` and `test` models.

## Basic Configuration

```yaml
agents:
  my_agent:
    model:
      type: string           # Basic string model identifier
      identifier: gpt-5      # Model name
```

## Available Model Types

See Config section to see the available types.

## Model Settings

You can set common model settings to fine-tune the LLM behavior:

```yaml title="agents.yml"
--8<-- "docs/advanced/models_example.yml"
```

All settings are optional and providers will use their defaults if not specified.

Every model config takes pydantic-ai's generic settings, which each provider maps to its own:
for example `thinking` (`true`, `false` or an effort such as `high`), `tool_choice`, `top_k`,
`service_tier`, `cache` (prompt caching), `request_timeout` and `max_retries`. The provider
configs (`openai`, `anthropic`, `gemini`, `openrouter`) add the provider's own settings, named
without their prefix: `reasoning_effort` on an `openai` config is pydantic-ai's
`openai_reasoning_effort`.

## Setting pydantic-ai models by identifier

Model identifiers are resolved by pydantic-ai, so every provider it knows works as a prefix,
for example `openrouter:anthropic/claude-sonnet-4.5` (`OPENROUTER_API_KEY`),
`deepseek:deepseek-chat` (`DEEPSEEK_API_KEY`), `xai:grok-4` (`XAI_API_KEY`, needs
pydantic-ai's `xai` extra), `github-copilot:gpt-5` (`GITHUB_COPILOT_API_KEY`) and
`openai-codex:gpt-5` (after `codex login`).

OpenRouter's activity page shows the requests as those of `agentpool`. `OPENROUTER_APP_URL` and
`OPENROUTER_APP_TITLE` name your own app instead.

## OpenAI-compatible services

Any service with an OpenAI-compatible API (LM Studio, Perplexity, Requesty, OpenCode Zen, a
self-hosted gateway) is configured by its base URL:

```yaml title="agents.yml"
agents:
  local:
    type: native
    model:
      type: openai-compatible
      provider_name: lm-studio
      base_url: http://localhost:1234/v1
      identifier: qwen/qwen3-coder
  zen:
    type: native
    model:
      type: openai-compatible
      provider_name: opencode-zen
      base_url: https://opencode.ai/zen/v1
      api_key: ${OPENCODE_API_KEY}
      identifier: kimi-k2
```

`api: responses` selects the Responses API for services that implement it, and `extra_headers`
adds HTTP headers to every request.
