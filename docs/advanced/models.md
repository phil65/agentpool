---
title: Models & Providers
description: Advanced model and provider features
icon: material/cpu-64-bit
---

# Provider models

In addition to the regular pydantic-ai models,
AgentPool supports all model types from [llmling-models](https://github.com/phil65/llmling-models) through YAML configuration. Each model is identified by its `type` field.
These models often are some kind of "meta-models", allowing model selection patterns as well
as human-in-the-loop interactions.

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

## Setting pydantic-ai models by identifier

Model identifiers are resolved by pydantic-ai, so every provider it knows works as a prefix,
for example `openrouter:anthropic/claude-sonnet-4.5` (`OPENROUTER_API_KEY`),
`deepseek:deepseek-chat` (`DEEPSEEK_API_KEY`), `xai:grok-4` (`XAI_API_KEY`, needs
pydantic-ai's `xai` extra), `github-copilot:gpt-5` (`GITHUB_COPILOT_API_KEY`) and
`openai-codex:gpt-5` (after `codex login`).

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

`api: responses` selects the Responses API for services that implement it, and `headers` adds
HTTP headers to every request.

For detailed model documentation and features, see the [llmling-models repository](https://github.com/phil65/llmling-models).
