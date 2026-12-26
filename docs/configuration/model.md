---
title: AI Models
description: Language model setup and configuration
icon: material/cpu-64-bit
---

## Overview

AgentPool supports a wide range of model types thanks to `Pydantic-AI`. In the simplest form, models are defined by their "identifier", which is defined as `PROVIDER_NAME:MODEL_NAME` (example: `"openai:gpt-6-luna"`).

For more advanced scenarios, it is also possible to assign a more detailed model config including model settings like `temperature` etc.

In addition, some more experimental (meta-)Models are supported using [LLMling-models](https://github.com/phil65/LLMling-models).

These include models which let the user get into the role of an Agent, as well as fallback models and lot more.

```yaml
agents:
  my_agent:
    model: openai:gpt-6-luna  # simple model identifier
  my_agent2:
    model:  # extended model config
      type: string
      identifier: openai:gpt-6-luna
      temperature: 0.5
  my_agent3:
    model:  # a meta model: try models in order
      type: fallback
      models:
        - openai:gpt-6-luna
        - anthropic:claude-haiku-4-5
```

## Model Variants

Named model configurations in the manifest's `model_variants` can be referenced by name:

```yaml
model_variants:
  fast:
    type: string
    identifier: openai:gpt-6-luna
    temperature: 0.3

agents:
  helper:
    model: fast
```

The names also work in the `models` of a fallback, and as the `model` of the `summarize` step of
the [compaction](../core-concepts/message-history.md#compaction).

## Available Model Types

/// mknodes
{{ "agentpool_config.model_configs.AnyModelConfig" | config_union_table }}
///

## Configuration Reference

/// mknodes
{{ "agentpool_config.model_configs.AnyModelConfig" | union_to_markdown(display_mode="yaml", header_style="pymdownx") }}
///
