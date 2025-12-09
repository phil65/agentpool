# Durable Execution Support - Implementation Summary

## Overview
Added support for configuring durable execution providers (Temporal, Prefect, DBOS) via YAML configuration. Agents can now be automatically wrapped with durability features for fault-tolerant execution.

## Changes Made

### 1. New Configuration Models (`src/llmling_agent_config/durable.py`)
- `BaseDurableExecutionConfig`: Base class with discriminator
- `TemporalDurableConfig`: Temporal workflow configuration
  - `TemporalActivityConfig`: Activity timeout settings
  - `TemporalRetryPolicy`: Retry behavior configuration
- `PrefectDurableConfig`: Prefect flow configuration  
  - `PrefectTaskConfig`: Task execution settings
- `DBOSDurableConfig`: DBOS step configuration
  - `DBOSStepConfig`: Step retry settings

All duration fields accept flexible time formats (e.g., "2m", "1h 30m", "120s") via `parse_time_period()`.

### 2. Agent Configuration (`src/llmling_agent/models/agents.py`)
- Added `durable_execution: DurableExecutionConfig | None` field to `AgentConfig`
- Supports all three providers with full configuration options

### 3. Agent Implementation (`src/llmling_agent/agent/agent.py`)
- Added `durable_execution` parameter to `AgentKwargs` TypedDict
- Added `durable_execution` parameter to `Agent.__init__()`
- Stored config in `self._durable_execution` (falls back to config from `agent_config`)
- Modified `get_agentlet()` to wrap agents with durable execution when configured
- Added `_wrap_with_durable_execution()` helper that:
  - Converts config models to pydantic-ai wrapper parameters
  - Creates appropriate wrapper (TemporalAgent/PrefectAgent/DBOSAgent)
  - Preserves type safety

## Usage

### YAML Configuration
```yaml
agents:
  my_agent:
    name: my_agent
    model: openai:gpt-4
    durable_execution:
      type: temporal
      activity_config:
        start_to_close_timeout: 5m
      retry_policy:
        initial_interval: 1s
        maximum_attempts: 3
```

### Python API
```python
from llmling_agent import Agent
from llmling_agent_config.durable import TemporalDurableConfig

agent = Agent(
    name="my_agent",
    model="openai:gpt-4",
    durable_execution=TemporalDurableConfig(...)
)
```

## Wrapping Behavior
- The agent wrapper is instantiated in `get_agentlet()` each time an agentlet is created
- This is safe as the wrappers are stateless configuration layers
- Original agent can still be used without durability outside the wrapper context

## Testing
All three providers validated with:
- YAML parsing and validation
- Agent instantiation with configs
- Time format parsing (seconds, minutes, hours, combined units)
- Config passthrough from AgentConfig to Agent to wrapper

## Example File
See `examples/durable_execution_example.yml` for comprehensive examples of all three providers with various configuration options.
