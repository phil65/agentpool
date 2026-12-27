---
title: OpenAPI Toolset
description: Generate tools from OpenAPI specifications
icon: material/api
---

# OpenAPI Toolset

The OpenAPI toolset automatically generates tools from OpenAPI/Swagger specifications, allowing agents to interact with any API that provides an OpenAPI spec.

## Basic Usage

```yaml
agents:
  api_agent:
    model: openai:gpt-5-mini
    tools:
      - type: openapi
        spec: https://api.example.com/openapi.json
```

## Configuration

### From URL

```yaml
tools:
  - type: openapi
    spec: https://petstore.swagger.io/v2/swagger.json
```

### From Local File

```yaml
tools:
  - type: openapi
    spec: ./specs/my-api.yaml
```

### Choosing the API server

By default the toolset uses the first OpenAPI 3 server and substitutes the defaults
of its URL variables. A relative URL resolves against the document URL. If a remote
document has no servers, requests use the root of the same origin.

For Swagger 2, the toolset uses `host`, `basePath` and `https` if `schemes` lists it,
else `http`. Omitted scheme and host values come from the remote document URL.

Set `base_url` to override the server or to call operations from a local file that
does not specify an absolute server URL.

### With Authentication

```yaml
tools:
  - type: openapi
    spec: https://api.example.com/openapi.json
    base_url: https://api.example.com/v1
    headers:
      Authorization: "Bearer ${API_TOKEN}"
```

`headers` apply to API calls. The toolset expands environment references in their
values when it creates the provider. A missing variable raises an error. Use `$$`
for a literal dollar sign.

Without `base_url`, the document decides which server receives these headers. Set
`base_url` if they hold credentials and you don't control the document.

## Generated Tools

Each OpenAPI operation becomes a tool with:

- **Name**: The `operationId`, or method and path without one. Characters other than letters, digits, `_` and `-` become `_`, and names over 64 characters are shortened
- **Description**: From operation summary/description
- **Parameters**: Mapped from path, query, and body parameters
- **Return type**: Based on response schema

## Configuration Reference

/// mknodes
{{ "agentpool_config.toolsets.OpenAPIToolsetConfig" | schema_to_markdown(display_mode="yaml", header_style="pymdownx", wrapped_in="tools") }}
///

## Tips

- Use `namespace` to prefix tool names and avoid collisions
