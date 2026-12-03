# syntax=docker/dockerfile:1
# AgentPool image: runs any `agentpool` command, by default the OpenAI-compatible API server.
#
#   docker run -p 8000:8000 -e AGENTPOOL_API_KEY=secret -e OPENAI_API_KEY=... \
#     -v ./agentpool.yml:/config/agentpool.yml:ro ghcr.io/phil65/agentpool/agentpool
#
# Extras are build arguments: docker build --build-arg EXTRAS="coding mcp-discovery" .

ARG PYTHON_VERSION=3.14

FROM ghcr.io/astral-sh/uv:python${PYTHON_VERSION}-trixie-slim AS builder
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
ARG EXTRAS=""
WORKDIR /app
# Dependencies first (from the lockfile), so code changes don't reinstall them
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-default-groups --no-install-project \
        $(for extra in $EXTRAS; do printf -- '--extra %s ' "$extra"; done)
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-editable \
        $(for extra in $EXTRAS; do printf -- '--extra %s ' "$extra"; done)

FROM python:${PYTHON_VERSION}-slim-trixie
RUN useradd --create-home --uid 1000 agentpool \
    && mkdir -p /config /workspace \
    && chown agentpool:agentpool /workspace
COPY --from=builder --chown=agentpool:agentpool /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1
USER agentpool
# Agents work on files here; mount a project to give them one
WORKDIR /workspace
EXPOSE 8000
ENTRYPOINT ["agentpool"]
# A non-loopback host needs AGENTPOOL_API_KEY: the server refuses to start without it
CMD ["serve-api", "/config/agentpool.yml", "--host", "0.0.0.0", "--port", "8000"]
