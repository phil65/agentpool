"""OpenCode-compatible API server.

This module provides a FastAPI-based server that implements the OpenCode API,
allowing OpenCode SDK clients to interact with AgentPool agents.

The server manages its own AgentPool lifecycle internally, creating and
entering the pool during FastAPI's lifespan startup.

Example usage:

    from agentpool.models.manifest import AgentsManifest
    from agentpool_server.opencode_server import OpenCodeServer

    manifest = AgentsManifest.from_file("config.yml")
    server = OpenCodeServer(manifest, port=4096)
    await server.run_async()

Or programmatically:

    from agentpool_server.opencode_server import create_app

    app = create_app(manifest=manifest, working_dir="/path/to/project")
    # Use with uvicorn or other ASGI server
"""
