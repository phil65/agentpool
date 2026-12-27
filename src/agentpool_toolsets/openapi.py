"""OpenAPI toolset provider."""

from collections import Counter
import hashlib
import inspect
import re
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin, urlsplit, urlunsplit

from schemez.openapi.callable_factory import OpenAPICallableFactory
from schemez.openapi.loader import load_openapi_spec, parse_operations
from upathtools import read_path, to_upath

from agentpool.log import get_logger
from agentpool.resource_providers import ResourceProvider


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from types import TracebackType

    import httpx2
    from schemez.functionschema.typedefs import ToolParameters
    from upathtools import JoinablePathLike

    from agentpool.tools.base import Tool

logger = get_logger(__name__)

# What OpenAI's API accepts as the name of a function
_NOT_IN_TOOL_NAMES = re.compile(r"[^a-zA-Z0-9_-]")
_MAX_TOOL_NAME_LENGTH = 64


def _tool_names(operation_ids: Iterable[str]) -> dict[str, str]:
    """Names for the operations that model APIs accept, by operation id.

    An id that is allowed stays as it is. A name that was shortened, or that several ids
    lead to, ends in a hash of the id, so it doesn't depend on the order in the spec.
    """
    names = {op_id: _NOT_IN_TOOL_NAMES.sub("_", op_id) for op_id in operation_ids}
    uses = Counter(names.values())
    for op_id, name in names.items():
        too_long = len(name) > _MAX_TOOL_NAME_LENGTH
        if too_long or (name != op_id and uses[name] > 1):
            suffix = "_" + hashlib.sha256(op_id.encode()).hexdigest()[:8]
            names[op_id] = name[: _MAX_TOOL_NAME_LENGTH - len(suffix)] + suffix
    return names


def _without_refs(schema: Any) -> Any:
    """Copy a schema, replacing the `$ref`s the loader couldn't resolve with "anything".

    Their targets aren't part of the tool's schema, so they would dangle there.
    """
    match schema:
        case {"$ref": str()}:
            return {}
        case dict():
            return {key: _without_refs(value) for key, value in schema.items()}
        case list():
            return [_without_refs(item) for item in schema]
        case _:
            return schema


def _parameters_schema(parameters: list[dict[str, Any]]) -> ToolParameters:
    """JSON schema of the arguments an operation takes, from its parsed parameters."""
    properties: dict[str, Any] = {}
    for param in parameters:
        schema = _without_refs(param.get("schema", {}))
        if description := param.get("description"):
            schema["description"] = description
        properties[param["name"]] = schema
    required = dict.fromkeys(p["name"] for p in parameters if p.get("required"))
    return {"type": "object", "properties": properties, "required": list(required)}


def _server_url(spec: dict[str, Any], source: str) -> str:
    """Resolve the document's default API server for a generated operation."""
    if spec.get("swagger") == "2.0":
        document = urlsplit(source)
        schemes = spec.get("schemes") or [document.scheme]
        # Prefer https: the configured headers can hold credentials
        scheme = next((name for name in ("https", "http") if name in schemes), schemes[0])
        host = spec.get("host") or document.netloc
        url = urlunsplit((scheme, host, spec.get("basePath") or "", "", ""))
    else:
        # OpenAPI 3 defaults to the document's origin when servers is absent or empty.
        server: dict[str, Any] = (spec.get("servers") or [{"url": "/"}])[0]
        target = server["url"]
        for name, variable in (server.get("variables") or {}).items():
            # YAML reads an unquoted default (a port) as a number
            target = target.replace(f"{{{name}}}", str(variable["default"]))
        url = urljoin(source, target)

    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        msg = "Set base_url for an OpenAPI document without a resolvable HTTP server."
        raise ValueError(msg)
    return url


class OpenAPITools(ResourceProvider):
    """Provider for OpenAPI-based tools."""

    def __init__(
        self,
        spec: JoinablePathLike,
        base_url: str = "",
        name: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(name=name or f"openapi_{base_url}")
        self.spec_url = spec
        self.base_url = base_url
        self.headers = headers or {}
        self._client: httpx2.AsyncClient | None = None
        self._spec: dict[str, Any] | None = None
        self._schemas: dict[str, dict[str, Any]] = {}
        self._operations: dict[str, Any] = {}
        self._factory: OpenAPICallableFactory | None = None

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Close the HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def get_tools(self) -> Sequence[Tool]:
        """Get all API operations as tools."""
        if not self._spec:
            await self._load_spec()

        if not self._factory:
            return []

        tools = []
        names = _tool_names(self._operations)
        for op_id, config in self._operations.items():
            method = self._factory.create_callable(op_id, config)
            # The callable only takes **kwargs, so its signature can't describe them
            tool = self.create_tool(
                method,
                metadata={"operation": op_id},
                name_override=names[op_id],
                schema_override={
                    "name": names[op_id],
                    "description": inspect.getdoc(method) or "",
                    "parameters": _parameters_schema(config["parameters"]),
                },
            )
            tools.append(tool)
        return tools

    async def _load_spec(self) -> dict[str, Any]:
        try:
            spec_str = str(self.spec_url)
            if spec_str.startswith(("http://", "https://")):
                self._spec = load_openapi_spec(spec_str)
            else:
                path = to_upath(self.spec_url)
                if path.exists():
                    self._spec = load_openapi_spec(path)
                else:
                    # Try reading via upathtools for remote/special paths
                    content = await read_path(self.spec_url)
                    import tempfile

                    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
                        f.write(content)
                        temp_path = f.name
                    try:
                        self._spec = load_openapi_spec(temp_path)
                    finally:
                        to_upath(temp_path).unlink(missing_ok=True)

            if not self._spec:
                raise ValueError(f"Empty or invalid OpenAPI spec from {self.spec_url}")  # noqa: TRY301

            self._schemas = self._spec.get("components", {}).get("schemas", {})
            self._operations = parse_operations(self._spec.get("paths", {}))
            self._factory = OpenAPICallableFactory(self._schemas, self._make_request)

            if not self._operations:
                logger.warning("No operations found in spec %s.", self.spec_url)

        except Exception as e:
            raise ValueError(f"Failed to load OpenAPI spec from {self.spec_url}") from e
        else:
            return self._spec

    async def _make_request(
        self,
        method: str,
        path: str,
        params: dict[str, Any],
        body: dict[str, Any] | None,
        headers: dict[str, Any] | None = None,
        cookies: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Perform HTTP request to the API.

        `headers` and `cookies` carry the operation's header / cookie parameters. Cookies
        go out as a `Cookie` header (httpx2 deprecates per-request `cookies=`).
        """
        import httpx2

        # The client would send an absolute URL, with its headers, past the base URL
        if httpx2.URL(path).is_absolute_url:
            raise ValueError(f"OpenAPI paths must be relative to the server, not {path!r}")
        if not self._client:
            base_url = self.base_url or _server_url(self._spec or {}, str(self.spec_url))
            self._client = httpx2.AsyncClient(base_url=base_url, headers=self.headers)

        request_headers = {name: str(value) for name, value in (headers or {}).items()}
        if cookies:
            request_headers["Cookie"] = "; ".join(f"{k}={v}" for k, v in cookies.items())
        response = await self._client.request(
            method=method,
            url=path,
            params=params,
            json=body,
            headers=request_headers or None,
        )
        response.raise_for_status()
        if not response.content:  # e.g. 204 No Content
            return {}
        return response.json()  # type: ignore[no-any-return]
