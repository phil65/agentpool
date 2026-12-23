"""Download OpenAPI specs and generate Pydantic models from them with oxmodel.

Used by the spec-specific generators (OpenCode V2, Open Responses). Schemas written inline in
request bodies and responses become ``<OperationId>Body`` and ``<OperationId>Response``.
"""

import json
from typing import TYPE_CHECKING
import urllib.request

import oxmodel


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def download_spec(url: str, spec_file: Path) -> None:
    """Download an OpenAPI JSON spec from `url` and save it formatted to `spec_file`."""
    print(f"Downloading {url} ...")
    with urllib.request.urlopen(url) as response:
        data = json.loads(response.read())
    spec_file.parent.mkdir(parents=True, exist_ok=True)
    spec_file.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n")
    print(f"  Saved to {spec_file}")


def generate_models(
    spec_file: Path,
    output_file: Path,
    *,
    header: str,
    transform: Callable[[str], str] | None = None,
) -> None:
    """Generate the models of `spec_file`, with `header` as docstring of the module.

    `transform` (optional) rewrites the generated source.
    """
    generated = oxmodel.generate(
        spec_file,
        operations=True,
        constant_defaults=True,
        snake_case=True,
        line_length=100,
    )
    for warning in generated.warnings:
        print(f"  {warning}")
    _, _, code = generated.code.partition("\n")  # oxmodel's own header
    source = f"{header}\n{code}"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(transform(source) if transform else source)
    print(f"  {output_file}: {source.count('\n')} lines, {len(generated.names)} named schemas")
