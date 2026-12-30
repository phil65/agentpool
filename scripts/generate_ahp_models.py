"""Generate the Agent Host Protocol (AHP) models, action tables and reducer fixtures.

AHP's spec is written in TypeScript; each release (tag ``spec/v<version>`` of
``microsoft/agent-host-protocol``) has JSON Schemas generated from it. This script downloads
what the server needs of one release and writes

- ``src/agentpool_server/ahp_server/models.py``: Pydantic models of all schemas (``oxmodel``)
- ``src/agentpool_server/ahp_server/_spec.py``: the version, which versions it accepts, which
  actions clients may dispatch and which version introduced each action (these tables exist
  in the TypeScript sources only)
- ``tests/fixtures/ahp/reducers.json``: the spec's reducer test cases for the root, session
  and chat channels, which every implementation of the reducers has to pass

The schemas are kept in ``schema/ahp/schema.json`` (one document with all ``$defs``).

Usage:
    uv run python scripts/generate_ahp_models.py                    # schema on disk, models only
    uv run python scripts/generate_ahp_models.py --version 1.1.0    # download, regenerate all
"""

import argparse
import io
import json
from pathlib import Path
import re
import tarfile
from typing import Any
import urllib.request

from openapi_codegen import generate_models


ARCHIVE_URL = (
    "https://codeload.github.com/microsoft/agent-host-protocol/tar.gz/refs/tags/spec/v{version}"
)
PROJECT_ROOT = Path(__file__).parent.parent
SCHEMA_FILE = PROJECT_ROOT / "schema" / "ahp" / "schema.json"
OUTPUT_DIR = PROJECT_ROOT / "src" / "agentpool_server" / "ahp_server"
FIXTURES_FILE = PROJECT_ROOT / "tests" / "fixtures" / "ahp" / "reducers.json"

SCHEMAS = ("state", "actions", "commands", "notifications", "errors")
REDUCERS = ("root", "session", "chat")
VERSION_PATTERN = re.compile(r"^\d+\.\d+\.\d+$")


def download(version: str) -> dict[str, str]:
    """The text files of a spec release, by their path in the repository."""
    url = ARCHIVE_URL.format(version=version)
    print(f"Downloading {url} ...")
    with urllib.request.urlopen(url) as response:
        data = response.read()
    files: dict[str, str] = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive.getmembers():
            _, _, path = member.name.partition("/")
            wanted = path.startswith(("schema/", "types/")) and path.endswith((".json", ".ts"))
            if wanted and (file := archive.extractfile(member)) is not None:
                files[path] = file.read().decode()
    return files


def merge_schemas(files: dict[str, str]) -> dict[str, Any]:
    """One JSON Schema with the ``$defs`` of all of the spec's (they repeat each other's)."""
    defs: dict[str, Any] = {}
    for name in SCHEMAS:
        for key, schema in json.loads(files[f"schema/{name}.schema.json"])["$defs"].items():
            if defs.setdefault(key, schema) != schema:
                print(f"  {key} differs in {name}.schema.json, using that one")
                defs[key] = schema
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Agent Host Protocol",
        "$defs": dict(sorted(defs.items())),
    }


def _table(source: str, name: str) -> dict[str, str]:
    """The entries of a TypeScript ``{ [ActionType.X]: value }`` table, by member name."""
    match = re.search(rf"export const {name}\b.*?= \{{(.*?)\n\}}", source, re.DOTALL)
    if match is None:
        raise SystemExit(f"No table {name} in the spec's sources")
    return dict(re.findall(r"\[ActionType\.(\w+)\]: '?([\w.]+)'?", match.group(1)))


def _versions(source: str, name: str) -> list[str]:
    match = re.search(rf"export const {name}\b.*?;", source, re.DOTALL)
    if match is None:
        raise SystemExit(f"No constant {name} in the spec's sources")
    return re.findall(r"'(\d+\.\d+\.\d+)'", match.group(0))


def write_spec(version: str, files: dict[str, str]) -> None:
    """Write ``_spec.py`` from the spec's TypeScript sources."""
    registry = files["types/version/registry.ts"]
    enum = re.search(r"enum ActionType \{(.*?)\n\}", files["types/common/actions.ts"], re.DOTALL)
    if enum is None:
        raise SystemExit("No enum ActionType in the spec's sources")
    types = dict(re.findall(r"(\w+) = '([^']+)'", enum.group(1)))
    origins = _table(files["types/action-origin.generated.ts"], "IS_CLIENT_DISPATCHABLE")
    dispatchable = sorted(types[name] for name, value in origins.items() if value == "true")
    introduced = _table(registry, "ACTION_INTRODUCED_IN")
    since = {types[name]: value for name, value in introduced.items()}
    lines = [
        '"""Constants of the pinned AHP spec release (generated, do not edit).',
        "",
        "Written by ``scripts/generate_ahp_models.py``.",
        '"""',
        "",
        f'AHP_SPEC = "{version}"',
        '"""The spec release the models are generated from."""',
        "",
        f"SUPPORTED_VERSIONS = {_tuple(_versions(registry, 'SUPPORTED_PROTOCOL_VERSIONS'))}",
        '"""The versions accepted, each with the later ones compatible with it (``^``)."""',
        "",
        "CLIENT_DISPATCHABLE = frozenset({",
        *(f'    "{name}",' for name in dispatchable),
        "})",
        '"""Types of the actions a client may dispatch."""',
        "",
        "ACTION_INTRODUCED_IN = {",
        *(f'    "{name}": "{value}",' for name, value in since.items()),
        "}",
        '"""The spec version that introduced each action type."""',
    ]
    (OUTPUT_DIR / "_spec.py").write_text("\n".join(lines) + "\n")


def _tuple(values: list[str]) -> str:
    return (
        "(" + ", ".join(f'"{value}"' for value in values) + ("," if len(values) == 1 else "") + ")"
    )


def write_fixtures(files: dict[str, str]) -> None:
    """Write the reducer test cases of the channels the server has, as one file."""
    prefix = "types/test-cases/reducers/"
    cases: dict[str, Any] = {}
    for path, text in sorted(files.items()):
        if path.startswith(prefix) and (case := json.loads(text))["reducer"] in REDUCERS:
            cases[path.removeprefix(prefix).removesuffix(".json")] = case
    FIXTURES_FILE.parent.mkdir(parents=True, exist_ok=True)
    # One case per line: small, and a bump still shows which cases changed
    lines = (f"{json.dumps(name)}: {json.dumps(case)}" for name, case in cases.items())
    FIXTURES_FILE.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    print(f"  {FIXTURES_FILE}: {len(cases)} cases")


def pinned_version() -> str:
    """The pinned spec release (``AHP_SPEC`` in ``_spec.py``)."""
    source = (OUTPUT_DIR / "_spec.py").read_text()
    match = re.search(r'^AHP_SPEC = "([^"]+)"$', source, re.MULTILINE)
    if match is None:
        raise SystemExit(f"No AHP_SPEC in {OUTPUT_DIR / '_spec.py'}")
    return match.group(1)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", help="Download and pin this spec release (e.g. 1.1.0)")
    version = parser.parse_args().version
    if version is not None:
        if not VERSION_PATTERN.fullmatch(version):
            raise SystemExit(f"Invalid spec version {version!r}; expected MAJOR.MINOR.PATCH")
        files = download(version)
        SCHEMA_FILE.parent.mkdir(parents=True, exist_ok=True)
        SCHEMA_FILE.write_text(json.dumps(merge_schemas(files), indent=2) + "\n")
        write_spec(version, files)
        write_fixtures(files)
    else:
        version = pinned_version()
    generate_models(
        SCHEMA_FILE,
        OUTPUT_DIR / "models.py",
        header=(
            f'"""Agent Host Protocol models (generated from the {version} spec release, '
            'do not edit)."""'
        ),
    )


if __name__ == "__main__":
    main()
