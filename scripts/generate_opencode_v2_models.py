"""Generate Pydantic models for the OpenCode V2 HTTP API.

The OpenCode V2 OpenAPI spec (``packages/protocol/openapi.json`` in the
``anomalyco/opencode`` repository) is downloaded for a pinned tag, normalized and fed
into ``datamodel-codegen``. The result is a single module,
``src/opencode_v2_sdk/models.py``.

The pinned version lives in ``src/opencode_v2_sdk/_version.py`` (``OPENCODE_VERSION``), which
this script writes.

Usage:
    uv run python scripts/generate_opencode_v2_models.py                   # spec on disk
    uv run python scripts/generate_opencode_v2_models.py --download        # re-download pinned tag
    uv run python scripts/generate_opencode_v2_models.py --version 2.4.1   # pin, download, generate
"""

import argparse
from pathlib import Path
import re

from openapi_codegen import download_spec, generate_models


SPEC_URL = (
    "https://raw.githubusercontent.com/anomalyco/opencode/v{version}/packages/protocol/openapi.json"
)
PROJECT_ROOT = Path(__file__).parent.parent
SPEC_FILE = PROJECT_ROOT / "schema" / "opencode-v2" / "openapi.json"
OUTPUT_FILE = PROJECT_ROOT / "src" / "opencode_v2_sdk" / "models.py"
VERSION_FILE = PROJECT_ROOT / "src" / "opencode_v2_sdk" / "_version.py"


def pinned_version() -> str:
    """Return the pinned OpenCode version (``OPENCODE_VERSION`` in ``_version.py``)."""
    match = re.search(r'^OPENCODE_VERSION = "([^"]+)"$', VERSION_FILE.read_text(), re.MULTILINE)
    if match is None:
        raise SystemExit(f"No OPENCODE_VERSION in {VERSION_FILE}")
    return match.group(1)


def generate(version: str) -> None:
    """Generate OpenCode V2 models and write ``_version.py``."""
    generate_models(
        SPEC_FILE,
        OUTPUT_FILE,
        header=(
            f'"""OpenCode V2 HTTP API models (generated from opencode v{version}, do not edit)."""'
        ),
        temp_prefix="opencode-v2-",
    )
    VERSION_FILE.write_text(
        '"""Pinned OpenCode version the V2 models were generated from."""\n\n'
        f'OPENCODE_VERSION = "{version}"\n'
    )


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Re-download the pinned spec")
    parser.add_argument(
        "--version",
        help="Pin this OpenCode version (a v2.x.y tag without 'v'); implies --download",
    )
    args = parser.parse_args()
    version = (args.version or pinned_version()).removeprefix("v")
    if args.version or args.download or not SPEC_FILE.exists():
        download_spec(SPEC_URL.format(version=version), SPEC_FILE)
    generate(version)


if __name__ == "__main__":
    main()
