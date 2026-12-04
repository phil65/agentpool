"""Generate Pydantic models for the Open Responses API.

The Open Responses OpenAPI spec (``public/openapi/<YYYY-MM-DD>/openapi.json`` in the
``openresponses/openresponses`` repository) is downloaded for a pinned release date,
normalized and fed into ``datamodel-codegen``. The result is a single module,
``src/agentpool_server/openai_api_server/open_responses/models.py``.

The pinned release date lives in
``src/agentpool_server/openai_api_server/open_responses/_version.py``
(``OPEN_RESPONSES_SPEC``), which this script writes.

Usage:
    uv run python scripts/generate_open_responses_models.py                     # spec on disk
    uv run python scripts/generate_open_responses_models.py --download          # re-download pinned
    uv run python scripts/generate_open_responses_models.py --version 2026-04-24
"""

import argparse
from datetime import date
from pathlib import Path
import re

from openapi_codegen import download_spec, generate_models


SPEC_URL = (
    "https://raw.githubusercontent.com/openresponses/openresponses/main/"
    "public/openapi/{version}/openapi.json"
)
PROJECT_ROOT = Path(__file__).parent.parent
SPEC_FILE = PROJECT_ROOT / "schema" / "open-responses" / "openapi.json"
OUTPUT_DIR = PROJECT_ROOT / "src" / "agentpool_server" / "openai_api_server" / "open_responses"
OUTPUT_FILE = OUTPUT_DIR / "models.py"
VERSION_FILE = OUTPUT_DIR / "_version.py"
VERSION_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def validate_version(version: str) -> str:
    """Validate that `version` is a valid ``YYYY-MM-DD`` calendar date."""
    if not VERSION_PATTERN.fullmatch(version):
        raise SystemExit(f"Invalid Open Responses spec version {version!r}; expected YYYY-MM-DD")
    try:
        date.fromisoformat(version)
    except ValueError as exc:
        raise SystemExit(f"Invalid Open Responses spec date {version!r}: {exc}") from exc
    return version


def pinned_version() -> str:
    """Return the pinned Open Responses spec date (``OPEN_RESPONSES_SPEC`` in ``_version.py``)."""
    match = re.search(r'^OPEN_RESPONSES_SPEC = "([^"]+)"$', VERSION_FILE.read_text(), re.MULTILINE)
    if match is None:
        raise SystemExit(f"No OPEN_RESPONSES_SPEC in {VERSION_FILE}")
    return validate_version(match.group(1))


def generate(version: str) -> None:
    """Generate Open Responses models and write ``_version.py``."""
    generate_models(
        SPEC_FILE,
        OUTPUT_FILE,
        header=(
            f'"""Open Responses API models (generated from the {version} spec release, '
            'do not edit)."""'
        ),
        temp_prefix="open-responses-",
        unwrap_metadata_all_of=True,
    )
    VERSION_FILE.write_text(
        '"""Pinned Open Responses spec release date the models were generated from."""\n\n'
        f'OPEN_RESPONSES_SPEC = "{version}"\n'
    )


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Re-download the pinned spec")
    parser.add_argument(
        "--version",
        help="Pin this Open Responses spec release date (YYYY-MM-DD); implies --download",
    )
    args = parser.parse_args()
    version = validate_version(args.version) if args.version else pinned_version()
    if args.version or args.download or not SPEC_FILE.exists():
        download_spec(SPEC_URL.format(version=version), SPEC_FILE)
    generate(version)


if __name__ == "__main__":
    main()
