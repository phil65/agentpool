"""Strict or lenient validation of the generated OpenCode V2 models."""

import os
from typing import Literal


STRICT_MODELS = os.environ.get("OPENCODE_V2_SDK_STRICT_MODELS") == "1"
"""Strict models (``extra="forbid"``): set in AgentPool's tests (``tests/conftest.py``).

The spec declares most objects closed (``additionalProperties: false``). Tests reject
unknown fields so drift from the pinned OpenCode version shows up at once; users get
``extra="ignore"``, so a newer OpenCode server that adds a field (as OpenCode's own decoders
tolerate) doesn't break sessions. Read once at import time: set it before importing
``opencode_v2_sdk``. Not inferred from ``"pytest" in sys.modules``: any process that imported
pytest (another project's tests, a notebook) would reject payloads with newer fields.
"""

CLOSED_EXTRA: Literal["forbid", "ignore"] = "forbid" if STRICT_MODELS else "ignore"
"""``extra`` of every model the spec declares closed (open ones keep pydantic's default)."""
