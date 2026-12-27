"""Type definitions for CLI options."""

from typing import Literal


# Log levels
LogLevel = Literal["debug", "info", "warning", "error"]

# Output detail levels
DetailLevel = Literal["simple", "detailed", "markdown"]

# Statistics grouping options
GroupBy = Literal["agent", "model", "hour", "day"]

# Output formats
OutputFormat = Literal["text", "json", "yaml"]
