"""Streaming diff parser for incremental diff processing.

Parses unified diff format incrementally as chunks arrive,
emitting events that can be used with StreamingFuzzyMatcher.
"""

from dataclasses import dataclass
from enum import Enum, auto


class ParserState(Enum):
    """Parser state machine states."""

    PENDING = auto()  # Waiting for diff start
    IN_DIFF = auto()  # Inside <diff> block, collecting lines
    DONE = auto()  # Finished parsing


@dataclass
class OldTextChunk:
    """Event: chunk of old/context text for location matching."""

    chunk: str
    done: bool
    line_hint: int | None = None


@dataclass
class NewTextChunk:
    """Event: chunk of new text to insert."""

    chunk: str
    done: bool


# Union type for parser events
DiffParserEvent = OldTextChunk | NewTextChunk


class StreamingDiffParser:
    """Streaming parser for locationless unified diff format.

    Parses diff format incrementally and emits events:
    - OldTextChunk: Context and removed lines (for location matching)
    - NewTextChunk: Added lines (for insertion)

    Format expected:
    ```
    <diff>
     context line
    -removed line
    +added line
     more context
    </diff>
    ```

    Usage:
        parser = StreamingDiffParser()
        for chunk in streaming_response:
            for event in parser.push(chunk):
                if isinstance(event, OldTextChunk):
                    matcher.push(event.chunk)
                elif isinstance(event, NewTextChunk):
                    # apply edit
    """

    def __init__(self) -> None:
        self.state = ParserState.PENDING
        self.buffer = ""
        self.current_hunk_old: list[str] = []
        self.current_hunk_new: list[str] = []
        self._in_hunk = False
        self._old_text_done = False
        # The tag that ends the diff, set by the tag that opened it
        self._end_tag = "</diff>"

    def push(self, chunk: str) -> list[DiffParserEvent]:
        """Push a chunk of text and get any events produced.

        Args:
            chunk: Text chunk from streaming response

        Returns:
            List of parser events (OldTextChunk or NewTextChunk)
        """
        self.buffer += chunk
        events: list[DiffParserEvent] = []

        while True:
            match self.state:
                case ParserState.PENDING if "<diff>" in self.buffer:
                    # Look for <diff> start tag
                    start_idx = self.buffer.find("<diff>")
                    self.buffer = self.buffer[start_idx + 6 :]  # Skip <diff>
                    # Strip leading newline if present
                    if self.buffer.startswith("\n"):
                        self.buffer = self.buffer[1:]
                    self.state = ParserState.IN_DIFF
                    self._end_tag = "</diff>"
                    self._in_hunk = True
                    # Also check for ```diff format
                case ParserState.PENDING if "```diff" in self.buffer:
                    start_idx = self.buffer.find("```diff")
                    self.buffer = self.buffer[start_idx + 7 :]  # Skip ```diff
                    if self.buffer.startswith("\n"):
                        self.buffer = self.buffer[1:]
                    self.state = ParserState.IN_DIFF
                    self._end_tag = "```"
                    self._in_hunk = True
                case ParserState.PENDING:
                    break

                case ParserState.IN_DIFF:
                    # Process complete lines, a partial one waits for more
                    while self.state == ParserState.IN_DIFF and "\n" in self.buffer:
                        line, _, self.buffer = self.buffer.partition("\n")
                        events.extend(self._process_diff_line(line))
                    break

                case ParserState.DONE:
                    break

        return events

    def _process_diff_line(self, line: str) -> list[DiffParserEvent]:
        """Process a line inside the diff, which ends it if it has the end tag.

        A diff opened with <diff> only ends at </diff>: the file it edits may have code
        fences. One opened with ```diff ends at a line that is just the fence.
        """
        if self._end_tag == "```":
            content, ends = ("", True) if line.rstrip() == self._end_tag else (line, False)
        else:
            content, tag, _ = line.partition(self._end_tag)
            ends = bool(tag)
        if not ends:
            return self._process_line(line)
        events = self._process_line(content) if content.strip() else []
        events.extend(self._finalize_hunk())
        self.state = ParserState.DONE
        return events

    def _process_line(self, line: str) -> list[DiffParserEvent]:
        """Process a single diff line."""
        events: list[DiffParserEvent] = []

        # Empty line = hunk separator
        if not line or (not line.startswith(("+", "-", " ")) and not line.strip()):
            # Finalize current hunk if we have content
            if self.current_hunk_old or self.current_hunk_new:
                events.extend(self._finalize_hunk())
            return events

        # Skip non-diff content
        if not line.startswith(("+", "-", " ")):
            return events

        if line.startswith("-"):
            # Removed line - part of old text
            content = line[1:]
            self.current_hunk_old.append(content)
            # Emit incremental old text chunk
            events.append(OldTextChunk(chunk=content + "\n", done=False))

        elif line.startswith("+"):
            # Added line - part of new text
            content = line[1:]
            self.current_hunk_new.append(content)
            # Mark old text as done when we see first + line
            if not self._old_text_done and self.current_hunk_old:
                self._old_text_done = True
            # Emit incremental new text chunk
            events.append(NewTextChunk(chunk=content + "\n", done=False))

        elif line.startswith(" "):
            # Context line - in both old and new
            content = line[1:] if len(line) > 1 else ""
            self.current_hunk_old.append(content)
            self.current_hunk_new.append(content)
            # Emit as old text chunk for matching AND new text chunk for replacement
            events.append(OldTextChunk(chunk=content + "\n", done=False))
            events.append(NewTextChunk(chunk=content + "\n", done=False))

        return events

    def _finalize_hunk(self) -> list[DiffParserEvent]:
        """Finalize current hunk and emit done events."""
        events: list[DiffParserEvent] = []
        if self.current_hunk_old:
            # Emit final old text marker
            events.append(OldTextChunk(chunk="", done=True))
        if self.current_hunk_old or self.current_hunk_new:
            # Emit final new text marker (also for a hunk that only removes lines)
            events.append(NewTextChunk(chunk="", done=True))
        # Reset for next hunk
        self.current_hunk_old = []
        self.current_hunk_new = []
        self._old_text_done = False
        self._in_hunk = True
        return events

    def finish(self) -> list[DiffParserEvent]:
        """Finish parsing and emit any remaining events."""
        events: list[DiffParserEvent] = []

        # Process any remaining buffer content
        if self.buffer.strip() and self.state == ParserState.IN_DIFF:
            events.extend(self._process_diff_line(self.buffer))

        # Finalize any open hunk
        events.extend(self._finalize_hunk())
        return events
