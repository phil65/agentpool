"""Main application for AgentPool Manager."""

from __future__ import annotations

import os

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container
from textual.widgets import Footer, Header, TabbedContent, TabPane

from agentpool_manager.shell import Shell
from agentpool_manager.terminal import Terminal


class TerminalPane(Container):
    """A container that holds a terminal and manages its shell."""

    DEFAULT_CSS = """
    TerminalPane {
        height: 1fr;
        width: 1fr;
    }

    TerminalPane Terminal {
        height: 1fr;
        width: 1fr;
    }
    """

    def __init__(
        self,
        command: str,
        working_directory: str,
        name: str | None = None,
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        super().__init__(name=name, id=id, classes=classes)
        self._command = command
        self._working_directory = working_directory
        self._shell: Shell | None = None
        self._terminal: Terminal | None = None

    def compose(self) -> ComposeResult:
        self._terminal = Terminal()
        yield self._terminal

    async def on_mount(self) -> None:
        """Start the shell when mounted."""
        if self._terminal is None:
            return

        async def get_terminal() -> Terminal:
            assert self._terminal is not None
            return self._terminal

        self._shell = Shell(
            parent=self,
            working_directory=self._working_directory,
            command=self._command,
            on_new_terminal=get_terminal,
        )
        self._shell.start()

        # Set up stdin writing
        self._terminal.set_write_to_stdin(self._shell.write)

        # Initial resize
        self._shell.update_size(self._terminal.size.width, self._terminal.size.height)

        # Force refresh after a short delay to fix initial render
        self.set_timer(0.1, self._refresh_terminal)

    def _refresh_terminal(self) -> None:
        """Force terminal refresh."""
        if self._terminal:
            self._terminal.refresh()

    def on_resize(self) -> None:
        """Update shell PTY size on resize."""
        if self._shell and self._terminal:
            self._shell.update_size(self._terminal.size.width, self._terminal.size.height)

    async def stop(self) -> None:
        """Stop the shell."""
        if self._shell:
            await self._shell.stop()


class ManagerApp(App):
    """A TUI for managing multiple terminal/agent sessions."""

    TITLE = "AgentPool Manager"
    CSS = """
    TabbedContent {
        height: 1fr;
    }

    TabPane {
        padding: 0;
    }
    """

    BINDINGS = [
        Binding("ctrl+t", "new_tab", "New Tab"),
        Binding("ctrl+w", "close_tab", "Close Tab"),
        Binding("ctrl+q", "quit", "Quit"),
        Binding("ctrl+shift+left", "prev_tab", "Previous Tab", show=False),
        Binding("ctrl+shift+right", "next_tab", "Next Tab", show=False),
    ]

    def __init__(self, default_command: str = "bash") -> None:
        super().__init__()
        self._default_command = default_command
        self._tab_counter = 0
        self._panes: dict[str, TerminalPane] = {}

    def compose(self) -> ComposeResult:
        yield Header()
        yield TabbedContent(id="tabs")
        yield Footer()

    async def on_mount(self) -> None:
        """Create initial tab on mount."""
        await self.action_new_tab()

    async def action_new_tab(self) -> None:
        """Create a new terminal tab."""
        self._tab_counter += 1
        tab_id = f"tab-{self._tab_counter}"
        tab_title = f"Terminal {self._tab_counter}"

        # Create terminal pane
        pane = TerminalPane(
            command=self._default_command,
            working_directory=os.getcwd(),
            id=f"pane-{self._tab_counter}",
        )
        self._panes[tab_id] = pane

        # Add tab
        tabs = self.query_one("#tabs", TabbedContent)
        tab = TabPane(tab_title, pane, id=tab_id)
        await tabs.add_pane(tab)
        tabs.active = tab_id

    async def action_close_tab(self) -> None:
        """Close the current tab."""
        tabs = self.query_one("#tabs", TabbedContent)
        if tabs.active and tabs.active in self._panes:
            tab_id = tabs.active

            # Stop the shell
            pane = self._panes.pop(tab_id)
            await pane.stop()

            # Remove the tab
            await tabs.remove_pane(tab_id)

            # If no tabs left, create new one
            if not self._panes:
                await self.action_new_tab()

    def action_prev_tab(self) -> None:
        """Switch to previous tab."""
        tabs = self.query_one("#tabs", TabbedContent)
        tab_ids = list(self._panes.keys())
        if tabs.active and tab_ids:
            current_idx = tab_ids.index(tabs.active) if tabs.active in tab_ids else 0
            prev_idx = (current_idx - 1) % len(tab_ids)
            tabs.active = tab_ids[prev_idx]

    def action_next_tab(self) -> None:
        """Switch to next tab."""
        tabs = self.query_one("#tabs", TabbedContent)
        tab_ids = list(self._panes.keys())
        if tabs.active and tab_ids:
            current_idx = tab_ids.index(tabs.active) if tabs.active in tab_ids else 0
            next_idx = (current_idx + 1) % len(tab_ids)
            tabs.active = tab_ids[next_idx]

    async def on_unmount(self) -> None:
        """Clean up all shells on exit."""
        for pane in self._panes.values():
            await pane.stop()


def main() -> None:
    """Entry point for the manager app."""
    import sys

    # Default: run toad with agentpool ACP server
    # Syntax: toad acp COMMAND PATH
    default = 'toad acp "uv run agentpool serve-acp" .'

    # Allow specifying a different command
    command = sys.argv[1] if len(sys.argv) > 1 else default
    app = ManagerApp(default_command=command)
    app.run()


if __name__ == "__main__":
    main()
