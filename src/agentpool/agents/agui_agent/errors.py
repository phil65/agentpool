"""Errors of the AG-UI agent."""


class ProtocolError(RuntimeError):
    """The producer violated the AG-UI protocol: its stream can't be trusted."""
