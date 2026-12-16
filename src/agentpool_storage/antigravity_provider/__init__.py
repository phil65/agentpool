"""Google Antigravity storage provider.

A read-only storage backend for the conversations the Antigravity desktop app and the
``agy`` CLI keep under ``~/.gemini``: the index in ``conversation_summaries.db`` and the
JSON Lines transcripts the harness writes for each conversation.
"""

from agentpool_storage.antigravity_provider.provider import AntigravityStorageProvider

__all__ = ["AntigravityStorageProvider"]
